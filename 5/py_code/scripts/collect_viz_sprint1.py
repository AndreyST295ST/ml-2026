#!/usr/bin/env python3
"""Спринт 1 — Сбор данных для презентационной визуализации Фазы 1 (JSON-first).

Вычисляет все метрики/срезы для 16 графиков Спринта 1 и сохраняет по одному
самодостаточному JSON-файлу (schema_version="1.0", без NaN/Inf) в
``reports/viz/sprint1/data/<plot_id>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mag_nav.ml.calibrator import (
    CalibratorState,
    calibrate,
    correct,
    load_calibrator_checkpoint,
)
from mag_nav.ml.ekf_baseline import run_causal_cv_ekf, tune_cv_ekf_on_val
from mag_nav.ml.trajectory_dataset import (
    TRAJECTORY_REGIMES,
    BeaconSpec,
    NoiseAugmentConfig,
    TrajectoryCache,
    TrajectoryRecord,
    augment_trajectory,
    generate_trajectory_points,
    split_beacons,
)
from mag_nav.navigation.parametric_decoder import (
    crossed_solenoids_ab,
    rl_to_canonical,
    solve_position_parametric,
)
from mag_nav.navigation.position import solve_position

RHO_BINS: list[tuple[float, float]] = [
    (1.05, 1.5),
    (1.5, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 15.0),
]
RHO_BIN_LABELS: list[str] = [
    "[1.05, 1.5)",
    "[1.5, 2.0)",
    "[2.0, 3.0)",
    "[3.0, 5.0)",
    "[5.0, 15.0]",
]
EPS: float = 1e-30


def _save_plot_json(out_dir: Path, payload: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{payload['plot_id']}.json"
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    print(f"  [json] {path.name} ({path.stat().st_size / 1024:.1f} КБ)", flush=True)
    return path


def _safe_float_list(arr: NDArray[np.float64], floor: float | None = None) -> list[float]:
    a = np.asarray(arr, dtype=np.float64)
    if floor is not None:
        a = np.maximum(a, floor)
    return [float(x) for x in a]


def _make_cdf_curve(err_mm: NDArray[np.float64], n_grid: int = 250) -> tuple[list[float], list[float]]:
    e = np.sort(err_mm[np.isfinite(err_mm)])
    e = np.maximum(e, 1e-4)
    if e.size == 0:
        return [1e-4, 1.0], [0.0, 1.0]
    qs = np.linspace(0.0, 1.0, min(n_grid, e.size))
    xs = np.quantile(e, qs)
    return [float(v) for v in xs], [float(q) for q in qs]


def _run_online_trajectory(
    model: Any,
    a_m: NDArray[np.float64],
    b_m: NDArray[np.float64],
    b0_used: float,
    *,
    n_quad: int = 16,
    init_window: int = 16,
) -> dict[str, NDArray[np.float64]]:
    t_len = a_m.shape[0]
    state = CalibratorState(model, b0_used, init_window=init_window)
    pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    val = np.zeros(t_len, dtype=np.bool_)
    r_hat = np.zeros(t_len, dtype=np.float64)
    l_hat = np.zeros(t_len, dtype=np.float64)
    conf = np.zeros(t_len, dtype=np.float64)
    prev_p = None
    for t in range(t_len):
        cal_t = state.update(a_m[t], b_m[t])
        r_hat[t] = cal_t.R_hat
        l_hat[t] = cal_t.L_hat
        conf[t] = cal_t.conf
        sol_t = correct(a_m[t], b_m[t], cal_t, b0_used, r_init=prev_p, n_quad=n_quad)
        pos[t] = sol_t.position
        val[t] = bool(sol_t.valid)
        if bool(sol_t.valid):
            prev_p = sol_t.position
    return {"pos": pos, "valid": val, "R_hat": r_hat, "L_hat": l_hat, "conf": conf}


def _run_offline_or_oracle(
    a_m: NDArray[np.float64],
    b_m: NDArray[np.float64],
    b0_used: float,
    radius: float,
    length: float,
    *,
    n_quad: int = 16,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    t_len = a_m.shape[0]
    pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    val = np.zeros(t_len, dtype=np.bool_)
    prev_p = None
    for t in range(t_len):
        sol = solve_position_parametric(
            a_m[t], b_m[t], b0_used, radius, length,
            r_init=prev_p, n_quad=n_quad, apply_safeguard=True,
        )
        pos[t] = sol.position
        val[t] = bool(sol.valid)
        if bool(sol.valid):
            prev_p = sol.position
    return pos, val


def _sample_near_rich_traj(beacon: BeaconSpec, rng: np.random.Generator, t_len: int = 96) -> NDArray[np.float64]:
    """Гладкая 3D rich-траектория в [1.08, 2.9] для демонстрации Группы A."""
    s = beacon.s
    t = np.linspace(0.0, 1.0, t_len)
    rho = 2.8 - 1.65 * np.sin(0.85 * np.pi * t) + 0.15 * np.cos(2.0 * np.pi * t)
    rho = np.clip(rho, 1.08, 2.95)
    theta = np.deg2rad(18.0 + 58.0 * t + 8.0 * np.sin(2.5 * np.pi * t))
    phi = np.deg2rad(15.0 + 62.0 * (1.0 - 0.5 * t) + 12.0 * np.cos(2.0 * np.pi * t))
    r = rho * s
    x = r * np.sin(theta) * np.cos(phi)
    y = r * np.sin(theta) * np.sin(phi)
    z = r * np.cos(theta)
    return np.column_stack([x, y, z])


def collect_all(
    cache_dir: Path,
    models_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20260401,
    n_quad: int = 16,
    n_beacon_trajs: int = 100,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    cache = TrajectoryCache.load(cache_dir)
    ckpt_by_beacon = models_dir / "calibrator_by_beacon.pt"
    ckpt_extrap = models_dir / "calibrator_by_geometry_extrap.pt"
    model_bb, _ = load_calibrator_checkpoint(ckpt_by_beacon, device="cpu")
    model_ex, _ = load_calibrator_checkpoint(ckpt_extrap, device="cpu")

    splits_bb = split_beacons(cache.beacons, "by_beacon", seed=seed)
    splits_ex = split_beacons(cache.beacons, "by_geometry_extrap", seed=seed)
    beacon_by_id = {b.beacon_id: b for b in cache.beacons}

    # Выбираем 1 показательный отложенный маяк из by_beacon (близкий к медиане s и не вырожденный по L/(2R))
    test_beacons_bb = [beacon_by_id[i] for i in sorted(splits_bb["test"])]
    demo_beacon = sorted(
        test_beacons_bb,
        key=lambda b: abs(b.aspect - 1.4) + abs(b.s - 0.25),
    )[0]
    demo_bmeta = {
        "beacon_id": demo_beacon.beacon_id,
        "R_m": demo_beacon.radius,
        "L_m": demo_beacon.length,
        "s_m": demo_beacon.s,
        "aspect": demo_beacon.aspect,
        "B0_Tm3": demo_beacon.b0,
    }
    print(
        f"Демо-маяк (by_beacon test): id={demo_beacon.beacon_id}, "
        f"R={demo_beacon.radius*1e3:.1f} мм, L={demo_beacon.length*1e3:.1f} мм, "
        f"s={demo_beacon.s*1e3:.1f} мм, L/(2R)={demo_beacon.aspect:.2f}",
        flush=True,
    )

    noise_1nT = NoiseAugmentConfig.eval_noisy_1nT()

    # =========================================================================
    # Группа A (01, 02, 03): 1 траектория на демо-маяке, sigma = 1 нТл
    # =========================================================================
    print("\n--- Группа A: демонстрация на одной траектории ---", flush=True)
    pts_a = _sample_near_rich_traj(demo_beacon, rng, t_len=96)
    a_tr, b_tr = crossed_solenoids_ab(pts_a, demo_beacon.b0, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
    a_m, b_m, b0_u, _ = augment_trajectory(a_tr, b_tr, demo_beacon.b0, rng, noise_1nT)
    t_steps = list(range(len(pts_a)))

    dip_a = solve_position(a_m, b_m, b0_u, quadrant_policy="relaxed")
    dip_ok_a = dip_a.valid & np.all(np.isfinite(dip_a.points), axis=-1) & np.all(dip_a.points >= -1e-9, axis=-1)
    dip_pts_safe = np.where(dip_ok_a[:, None], dip_a.points, pts_a)
    dip_err_a = np.where(dip_ok_a, np.linalg.norm(dip_a.points - pts_a, axis=-1) * 1e3, np.nan)

    on_a = _run_online_trajectory(model_bb, a_m, b_m, b0_u, n_quad=n_quad, init_window=16)
    on_err_a = np.linalg.norm(on_a["pos"] - pts_a, axis=-1) * 1e3

    cal_off_a = calibrate(model_bb, a_m, b_m, b0_u, init_window=16)
    off_pos_a, _ = _run_offline_or_oracle(a_m, b_m, b0_u, cal_off_a.R_hat, cal_off_a.L_hat, n_quad=n_quad)
    off_err_a = np.linalg.norm(off_pos_a - pts_a, axis=-1) * 1e3

    or_pos_a, _ = _run_offline_or_oracle(a_m, b_m, b0_u, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
    or_err_a = np.linalg.norm(or_pos_a - pts_a, axis=-1) * 1e3

    meta_a = {
        "seed": seed,
        "split": "by_beacon",
        "sigma_nT": 1.0,
        "checkpoint": str(ckpt_by_beacon.name),
        "beacon_params": demo_bmeta,
        "n_trajectories": 1,
        "n_points": int(len(pts_a)),
    }

    # 01_traj_3d
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "01_traj_3d",
            "title": "3D-траектория в ближней зоне: True vs Dipole vs ML Online (sigma = 1 нТл)",
            "plot_type": "trajectory_3d",
            "axes": {
                "x": {"label": "x", "unit": "мм", "scale": "linear", "lim": None},
                "y": {"label": "y", "unit": "мм", "scale": "linear", "lim": None},
                "z": {"label": "z", "unit": "мм", "scale": "linear", "lim": None},
            },
            "series": [
                {
                    "name": "Истинная траектория (True)",
                    "x": _safe_float_list(pts_a[:, 0] * 1e3),
                    "y": _safe_float_list(pts_a[:, 1] * 1e3),
                    "z": _safe_float_list(pts_a[:, 2] * 1e3),
                    "color_group": "true",
                    "style": "solid",
                },
                {
                    "name": "Диполь (Dipole)",
                    "x": _safe_float_list(dip_pts_safe[:, 0] * 1e3),
                    "y": _safe_float_list(dip_pts_safe[:, 1] * 1e3),
                    "z": _safe_float_list(dip_pts_safe[:, 2] * 1e3),
                    "valid_mask": [bool(v) for v in dip_ok_a],
                    "color_group": "dipole",
                    "style": "dashed",
                },
                {
                    "name": "ML Online + LM",
                    "x": _safe_float_list(on_a["pos"][:, 0] * 1e3),
                    "y": _safe_float_list(on_a["pos"][:, 1] * 1e3),
                    "z": _safe_float_list(on_a["pos"][:, 2] * 1e3),
                    "color_group": "ml_online",
                    "style": "solid",
                },
            ],
            "annotations": [],
            "meta": meta_a,
        },
    )

    # 02_traj_err_vs_step
    dip_valid_steps = [int(t) for t in t_steps if dip_ok_a[t]]
    dip_valid_errs = [float(max(dip_err_a[t], 1e-3)) for t in dip_valid_steps]
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "02_traj_err_vs_step",
            "title": "Ошибка позиции по шагам траектории (sigma = 1 нТл)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Номер кадра t", "unit": None, "scale": "linear", "lim": [0, len(pts_a) - 1]},
                "y": {"label": "Ошибка позиции", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": [
                {"name": "Dipole", "x": dip_valid_steps, "y": dip_valid_errs, "color_group": "dipole", "style": "dashed"},
                {"name": "ML Online", "x": t_steps, "y": _safe_float_list(on_err_a, floor=1e-3), "color_group": "ml_online", "style": "solid"},
                {"name": "ML Offline", "x": t_steps, "y": _safe_float_list(off_err_a, floor=1e-3), "color_group": "ml_offline", "style": "solid"},
                {"name": "Oracle LM", "x": t_steps, "y": _safe_float_list(or_err_a, floor=1e-3), "color_group": "oracle", "style": "dashed"},
            ],
            "annotations": [{"type": "vline", "value": 16, "label": "Заморозка r0 (t = 16)"}],
            "meta": meta_a,
        },
    )

    # 03_traj_params_vs_step
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "03_traj_params_vs_step",
            "title": "Сходимость оценок геометрии и уверенности калибратора по шагам",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Номер кадра t", "unit": None, "scale": "linear", "lim": [0, len(pts_a) - 1]},
                "y": {"label": "Относительная оценка / уверенность", "unit": None, "scale": "linear", "lim": [0.0, 1.5]},
            },
            "series": [
                {"name": "R_hat / R_true", "x": t_steps, "y": _safe_float_list(on_a["R_hat"] / demo_beacon.radius), "color_group": "param_r", "style": "solid"},
                {"name": "L_hat / L_true", "x": t_steps, "y": _safe_float_list(on_a["L_hat"] / demo_beacon.length), "color_group": "param_l", "style": "solid"},
                {"name": "Уверенность conf_t", "x": t_steps, "y": _safe_float_list(on_a["conf"]), "color_group": "conf", "style": "dashed"},
            ],
            "annotations": [
                {"type": "hline", "value": 1.0, "label": "Истинное значение (1.0)"},
                {"type": "vline", "value": 16, "label": "Заморозка r0 (t = 16)"},
            ],
            "meta": meta_a,
        },
    )

    # =========================================================================
    # Группа B (04, 05, 06, 07, 08): 1 маяк, >= 100 траекторий + угловая сетка
    # =========================================================================
    print(f"\n--- Группа B: 1 маяк ({n_beacon_trajs} траекторий + угловая сетка) ---", flush=True)
    probs = np.array([0.35, 0.25, 0.15, 0.15, 0.10], dtype=float)
    b_dip_e, b_on_e, b_or_e, b_rhos = [], [], [], []
    n_pts_b = 0

    for k in range(n_beacon_trajs):
        reg = TRAJECTORY_REGIMES[k] if k < len(TRAJECTORY_REGIMES) else str(rng.choice(TRAJECTORY_REGIMES, p=probs))
        pts = generate_trajectory_points(demo_beacon, reg, rng)  # type: ignore[arg-type]
        n_pts_b += len(pts)
        a_t, b_t = crossed_solenoids_ab(pts, demo_beacon.b0, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
        am, bm, b0u, _ = augment_trajectory(a_t, b_t, demo_beacon.b0, rng, noise_1nT)

        dip = solve_position(am, bm, b0u, quadrant_policy="relaxed")
        dok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
        de = np.where(dok, np.linalg.norm(dip.points - pts, axis=-1) * 1e3, np.nan)

        on = _run_online_trajectory(model_bb, am, bm, b0u, n_quad=n_quad)
        oe = np.where(on["valid"], np.linalg.norm(on["pos"] - pts, axis=-1) * 1e3, np.nan)

        orp, orv = _run_offline_or_oracle(am, bm, b0u, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
        re = np.where(orv, np.linalg.norm(orp - pts, axis=-1) * 1e3, np.nan)

        b_dip_e.append(de)
        b_on_e.append(oe)
        b_or_e.append(re)
        b_rhos.append(np.linalg.norm(pts, axis=-1) / demo_beacon.s)

    dip_b_all = np.concatenate(b_dip_e)
    on_b_all = np.concatenate(b_on_e)
    or_b_all = np.concatenate(b_or_e)
    rho_b_all = np.concatenate(b_rhos)

    meta_b = {
        "seed": seed,
        "split": "by_beacon",
        "sigma_nT": 1.0,
        "checkpoint": str(ckpt_by_beacon.name),
        "beacon_params": demo_bmeta,
        "n_trajectories": n_beacon_trajs,
        "n_points": int(n_pts_b),
    }

    # 04_beacon_err_cdf
    x_d, y_d = _make_cdf_curve(dip_b_all)
    x_m, y_m = _make_cdf_curve(on_b_all)
    x_o, y_o = _make_cdf_curve(or_b_all)
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "04_beacon_err_cdf",
            "title": f"Эмпирическая CDF ошибки позиции (1 маяк, {n_beacon_trajs} траекторий, sigma = 1 нТл)",
            "plot_type": "cdf",
            "axes": {
                "x": {"label": "Ошибка позиции", "unit": "мм", "scale": "log", "lim": None},
                "y": {"label": "Доля кадров (CDF)", "unit": None, "scale": "linear", "lim": [0.0, 1.02]},
            },
            "series": [
                {"name": "Dipole", "x": x_d, "y": y_d, "color_group": "dipole", "style": "dashed"},
                {"name": "ML Online", "x": x_m, "y": y_m, "color_group": "ml_online", "style": "solid"},
                {"name": "Oracle LM", "x": x_o, "y": y_o, "color_group": "oracle", "style": "solid"},
            ],
            "annotations": [
                {"type": "hline", "value": 0.5, "label": "p50"},
                {"type": "hline", "value": 0.95, "label": "p95"},
            ],
            "meta": meta_b,
        },
    )

    # 05_beacon_err_vs_rho
    rho_edges = np.geomspace(1.05, 15.0, 13)
    rho_centers = np.sqrt(rho_edges[:-1] * rho_edges[1:])
    series_05 = []
    for name, arr, cg, st in (
        ("Dipole", dip_b_all, "dipole", "dashed"),
        ("ML Online", on_b_all, "ml_online", "solid"),
        ("Oracle LM", or_b_all, "oracle", "solid"),
    ):
        xs, p50s, p95s = [], [], []
        for i in range(len(rho_centers)):
            m_i = (rho_b_all >= rho_edges[i]) & (rho_b_all <= rho_edges[i + 1] if i == len(rho_centers) - 1 else rho_b_all < rho_edges[i + 1])
            vals = arr[m_i & np.isfinite(arr)]
            if vals.size >= 3:
                xs.append(float(rho_centers[i]))
                p50s.append(float(max(np.median(vals), 1e-3)))
                p95s.append(float(max(np.percentile(vals, 95), 1e-3)))
        series_05.append({"name": name, "x": xs, "y": p50s, "y_p50": p50s, "y_p95": p95s, "color_group": cg, "style": st})

    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "05_beacon_err_vs_rho",
            "title": "Ошибка позиции (p50 и полоса до p95) от безразмерной дальности rho (1 маяк, sigma = 1 нТл)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Безразмерная дальность rho = r / s", "unit": None, "scale": "log", "lim": [1.05, 15.0]},
                "y": {"label": "Ошибка позиции", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": series_05,
            "annotations": [],
            "meta": meta_b,
        },
    )

    # 06 & 07: плотная угловая карта (theta, phi) в rho in [1.2, 2.0]
    # Используем калибровку ML Online по завершении rich-траектории демо-маяка (cal_off_a / последний шаг on_a)
    r_hat_demo = float(on_a["R_hat"][-1])
    l_hat_demo = float(on_a["L_hat"][-1])
    theta_edges = np.linspace(0.0, 90.0, 10)  # 9 бинов по 10 град
    phi_edges = np.linspace(0.0, 90.0, 10)
    n_th, n_ph = len(theta_edges) - 1, len(phi_edges) - 1
    map_before: list[list[float | None]] = [[None] * n_ph for _ in range(n_th)]
    map_after: list[list[float | None]] = [[None] * n_ph for _ in range(n_th)]
    map_counts: list[list[int]] = [[0] * n_ph for _ in range(n_th)]
    n_ang_pts = 0

    for i_th in range(n_th):
        for i_ph in range(n_ph):
            n_cell = 10
            th_deg = rng.uniform(theta_edges[i_th] + 0.5, theta_edges[i_th + 1] - 0.5, size=n_cell)
            ph_deg = rng.uniform(phi_edges[i_ph] + 0.5, phi_edges[i_ph + 1] - 0.5, size=n_cell)
            rhos_c = rng.uniform(1.2, 2.0, size=n_cell)
            th_r, ph_r = np.deg2rad(th_deg), np.deg2rad(ph_deg)
            rr = rhos_c * demo_beacon.s
            pts_c = np.column_stack([rr * np.sin(th_r) * np.cos(ph_r), rr * np.sin(th_r) * np.sin(ph_r), rr * np.cos(th_r)])
            a_c, b_c = crossed_solenoids_ab(pts_c, demo_beacon.b0, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
            am_c, bm_c, b0u_c, _ = augment_trajectory(a_c, b_c, demo_beacon.b0, rng, noise_1nT)

            dip_c = solve_position(am_c, bm_c, b0u_c, quadrant_policy="relaxed")
            dok_c = dip_c.valid & np.all(np.isfinite(dip_c.points), axis=-1) & np.all(dip_c.points >= -1e-9, axis=-1)
            ed_c = np.linalg.norm(dip_c.points[dok_c] - pts_c[dok_c], axis=-1) * 1e3 if np.any(dok_c) else np.array([])

            sol_ml = solve_position_parametric(am_c, bm_c, b0u_c, r_hat_demo, l_hat_demo, n_quad=n_quad, apply_safeguard=True)
            em_c = np.linalg.norm(sol_ml.position[sol_ml.valid] - pts_c[sol_ml.valid], axis=-1) * 1e3 if np.any(sol_ml.valid) else np.array([])

            map_before[i_th][i_ph] = float(np.median(ed_c)) if ed_c.size else None
            map_after[i_th][i_ph] = float(np.median(em_c)) if em_c.size else None
            map_counts[i_th][i_ph] = int(n_cell)
            n_ang_pts += n_cell

    valid_before = [v for row in map_before for v in row if v is not None]
    valid_after = [v for row in map_after for v in row if v is not None]
    vmax_ang = float(max(max(valid_before), max(valid_after)))
    vmin_ang = 0.0

    meta_ang = {
        "seed": seed,
        "split": "by_beacon",
        "sigma_nT": 1.0,
        "checkpoint": str(ckpt_by_beacon.name),
        "beacon_params": demo_bmeta,
        "n_trajectories": 1,
        "n_points": int(n_ang_pts),
    }
    for pid, title, mat in (
        ("06_beacon_angle_map_before", "Угловая карта ошибки Dipole (мм) в ближней зоне rho in [1.2, 2.0]", map_before),
        ("07_beacon_angle_map_after", "Угловая карта ошибки ML Online (мм) в ближней зоне rho in [1.2, 2.0]", map_after),
    ):
        _save_plot_json(
            out_dir,
            {
                "schema_version": "1.0",
                "plot_id": pid,
                "title": title,
                "plot_type": "heatmap",
                "axes": {
                    "x": {"label": "Азимут phi", "unit": "град", "scale": "linear", "lim": [0.0, 90.0]},
                    "y": {"label": "Угол от оси Z (theta)", "unit": "град", "scale": "linear", "lim": [0.0, 90.0]},
                    "colorbar": {"label": "Медианная ошибка, мм", "vmin": vmin_ang, "vmax": vmax_ang},
                },
                "series": [
                    {
                        "name": pid,
                        "x_edges": [float(v) for v in phi_edges],
                        "y_edges": [float(v) for v in theta_edges],
                        "values": mat,
                        "counts": map_counts,
                    }
                ],
                "annotations": [],
                "meta": meta_ang,
            },
        )

    # 08_beacon_err_vs_z_angle
    th_bins = np.linspace(0.0, 90.0, 19)
    th_centers = 0.5 * (th_bins[:-1] + th_bins[1:])
    dip_th_p50, dip_th_p95, ml_th_p50, ml_th_p95, th_xs = [], [], [], [], []
    n_z_pts = 0
    for i in range(len(th_centers)):
        n_c = 36
        th_deg = rng.uniform(th_bins[i] + 0.2, th_bins[i + 1] - 0.2, size=n_c)
        ph_deg = rng.uniform(5.0, 85.0, size=n_c)
        rhos_c = rng.uniform(1.2, 2.5, size=n_c)
        th_r, ph_r = np.deg2rad(th_deg), np.deg2rad(ph_deg)
        rr = rhos_c * demo_beacon.s
        pts_c = np.column_stack([rr * np.sin(th_r) * np.cos(ph_r), rr * np.sin(th_r) * np.sin(ph_r), rr * np.cos(th_r)])
        a_c, b_c = crossed_solenoids_ab(pts_c, demo_beacon.b0, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
        am_c, bm_c, b0u_c, _ = augment_trajectory(a_c, b_c, demo_beacon.b0, rng, noise_1nT)

        dip_c = solve_position(am_c, bm_c, b0u_c, quadrant_policy="relaxed")
        dok_c = dip_c.valid & np.all(np.isfinite(dip_c.points), axis=-1) & np.all(dip_c.points >= -1e-9, axis=-1)
        sol_ml = solve_position_parametric(am_c, bm_c, b0u_c, r_hat_demo, l_hat_demo, n_quad=n_quad, apply_safeguard=True)
        if np.any(dok_c) and np.any(sol_ml.valid):
            ed = np.linalg.norm(dip_c.points[dok_c] - pts_c[dok_c], axis=-1) * 1e3
            em = np.linalg.norm(sol_ml.position[sol_ml.valid] - pts_c[sol_ml.valid], axis=-1) * 1e3
            th_xs.append(float(th_centers[i]))
            dip_th_p50.append(float(max(np.median(ed), 1e-3)))
            dip_th_p95.append(float(max(np.percentile(ed, 95), 1e-3)))
            ml_th_p50.append(float(max(np.median(em), 1e-3)))
            ml_th_p95.append(float(max(np.percentile(em, 95), 1e-3)))
        n_z_pts += n_c

    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "08_beacon_err_vs_z_angle",
            "title": "Ошибка позиции (p50 и p95) от угла к оси Z в зоне rho in [1.2, 2.5]",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Угол от оси Z (theta)", "unit": "град", "scale": "linear", "lim": [0.0, 90.0]},
                "y": {"label": "Ошибка позиции", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": [
                {"name": "Dipole", "x": th_xs, "y": dip_th_p50, "y_p50": dip_th_p50, "y_p95": dip_th_p95, "color_group": "dipole", "style": "dashed"},
                {"name": "ML Online", "x": th_xs, "y": ml_th_p50, "y_p50": ml_th_p50, "y_p95": ml_th_p95, "color_group": "ml_online", "style": "solid"},
            ],
            "annotations": [],
            "meta": {**meta_ang, "n_points": int(n_z_pts)},
        },
    )

    # =========================================================================
    # Группа C (09, 10, 11, 12) + данные для Группы D (14)
    # =========================================================================
    print("\n--- Группа C: флот тестовых маяков (by_beacon + by_geometry_extrap) ---", flush=True)
    val_bb = cache.subset(splits_bb["val"])
    test_bb = cache.subset(splits_bb["test"])
    test_ex = cache.subset(splits_ex["test"])

    # Подбор EKF на val by_beacon
    val_ekf_items = []
    for rec in val_bb:
        am, bm, b0u, _ = augment_trajectory(rec.a_true, rec.b_true, rec.b0_true, rng, noise_1nT)
        dip = solve_position(am, bm, b0u, quadrant_policy="relaxed")
        dok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
        val_ekf_items.append((dip.points, dok, rec.r_true))
    ekf_cfg = tune_cv_ekf_on_val(val_ekf_items)

    fleet_e = {k: [] for k in ("dipole", "ekf", "ml_online", "oracle")}
    fleet_rho = []
    parity_by_reg: dict[str, dict[str, list[float]]] = {
        r: {"p1_true": [], "p1_pred": [], "dp2_true": [], "dp2_pred": [], "g1": [], "g2": [], "conf": []}
        for r in TRAJECTORY_REGIMES
    }
    near_err_by_beacon: dict[int, dict[str, list[NDArray[np.float64]]]] = {}
    cals_by_regime: dict[str, list[tuple[BeaconSpec, Any]]] = {r: [] for r in TRAJECTORY_REGIMES}

    for rec in test_bb:
        am, bm, b0u, _ = augment_trajectory(rec.a_true, rec.b_true, rec.b0_true, rng, noise_1nT)
        rho_t = np.linalg.norm(rec.r_true, axis=-1) / rec.s
        fleet_rho.append(rho_t)

        dip = solve_position(am, bm, b0u, quadrant_policy="relaxed")
        dok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
        de = np.where(dok, np.linalg.norm(dip.points - rec.r_true, axis=-1) * 1e3, np.nan)

        ekf_p = run_causal_cv_ekf(dip.points, dok, ekf_cfg)
        ekf_ok = np.all(np.isfinite(ekf_p), axis=-1)
        ee = np.where(ekf_ok, np.linalg.norm(ekf_p - rec.r_true, axis=-1) * 1e3, np.nan)

        on = _run_online_trajectory(model_bb, am, bm, b0u, n_quad=n_quad)
        me = np.where(on["valid"], np.linalg.norm(on["pos"] - rec.r_true, axis=-1) * 1e3, np.nan)

        orp, orv = _run_offline_or_oracle(am, bm, b0u, rec.radius, rec.length, n_quad=n_quad)
        oe = np.where(orv, np.linalg.norm(orp - rec.r_true, axis=-1) * 1e3, np.nan)

        fleet_e["dipole"].append(de)
        fleet_e["ekf"].append(ee)
        fleet_e["ml_online"].append(me)
        fleet_e["oracle"].append(oe)

        cal = calibrate(model_bb, am, bm, b0u, init_window=16)
        p1_tr, dp2_tr = rl_to_canonical(rec.radius / cal.r0, rec.length / cal.r0)
        pb = parity_by_reg[rec.regime]
        pb["p1_true"].append(float(p1_tr))
        pb["p1_pred"].append(float(cal.p1))
        pb["dp2_true"].append(float(dp2_tr))
        pb["dp2_pred"].append(float(cal.dp2))
        pb["g1"].append(float(cal.gate_p1))
        pb["g2"].append(float(cal.gate_dp2))
        pb["conf"].append(float(cal.conf))
        if len(cals_by_regime[rec.regime]) < 15:
            cals_by_regime[rec.regime].append((beacon_by_id[rec.beacon_id], cal))

        m_near = (rho_t >= 1.05) & (rho_t < 3.0)
        if np.any(m_near):
            nb = near_err_by_beacon.setdefault(rec.beacon_id, {"dip": [], "ml": []})
            nb["dip"].append(de[m_near])
            nb["ml"].append(me[m_near])

    # Дополняем по by_geometry_extrap для графика 12_fleet_err_vs_aspect
    for rec in test_ex:
        if rec.beacon_id in near_err_by_beacon:
            continue
        am, bm, b0u, _ = augment_trajectory(rec.a_true, rec.b_true, rec.b0_true, rng, noise_1nT)
        rho_t = np.linalg.norm(rec.r_true, axis=-1) / rec.s
        m_near = (rho_t >= 1.05) & (rho_t < 3.0)
        if not np.any(m_near):
            continue
        dip = solve_position(am, bm, b0u, quadrant_policy="relaxed")
        dok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
        de = np.where(dok, np.linalg.norm(dip.points - rec.r_true, axis=-1) * 1e3, np.nan)
        on = _run_online_trajectory(model_ex, am, bm, b0u, n_quad=n_quad)
        me = np.where(on["valid"], np.linalg.norm(on["pos"] - rec.r_true, axis=-1) * 1e3, np.nan)
        nb = near_err_by_beacon.setdefault(rec.beacon_id, {"dip": [], "ml": []})
        nb["dip"].append(de[m_near])
        nb["ml"].append(me[m_near])

    rho_f = np.concatenate(fleet_rho)
    ef_cat = {k: np.concatenate(v) for k, v in fleet_e.items()}
    bin_centers_5 = [float(np.sqrt(lo * hi)) for lo, hi in RHO_BINS]
    meta_c = {
        "seed": seed,
        "split": "by_beacon",
        "sigma_nT": 1.0,
        "checkpoint": str(ckpt_by_beacon.name),
        "beacon_params": None,
        "n_trajectories": len(test_bb),
        "n_points": int(rho_f.size),
    }

    # 09_fleet_err_vs_rho_noisy
    series_09 = []
    for name, key, cg, st in (
        ("Dipole", "dipole", "dipole", "dashed"),
        ("Causal EKF", "ekf", "ekf", "dashed"),
        ("ML Online", "ml_online", "ml_online", "solid"),
        ("Oracle LM", "oracle", "oracle", "solid"),
    ):
        p50s, p95s = [], []
        for lo, hi in RHO_BINS:
            mb = (rho_f >= lo) & (rho_f <= hi if hi == 15.0 else rho_f < hi)
            vals = ef_cat[key][mb & np.isfinite(ef_cat[key])]
            p50s.append(float(max(np.median(vals), 1e-3)))
            p95s.append(float(max(np.percentile(vals, 95), 1e-3)))
        series_09.append({"name": name, "x": bin_centers_5, "y": p50s, "y_p50": p50s, "y_p95": p95s, "color_group": cg, "style": st})

    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "09_fleet_err_vs_rho_noisy",
            "title": "Сводная ошибка по всем тестовым маякам by_beacon (p50 и p95, sigma = 1 нТл)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Безразмерная дальность rho = r / s", "unit": None, "scale": "log", "lim": [1.05, 15.0]},
                "y": {"label": "Ошибка позиции", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": series_09,
            "annotations": [],
            "meta": meta_c,
        },
    )

    # 10_fleet_p1_parity & 11_fleet_dp2_parity
    for pid, title, xk, yk, xlabel, ylabel in (
        ("10_fleet_p1_parity", "Точность оценки октупольного параметра p1 по режимам траекторий", "p1_true", "p1_pred", "Истинное p1", "Оценка p1 (eff)"),
        ("11_fleet_dp2_parity", "Точность оценки избытка размера delta_p2 по режимам траекторий", "dp2_true", "dp2_pred", "Истинное delta_p2", "Оценка delta_p2 (eff)"),
    ):
        s_par = [
            {
                "name": reg,
                "x": parity_by_reg[reg][xk],
                "y": parity_by_reg[reg][yk],
                "color_group": reg,
                "style": "markers",
            }
            for reg in TRAJECTORY_REGIMES
            if parity_by_reg[reg][xk]
        ]
        _save_plot_json(
            out_dir,
            {
                "schema_version": "1.0",
                "plot_id": pid,
                "title": title,
                "plot_type": "scatter",
                "axes": {
                    "x": {"label": xlabel, "unit": None, "scale": "linear", "lim": None},
                    "y": {"label": ylabel, "unit": None, "scale": "linear", "lim": None},
                },
                "series": s_par,
                "annotations": [{"type": "diag", "value": 0.0, "label": "Идеал (y = x)"}],
                "meta": meta_c,
            },
        )

    # 12_fleet_err_vs_aspect
    train_aspects_ex = [beacon_by_id[i].aspect for i in splits_ex["train"]]
    asp_min_tr, asp_max_tr = float(min(train_aspects_ex)), float(max(train_aspects_ex))
    b_rows = []
    for bid, dd in near_err_by_beacon.items():
        d_all = np.concatenate(dd["dip"])
        m_all = np.concatenate(dd["ml"])
        d_ok = d_all[np.isfinite(d_all)]
        m_ok = m_all[np.isfinite(m_all)]
        if d_ok.size and m_ok.size:
            b_rows.append(
                (
                    beacon_by_id[bid].aspect,
                    float(max(np.sqrt(np.mean(d_ok**2)), 1e-3)),
                    float(max(np.sqrt(np.mean(m_ok**2)), 1e-3)),
                )
            )
    b_rows.sort(key=lambda t: t[0])
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "12_fleet_err_vs_aspect",
            "title": "Ошибка RMS в [1.05, 3.0) от аспектного отношения L/(2R) (тест + экстраполяция)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Аспектное отношение L / (2R)", "unit": None, "scale": "log", "lim": None},
                "y": {"label": "RMS-ошибка позиции", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": [
                {"name": "Dipole", "x": [r[0] for r in b_rows], "y": [r[1] for r in b_rows], "color_group": "dipole", "style": "markers"},
                {"name": "ML Online", "x": [r[0] for r in b_rows], "y": [r[2] for r in b_rows], "color_group": "ml_online", "style": "markers"},
            ],
            "annotations": [
                {"type": "vline", "value": asp_min_tr, "label": f"Мин. train L/(2R) = {asp_min_tr:.2f}"},
                {"type": "vline", "value": asp_max_tr, "label": f"Макс. train L/(2R) = {asp_max_tr:.2f}"},
            ],
            "meta": {
                **meta_c,
                "split": "by_beacon+by_geometry_extrap",
                "n_trajectories": len(b_rows),
            },
        },
    )

    # =========================================================================
    # Группа D (13, 14, 15): наблюдаемость и затухание в дальней зоне
    # =========================================================================
    print("\n--- Группа D: наблюдаемость и затухание в дальней зоне ---", flush=True)
    # 13_obs_cross_zone_matrix (5x5: строки = режим калибровки, столбцы = 5 бинов rho)
    mat_13: list[list[float | None]] = []
    cnt_13: list[list[int]] = []
    n_pts_13 = 0
    for reg in TRAJECTORY_REGIMES:
        row_vals: list[float | None] = []
        row_cnts: list[int] = []
        cal_pairs = cals_by_regime[reg]
        for lo, hi in RHO_BINS:
            errs_cell = []
            for b_spec, cal in cal_pairs:
                # 12 тестовых точек на пару (маяк, калибровка) в бине [lo, hi)
                u = np.abs(rng.standard_normal((12, 3)))
                u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), EPS)
                u = np.maximum(u, 0.08)
                u /= np.linalg.norm(u, axis=-1, keepdims=True)
                rr = np.exp(rng.uniform(np.log(lo), np.log(hi), size=12)) * b_spec.s
                pts_g = rr[:, None] * u
                a_g, b_g = crossed_solenoids_ab(pts_g, b_spec.b0, b_spec.radius, b_spec.length, n_quad=n_quad)
                am_g, bm_g, b0u_g, _ = augment_trajectory(a_g, b_g, b_spec.b0, rng, noise_1nT)
                sol_g = correct(am_g, bm_g, cal, b0u_g, n_quad=n_quad)
                if np.any(sol_g.valid):
                    errs_cell.append(np.linalg.norm(sol_g.position[sol_g.valid] - pts_g[sol_g.valid], axis=-1) * 1e3)
                n_pts_13 += 12
            all_e = np.concatenate(errs_cell) if errs_cell else np.array([])
            row_vals.append(float(np.median(all_e)) if all_e.size else None)
            row_cnts.append(int(all_e.size))
        mat_13.append(row_vals)
        cnt_13.append(row_cnts)

    flat_13 = [v for row in mat_13 for v in row if v is not None]
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "13_obs_cross_zone_matrix",
            "title": "Матрица переносимости калибровки: медианная ошибка (мм) по режимам и зонам rho",
            "plot_type": "heatmap",
            "axes": {
                "x": {"label": "Зона теста (бин rho)", "unit": None, "scale": "linear", "lim": None},
                "y": {"label": "Режим калибровочной траектории", "unit": None, "scale": "linear", "lim": None},
                "colorbar": {"label": "Медианная ошибка, мм", "vmin": 0.0, "vmax": float(max(flat_13))},
            },
            "series": [
                {
                    "name": "cross_zone_median_mm",
                    "x_labels": RHO_BIN_LABELS,
                    "y_labels": list(TRAJECTORY_REGIMES),
                    "values": mat_13,
                    "counts": cnt_13,
                }
            ],
            "annotations": [],
            "meta": {**meta_c, "n_points": int(n_pts_13)},
        },
    )

    # 14_obs_uncertainty_by_mode
    cats = list(TRAJECTORY_REGIMES)
    series_14 = []
    for name, key, cg in (
        ("Гейт g_p1", "g1", "gate_p1"),
        ("Гейт g_dp2", "g2", "gate_dp2"),
        ("Уверенность conf", "conf", "conf"),
    ):
        means = [float(np.mean(parity_by_reg[r][key])) for r in cats]
        stds = [float(np.std(parity_by_reg[r][key])) for r in cats]
        series_14.append({"name": name, "categories": cats, "y": means, "y_err": stds, "color_group": cg})

    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "14_obs_uncertainty_by_mode",
            "title": "Средние значения гейтов и уверенности калибратора по 5 режимам траекторий",
            "plot_type": "bar_error",
            "axes": {
                "x": {"label": "Режим траектории", "unit": None, "scale": "linear", "lim": None},
                "y": {"label": "Значение гейта / уверенности", "unit": None, "scale": "linear", "lim": [0.0, 1.15]},
            },
            "series": series_14,
            "annotations": [],
            "meta": meta_c,
        },
    )

    # 15_far_field_decay (rho in [1.05, 20.0], включая точные 1.2, 5.0, 15.0, 20.0)
    rho_grid_15 = np.unique(np.concatenate([np.geomspace(1.05, 20.0, 24), np.array([1.2, 5.0, 15.0, 20.0])]))
    variants_15 = [
        ("Oracle (точные R, L)", demo_beacon.radius, demo_beacon.length, "oracle", "solid"),
        ("ML Calibrated", r_hat_demo, l_hat_demo, "ml_online", "solid"),
        ("Искажённые 1.5x (R, L)", 1.5 * demo_beacon.radius, 1.5 * demo_beacon.length, "miscal", "dashed"),
    ]
    series_15 = []
    decay_summary: dict[str, dict[str, float]] = {}
    for vname, rv, lv, cg, st in variants_15:
        ys_med = []
        decay_summary[vname] = {}
        for rho_val in rho_grid_15:
            # 24 равномерных направления в 1-м октанте на фиксированном rho_val
            u = np.abs(rng.standard_normal((24, 3)))
            u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), EPS)
            u = np.maximum(u, 0.15)
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
            pts_r = (rho_val * demo_beacon.s) * u
            a_r, b_r = crossed_solenoids_ab(pts_r, demo_beacon.b0, demo_beacon.radius, demo_beacon.length, n_quad=n_quad)
            dip_r = solve_position(a_r, b_r, demo_beacon.b0, quadrant_policy="relaxed")
            dok = dip_r.valid & np.all(np.isfinite(dip_r.points), axis=-1) & np.all(dip_r.points >= -1e-9, axis=-1)
            sol_r = solve_position_parametric(a_r, b_r, demo_beacon.b0, rv, lv, n_quad=n_quad, apply_safeguard=True)
            ok = dok & sol_r.valid
            if np.any(ok):
                rel_c = np.linalg.norm(sol_r.position[ok] - dip_r.points[ok], axis=-1) / np.maximum(
                    np.linalg.norm(dip_r.points[ok], axis=-1), EPS
                )
                med = float(max(np.median(rel_c), 1e-6))
            else:
                med = 1e-6
            ys_med.append(med)
            for key_rho in (1.2, 5.0, 15.0, 20.0):
                if abs(float(rho_val) - key_rho) < 1e-9:
                    decay_summary[vname][f"rho={key_rho}"] = med
        series_15.append({"name": vname, "x": _safe_float_list(rho_grid_15), "y": ys_med, "color_group": cg, "style": st})

    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "15_far_field_decay",
            "title": "Затухание относительного вклада компенсатора ||r_corr - r_dip|| / ||r_dip|| от rho",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Безразмерная дальность rho = r / s", "unit": None, "scale": "log", "lim": [1.05, 20.0]},
                "y": {"label": "Относительный вклад компенсатора", "unit": None, "scale": "log", "lim": None},
            },
            "series": series_15,
            "annotations": [],
            "meta": {**meta_a, "sigma_nT": 0.0, "n_points": int(len(rho_grid_15) * 24)},
        },
    )

    # =========================================================================
    # Группа E (16): кривые обучения train_nll / val_nll
    # =========================================================================
    print("\n--- Группа E: кривые обучения ---", flush=True)
    hist_path = models_dir / "history_by_beacon.json"
    if not hist_path.exists():
        raise FileNotFoundError(f"Не найден файл истории обучения {hist_path}")
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    epochs_global = list(range(1, len(hist) + 1))
    train_nll = [float(h["train_nll"]) for h in hist]
    val_nll = [float(h["val_nll"]) for h in hist]
    s1_count = sum(1 for h in hist if int(round(h.get("stage", 1))) == 1)

    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "16_train_loss_curves",
            "title": "Кривые обучения калибратора (Gaussian NLL, сплит by_beacon)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Эпоха обучения", "unit": None, "scale": "linear", "lim": [1, len(hist)]},
                "y": {"label": "Gaussian NLL", "unit": None, "scale": "linear", "lim": None},
            },
            "series": [
                {"name": "train_nll", "x": epochs_global, "y": train_nll, "color_group": "train", "style": "solid"},
                {"name": "val_nll", "x": epochs_global, "y": val_nll, "color_group": "val", "style": "solid"},
            ],
            "annotations": [
                {"type": "vline", "value": float(s1_count) + 0.5, "label": f"Переход Curriculum Stage 1 -> Stage 2 (ep {s1_count})"}
            ],
            "meta": {
                "seed": seed,
                "split": "by_beacon",
                "sigma_nT": None,
                "checkpoint": str(ckpt_by_beacon.name),
                "beacon_params": None,
                "n_trajectories": None,
                "n_points": len(hist),
            },
        },
    )

    elapsed = time.perf_counter() - t_start
    summary = {
        "elapsed_seconds": elapsed,
        "angle_map_max_before_mm": float(max(valid_before)),
        "angle_map_max_after_mm": float(max(valid_after)),
        "angle_map_med_before_mm": float(np.median(valid_before)),
        "angle_map_med_after_mm": float(np.median(valid_after)),
        "cross_zone_matrix_mm": {
            reg: {lbl: mat_13[i][j] for j, lbl in enumerate(RHO_BIN_LABELS)}
            for i, reg in enumerate(TRAJECTORY_REGIMES)
        },
        "far_field_decay": decay_summary,
    }

    print(f"\n=== Сводка ключевых чисел Спринта 1 (собрано за {elapsed:.1f} с) ===")
    print(
        f"Графики 06/07 (угловая карта rho in [1.2, 2.0]): "
        f"до (Dipole) max={summary['angle_map_max_before_mm']:.2f} мм (med={summary['angle_map_med_before_mm']:.2f} мм) -> "
        f"после (ML Online) max={summary['angle_map_max_after_mm']:.2f} мм (med={summary['angle_map_med_after_mm']:.2f} мм)"
    )
    print("\nГрафик 13 (матрица переносимости, медианная ошибка в мм):")
    print("  Режим       | " + " | ".join(f"{lbl:>11s}" for lbl in RHO_BIN_LABELS))
    for i, reg in enumerate(TRAJECTORY_REGIMES):
        vals_str = " | ".join(f"{(mat_13[i][j] or 0.0):11.2f}" for j in range(len(RHO_BIN_LABELS)))
        print(f"  {reg:11s} | {vals_str}")
    print("\nГрафик 15 (относительный вклад компенсатора ||r_corr - r_dip|| / ||r_dip||):")
    for vname, d in decay_summary.items():
        pts_s = ", ".join(f"{k}: {v:.2e}" for k, v in d.items())
        print(f"  {vname:26s} -> {pts_s}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "cache")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "models")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "viz" / "sprint1" / "data")
    parser.add_argument("--n-quad", type=int, default=16)
    parser.add_argument("--n-beacon-trajs", type=int, default=100)
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch не установлен. Установите CPU-версию (`uv sync --extra ml`) и повторите запуск."
        ) from exc

    collect_all(
        args.cache_dir,
        args.models_dir,
        args.out_dir,
        seed=args.seed,
        n_quad=args.n_quad,
        n_beacon_trajs=args.n_beacon_trajs,
    )


if __name__ == "__main__":
    main()
