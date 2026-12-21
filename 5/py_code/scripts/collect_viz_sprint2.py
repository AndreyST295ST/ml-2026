#!/usr/bin/env python3
"""Спринт 2 — Сбор данных стресс-тестов и ограничений 2P-модели (JSON-first).

Прогоняет 5 пакетов стресс-тестов на обученном чекпоинте Фазы 1 (``by_beacon``) без
изменения ядра и сохраняет 5 самодостаточных JSON-файлов (``schema_version = "1.0"``,
без ``NaN``/``Inf``) в ``reports/viz/sprint2/data/<plot_id>.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mag_nav.ml.calibrator import CalibratorState, correct, load_calibrator_checkpoint
from mag_nav.ml.config import available_cpu_count
from mag_nav.ml.perturbations import (
    b0_theoretical_rel_error_pct,
    field_coil_asymmetry_4p,
    field_non_orthogonal,
    field_sz_offset,
)
from mag_nav.ml.trajectory_dataset import (
    BeaconSpec,
    TrajectoryCache,
    generate_trajectory_points,
    split_beacons,
)
from mag_nav.navigation.parametric_decoder import crossed_solenoids_ab, solve_position_parametric
from mag_nav.navigation.position import solve_position

EPS: float = 1e-30
_WORKER_MODEL: Any = None


def _init_worker(ckpt_path_str: str) -> None:
    global _WORKER_MODEL
    import torch

    torch.set_num_threads(1)
    _WORKER_MODEL, _ = load_calibrator_checkpoint(ckpt_path_str, device="cpu")


def _save_plot_json(out_dir: Path, payload: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{payload['plot_id']}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"  [json] {path.name} ({path.stat().st_size / 1024:.1f} КБ)", flush=True)
    return path


def _eval_stress_traj(
    task: tuple[BeaconSpec, NDArray[np.float64], str, float, float, int, int, bool],
    model: Any | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Оценить Dipole, ML Online и Oracle 2P на одной траектории при заданном возмущении."""
    beacon, pts, mode, param_val, sigma_nT, seed, n_quad, rel_pct = task
    mdl = _WORKER_MODEL if model is None else model
    rng = np.random.default_rng(seed)

    b0_true = beacon.b0
    b0_used = b0_true

    if mode == "sz_offset":
        a_tr, b_tr = field_sz_offset(pts, b0_true, beacon.radius, beacon.length, param_val * 1e-3, n_quad=n_quad)
    elif mode == "non_orthogonality":
        a_tr, b_tr = field_non_orthogonal(pts, b0_true, beacon.radius, beacon.length, param_val, n_quad=n_quad)
    elif mode == "asymmetry_4p":
        a_tr, b_tr = field_coil_asymmetry_4p(pts, b0_true, beacon.radius, beacon.length, param_val, n_quad=n_quad)
    elif mode == "b0_mismatch":
        a_tr, b_tr = crossed_solenoids_ab(pts, b0_true, beacon.radius, beacon.length, n_quad=n_quad)
        b0_used = b0_true * (1.0 + param_val / 100.0)
    elif mode == "noise_sweep":
        a_tr, b_tr = crossed_solenoids_ab(pts, b0_true, beacon.radius, beacon.length, n_quad=n_quad)
        sigma_nT = param_val
    else:
        raise ValueError(f"Неизвестный режим стресс-теста: {mode}")

    sigma_T = float(sigma_nT) * 1e-9
    if sigma_T > 0.0:
        a_m = a_tr + rng.normal(0.0, sigma_T, size=a_tr.shape)
        b_m = b_tr + rng.normal(0.0, sigma_T, size=b_tr.shape)
    else:
        a_m, b_m = a_tr, b_tr

    t_len = pts.shape[0]
    r_true_norm = np.maximum(np.linalg.norm(pts, axis=-1), EPS)
    rho_t = r_true_norm / beacon.s

    def _err_metric(est: NDArray[np.float64], ok: NDArray[np.bool_]) -> NDArray[np.float64]:
        d = np.linalg.norm(est - pts, axis=-1)
        val = (d / r_true_norm * 100.0) if rel_pct else (d * 1e3)
        return np.where(ok, val, np.nan)

    # 1. Dipole
    dip = solve_position(a_m, b_m, b0_used, quadrant_policy="relaxed")
    dip_ok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
    dip_e = _err_metric(dip.points, dip_ok)

    # 2. ML Online (полный каузальный CalibratorState.update + correct)
    state = CalibratorState(mdl, b0_used, init_window=16)
    ml_pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    ml_ok = np.zeros(t_len, dtype=np.bool_)
    prev_p = None
    for t in range(t_len):
        cal_t = state.update(a_m[t], b_m[t])
        sol_t = correct(a_m[t], b_m[t], cal_t, b0_used, r_init=prev_p, n_quad=n_quad)
        ml_pos[t] = sol_t.position
        ml_ok[t] = bool(sol_t.valid)
        if bool(sol_t.valid):
            prev_p = sol_t.position
    ml_e = _err_metric(ml_pos, ml_ok)

    # 3. Oracle 2P (номинальные невозмущённые R, L)
    or_pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    or_ok = np.zeros(t_len, dtype=np.bool_)
    prev_p = None
    for t in range(t_len):
        sol_o = solve_position_parametric(
            a_m[t], b_m[t], b0_used, beacon.radius, beacon.length,
            r_init=prev_p, n_quad=n_quad, apply_safeguard=True,
        )
        or_pos[t] = sol_o.position
        or_ok[t] = bool(sol_o.valid)
        if bool(sol_o.valid):
            prev_p = sol_o.position
    or_e = _err_metric(or_pos, or_ok)

    return {
        "rho": rho_t,
        "dip_e": dip_e,
        "dip_ok": dip_ok,
        "ml_e": ml_e,
        "ml_ok": ml_ok,
        "or_e": or_e,
        "or_ok": or_ok,
    }


def _agg_zone(outputs: list[dict[str, Any]], key_e: str, key_ok: str, rho_lo: float, rho_hi: float) -> tuple[float, float, float, int]:
    rhos = np.concatenate([o["rho"] for o in outputs])
    errs = np.concatenate([o[key_e] for o in outputs])
    oks = np.concatenate([o[key_ok] for o in outputs])
    m = (rhos >= rho_lo) & (rhos <= rho_hi if rho_hi >= 15.0 else rhos < rho_hi)
    sub_e = errs[m]
    sub_ok = oks[m] & np.isfinite(sub_e)
    n_tot = int(np.sum(m))
    valid_rate = float(np.sum(sub_ok) / max(n_tot, 1))
    e_ok = sub_e[sub_ok]
    if e_ok.size == 0:
        return 1e-3, 1e-3, 0.0, n_tot
    return float(max(np.median(e_ok), 1e-3)), float(max(np.percentile(e_ok, 95), 1e-3)), valid_rate, n_tot


def _run_sweep(
    ckpt_path: Path,
    model: Any,
    near_trajs: list[tuple[BeaconSpec, NDArray[np.float64]]],
    far_trajs: list[tuple[BeaconSpec, NDArray[np.float64]]] | None,
    mode: str,
    grid: list[float],
    *,
    sigma_nT: float,
    seed: int,
    n_quad: int,
    n_workers: int,
    rel_pct: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[{mode}] сетка ({len(grid)} точек) × {len(near_trajs)} ближних траекторий...", flush=True)

    dip_p50, dip_p95, dip_vr = [], [], []
    ml_p50, ml_p95, ml_vr = [], [], []
    or_p50, or_p95, or_vr = [], [], []
    far_ml_p50, far_ml_p95, far_ml_vr = [], [], []
    total_pts = 0

    eff_workers = max(1, min(n_workers, len(near_trajs)))

    def _run_batch(tasks: list[tuple]) -> list[dict[str, Any]]:
        if eff_workers == 1:
            return [_eval_stress_traj(t, model=model) for t in tasks]
        chunksize = max(1, len(tasks) // (eff_workers * 4))
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_worker,
            initargs=(str(ckpt_path),),
        ) as pool:
            return list(pool.map(_eval_stress_traj, tasks, chunksize=chunksize))

    for g_idx, gval in enumerate(grid):
        child_seeds = np.random.SeedSequence([seed, g_idx, 77]).spawn(len(near_trajs))
        tasks_near = [
            (b, pts, mode, float(gval), sigma_nT, int(cs.generate_state(1, dtype=np.uint32)[0]), n_quad, rel_pct)
            for (b, pts), cs in zip(near_trajs, child_seeds, strict=True)
        ]
        outs = _run_batch(tasks_near)
        d50, d95, dvr, n_p = _agg_zone(outs, "dip_e", "dip_ok", 1.05, 3.0)
        m50, m95, mvr, _ = _agg_zone(outs, "ml_e", "ml_ok", 1.05, 3.0)
        o50, o95, ovr, _ = _agg_zone(outs, "or_e", "or_ok", 1.05, 3.0)
        dip_p50.append(d50); dip_p95.append(d95); dip_vr.append(dvr)
        ml_p50.append(m50); ml_p95.append(m95); ml_vr.append(mvr)
        or_p50.append(o50); or_p95.append(o95); or_vr.append(ovr)
        total_pts += n_p

        far_msg = ""
        if far_trajs is not None:
            f_seeds = np.random.SeedSequence([seed, g_idx, 99]).spawn(len(far_trajs))
            tasks_far = [
                (b, pts, mode, float(gval), sigma_nT, int(cs.generate_state(1, dtype=np.uint32)[0]), n_quad, rel_pct)
                for (b, pts), cs in zip(far_trajs, f_seeds, strict=True)
            ]
            f_outs = _run_batch(tasks_far)
            f50, f95, fvr, n_fp = _agg_zone(f_outs, "ml_e", "ml_ok", 5.0, 15.0)
            far_ml_p50.append(f50); far_ml_p95.append(f95); far_ml_vr.append(fvr)
            total_pts += n_fp
            far_msg = f" | ML far={f50:.2f}"

        unit = "%" if rel_pct else "мм"
        print(f"  val={gval:6.2f}: Dip={d50:6.2f}{unit}, ML={m50:6.2f}{unit} (p95={m95:6.2f}, val={mvr*100:5.1f}%), Or2P={o50:6.2f}{unit}{far_msg}", flush=True)

    print(f"  [{mode}] готово за {time.perf_counter() - t0:.1f} с", flush=True)
    return {
        "grid": [float(v) for v in grid],
        "dipole": {"p50": dip_p50, "p95": dip_p95, "valid_rate": dip_vr},
        "ml_online": {"p50": ml_p50, "p95": ml_p95, "valid_rate": ml_vr},
        "oracle_2p": {"p50": or_p50, "p95": or_p95, "valid_rate": or_vr},
        "ml_online_far": {"p50": far_ml_p50, "p95": far_ml_p95, "valid_rate": far_ml_vr} if far_trajs is not None else None,
        "n_points": int(total_pts),
    }


def _find_breakdown(grid: list[float], ml_p50: list[float], dip_p50: list[float], thresh: float) -> tuple[str, str]:
    # Сортируем по |val| для симметричных сеток (например, B0 или k вокруг 1.0)
    gt_thresh = next((v for v, y in zip(grid, ml_p50) if y > thresh), None)
    lose_dip = next((v for v, y, yd in zip(grid, ml_p50, dip_p50) if y >= yd), None)
    return (
        "не достигнут" if gt_thresh is None else f"{gt_thresh:g}",
        "не достигнут" if lose_dip is None else f"{lose_dip:g}",
    )


def collect_sprint2(
    cache_dir: Path,
    models_dir: Path,
    out_dir: Path,
    *,
    seed: int = 20260401,
    n_quad: int = 16,
    trajs_per_beacon: int = 5,
    n_workers: int = 0,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    rng = np.random.default_rng(seed)
    workers = available_cpu_count() if n_workers == 0 else max(1, int(n_workers))

    cache = TrajectoryCache.load(cache_dir)
    ckpt = models_dir / "calibrator_by_beacon.pt"
    model, _ = load_calibrator_checkpoint(ckpt, device="cpu")
    splits = split_beacons(cache.beacons, "by_beacon", seed=seed)
    beacon_by_id = {b.beacon_id: b for b in cache.beacons}
    test_beacons = [beacon_by_id[i] for i in sorted(splits["test"])]

    # Генерируем единый статистически стабильный набор >= 50 rich-траекторий в ближней зоне
    # и набор far_only траекторий для s2_01 и s2_05
    near_trajs: list[tuple[BeaconSpec, NDArray[np.float64]]] = []
    far_trajs: list[tuple[BeaconSpec, NDArray[np.float64]]] = []
    for b in test_beacons:
        for _ in range(trajs_per_beacon):
            pts_n = generate_trajectory_points(b, "rich", rng)
            near_trajs.append((b, pts_n))
        for _ in range(max(2, trajs_per_beacon // 2)):
            pts_f = generate_trajectory_points(b, "far_only", rng)
            far_trajs.append((b, pts_f))

    print(
        f"Спринт 2: тестовых маяков={len(test_beacons)}, ближних rich-траекторий={len(near_trajs)}, "
        f"дальних траекторий={len(far_trajs)}, workers={workers}, n_quad={n_quad}",
        flush=True,
    )

    def _base_meta(sigma_val: float | None, n_pts: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        d = {
            "seed": seed,
            "split": "by_beacon",
            "sigma_nT": sigma_val,
            "checkpoint": ckpt.name,
            "beacon_params": None,
            "n_beacons": len(test_beacons),
            "n_trajectories": len(near_trajs),
            "n_points": int(n_pts),
        }
        if extra:
            d.update(extra)
        return d

    def _std_series(res: dict[str, Any], include_far: bool = False) -> list[dict[str, Any]]:
        g = res["grid"]
        ser = [
            {"name": "Dipole", "x": g, "y": res["dipole"]["p50"], "y_p50": res["dipole"]["p50"], "y_p95": res["dipole"]["p95"], "valid_rate": res["dipole"]["valid_rate"], "color_group": "dipole", "style": "dashed"},
            {"name": "ML Online", "x": g, "y": res["ml_online"]["p50"], "y_p50": res["ml_online"]["p50"], "y_p95": res["ml_online"]["p95"], "valid_rate": res["ml_online"]["valid_rate"], "color_group": "ml_online", "style": "solid"},
            {"name": "Oracle 2P", "x": g, "y": res["oracle_2p"]["p50"], "y_p50": res["oracle_2p"]["p50"], "y_p95": res["oracle_2p"]["p95"], "valid_rate": res["oracle_2p"]["valid_rate"], "color_group": "oracle", "style": "solid"},
        ]
        if include_far and res["ml_online_far"] is not None:
            ser.append(
                {
                    "name": "ML Online (дальняя зона [5, 15])",
                    "x": g,
                    "y": res["ml_online_far"]["p50"],
                    "y_p50": res["ml_online_far"]["p50"],
                    "valid_rate": res["ml_online_far"]["valid_rate"],
                    "color_group": "ml_online_far",
                    "style": "dashed",
                }
            )
        return ser

    # 1. s2_01_sz_offset
    g1 = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0]
    r1 = _run_sweep(ckpt, model, near_trajs, far_trajs, "sz_offset", g1, sigma_nT=1.0, seed=seed + 1, n_quad=n_quad, n_workers=workers)
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "s2_01_sz_offset",
            "title": "Стресс-тест: осевое смещение центра катушек s_z (sigma = 1 нТл)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Смещение центра катушек s_z", "unit": "мм", "scale": "linear", "lim": [0.0, 10.0]},
                "y": {"label": "Ошибка позиции (p50 и p95)", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": _std_series(r1, include_far=True),
            "annotations": [{"type": "vline", "value": 1.0, "label": "Допуск центровки (1.0 мм)"}],
            "meta": _base_meta(1.0, r1["n_points"]),
        },
    )

    # 2. s2_02_non_orthogonality
    g2 = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0]
    r2 = _run_sweep(ckpt, model, near_trajs, None, "non_orthogonality", g2, sigma_nT=1.0, seed=seed + 2, n_quad=n_quad, n_workers=workers)
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "s2_02_non_orthogonality",
            "title": "Стресс-тест: неортогональность катушек delta_alpha (sigma = 1 нТл)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Отклонение от 90° (delta_alpha)", "unit": "град", "scale": "linear", "lim": [0.0, 5.0]},
                "y": {"label": "Ошибка позиции (p50 и p95)", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": _std_series(r2),
            "annotations": [{"type": "vline", "value": 1.0, "label": "Ориентир 1.0°"}],
            "meta": _base_meta(1.0, r2["n_points"]),
        },
    )

    # 3. s2_03_coil_asymmetry_4p
    g3 = [0.70, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.30]
    r3 = _run_sweep(ckpt, model, near_trajs, None, "asymmetry_4p", g3, sigma_nT=1.0, seed=seed + 3, n_quad=n_quad, n_workers=workers)
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "s2_03_coil_asymmetry_4p",
            "title": "Стресс-тест: асимметрия радиусов катушек k = R_y / R_x (выход за 2P в 4P)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Отношение радиусов k = R_y / R_x", "unit": None, "scale": "linear", "lim": [0.70, 1.30]},
                "y": {"label": "Ошибка позиции (p50 и p95)", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": _std_series(r3),
            "annotations": [{"type": "vline", "value": 1.0, "label": "Симметричный 2P-идеал (k = 1.0)"}],
            "meta": _base_meta(1.0, r3["n_points"]),
        },
    )

    # 4. s2_04_b0_mismatch
    g4 = [-5.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 5.0]
    r4 = _run_sweep(ckpt, model, near_trajs, None, "b0_mismatch", g4, sigma_nT=1.0, seed=seed + 4, n_quad=n_quad, n_workers=workers, rel_pct=True)
    theo_b0 = [float(max(v, 1e-3)) for v in b0_theoretical_rel_error_pct(g4)]
    ser4 = _std_series(r4) + [
        {
            "name": "Теория |(1 + delta)^(1/3) - 1|",
            "x": r4["grid"],
            "y": theo_b0,
            "color_group": "theory",
            "style": "dashed",
        }
    ]
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "s2_04_b0_mismatch",
            "title": "Стресс-тест: ошибка паспортной константы B0 (относительная ошибка, %)",
            "plot_type": "line",
            "axes": {
                "x": {"label": "Ошибка паспортного B0 (delta)", "unit": "%", "scale": "linear", "lim": [-5.0, 5.0]},
                "y": {"label": "Относительная ошибка позиции (p50 и p95)", "unit": "%", "scale": "log", "lim": None},
            },
            "series": ser4,
            "annotations": [
                {"type": "vline", "value": -1.0, "label": "Бюджет Фазы 1 (-1%)"},
                {"type": "vline", "value": 1.0, "label": "Бюджет Фазы 1 (+1%)"},
            ],
            "meta": _base_meta(1.0, r4["n_points"]),
        },
    )

    # 5. s2_05_noise_sweep
    g5 = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    r5 = _run_sweep(ckpt, model, near_trajs, far_trajs, "noise_sweep", g5, sigma_nT=1.0, seed=seed + 5, n_quad=n_quad, n_workers=workers)
    _save_plot_json(
        out_dir,
        {
            "schema_version": "1.0",
            "plot_id": "s2_05_noise_sweep",
            "title": "Стресс-тест: влияние уровня аддитивного шума датчика sigma",
            "plot_type": "line",
            "axes": {
                "x": {"label": "СКО шума датчика sigma", "unit": "нТл", "scale": "log", "lim": [0.1, 100.0]},
                "y": {"label": "Ошибка позиции (p50 и p95)", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": _std_series(r5, include_far=True),
            "annotations": [{"type": "vline", "value": 1.0, "label": "Номинальный шум (1 нТл)"}],
            "meta": _base_meta(None, r5["n_points"]),
        },
    )

    # Итоговая таблица порогов «поломки»
    print(f"\n=== Таблица порогов «поломки» Спринта 2 (всего {time.perf_counter() - t_all:.1f} с) ===")
    print("| Возмущение | ML p50 > 20 мм (для B0: > 2%) | ML теряет преимущество над Dipole | Min valid_rate ML |")
    print("|---|---|---|---|")
    rows = [
        ("s_z (мм)", r1, 20.0),
        ("delta_alpha (град)", r2, 20.0),
        ("k = R_y/R_x (4P)", r3, 20.0),
        ("delta B0 (%)", r4, 2.0),
        ("sigma шума (нТл)", r5, 20.0),
    ]
    for name, res, thr in rows:
        b1, b2 = _find_breakdown(res["grid"], res["ml_online"]["p50"], res["dipole"]["p50"], thr)
        min_vr = min(res["ml_online"]["valid_rate"]) * 100.0
        print(f"| {name} | {b1} | {b2} | {min_vr:.1f}% |")

    return {"s2_01": r1, "s2_02": r2, "s2_03": r3, "s2_04": r4, "s2_05": r5}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "cache")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "models")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "viz" / "sprint2" / "data")
    parser.add_argument("--n-quad", type=int, default=16)
    parser.add_argument("--trajs-per-beacon", type=int, default=5)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch не установлен. Установите CPU-версию (`uv sync --extra ml`) и повторите запуск."
        ) from exc

    collect_sprint2(
        args.cache_dir,
        args.models_dir,
        args.out_dir,
        seed=args.seed,
        n_quad=args.n_quad,
        trajs_per_beacon=args.trajs_per_beacon,
        n_workers=args.workers,
    )


if __name__ == "__main__":
    main()
