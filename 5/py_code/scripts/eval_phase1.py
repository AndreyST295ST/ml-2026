#!/usr/bin/env python3
"""Фаза 1 (Задача 5): полная приёмка калибратора CrossedSolenoids против Dipole, Causal EKF и Oracle LM.

Выводит полный читаемый отчёт в консоль и сохраняет ``phase1_report.md`` и ``phase1_report.json``:
- сводка всех 5 критериев приёмки Фазы 1 по сплитам ``by_beacon`` и ``by_geometry_extrap``;
- таблицы RMS, p95 и ``valid_rate`` по бинам ``rho`` для ``sigma = 0`` и ``sigma = 1 нТл``;
- диагностика худших кадров ``ML Online`` в ``[2.0, 3.0)`` (причина скачков);
- разбивка точности энкодера ``(p1, dp2, R_hat, L_hat)`` и калибровки неопределённости
  (``std_hat``, 2-sigma coverage, гейты ``g_p1, g_dp2``, ``conf``) по 5 режимам траекторий;
- профилирование: время одного каузального шага ``CalibratorState.update + correct`` (мс/кадр)
  и время обучения из метаданных чекпоинтов.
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

from mag_nav.ml.calibrator import (
    CalibratorState,
    calibrate,
    correct,
    load_calibrator_checkpoint,
)
from mag_nav.ml.config import available_cpu_count
from mag_nav.ml.ekf_baseline import CVEKFConfig, run_causal_cv_ekf, tune_cv_ekf_on_val
from mag_nav.ml.trajectory_dataset import (
    TRAJECTORY_REGIMES,
    NoiseAugmentConfig,
    TrajectoryCache,
    TrajectoryRecord,
    augment_trajectory,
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

_WORKER_MODEL: Any = None


def _init_eval_worker(ckpt_path_str: str) -> None:
    global _WORKER_MODEL
    import torch

    torch.set_num_threads(1)
    _WORKER_MODEL, _ = load_calibrator_checkpoint(ckpt_path_str, device="cpu")


def _bin_stats(err: NDArray[np.float64], valid: NDArray[np.bool_]) -> dict[str, float]:
    mask = np.asarray(valid, dtype=bool) & np.isfinite(err)
    e = err[mask]
    n_tot = int(err.size)
    if e.size == 0:
        return {"n": 0, "n_total": n_tot, "valid_rate": 0.0, "rms_mm": float("nan"), "p95_mm": float("nan")}
    return {
        "n": int(e.size),
        "n_total": n_tot,
        "valid_rate": float(e.size / max(n_tot, 1)),
        "rms_mm": float(np.sqrt(np.mean(e**2)) * 1e3),
        "p95_mm": float(np.percentile(e, 95) * 1e3),
    }


def _eval_single_trajectory(
    task: tuple[TrajectoryRecord, CVEKFConfig, NoiseAugmentConfig, int, int],
    model: Any | None = None,
) -> dict[str, Any]:
    """Оценить все 4 системы на одной траектории и собрать диагностику энкодера."""
    rec, ekf_cfg, noise_cfg, traj_seed, n_quad = task
    mdl = _WORKER_MODEL if model is None else model
    rng = np.random.default_rng(traj_seed)

    a_m, b_m, b0_used, _ = augment_trajectory(rec.a_true, rec.b_true, rec.b0_true, rng, noise_cfg)
    t_len = rec.r_true.shape[0]
    rho_t = np.linalg.norm(rec.r_true, axis=-1) / rec.s

    # 1. Pure Dipole
    dip = solve_position(a_m, b_m, b0_used, quadrant_policy="relaxed")
    dip_ok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
    dip_e = np.where(dip_ok, np.linalg.norm(dip.points - rec.r_true, axis=-1), np.nan)

    # 2. Causal CV-EKF
    ekf_pos = run_causal_cv_ekf(dip.points, dip_ok, ekf_cfg)
    ekf_ok = np.all(np.isfinite(ekf_pos), axis=-1)
    ekf_e = np.where(ekf_ok, np.linalg.norm(ekf_pos - rec.r_true, axis=-1), np.nan)

    # 3a. ML Offline
    cal_off = calibrate(mdl, a_m, b_m, b0_used, init_window=16)
    alpha = (b0_used / rec.b0_true) ** (1.0 / 3.0)
    p1_true, dp2_true = rl_to_canonical((rec.radius * alpha) / cal_off.r0, (rec.length * alpha) / cal_off.r0)

    off_pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    off_val = np.zeros(t_len, dtype=np.bool_)
    if cal_off.R_hat == 0.0 and cal_off.L_hat == 0.0 and np.all(dip_ok):
        off_pos = dip.points.copy()
        off_val = dip_ok.copy()
    else:
        prev_p = None
        for t in range(t_len):
            st = correct(a_m[t], b_m[t], cal_off, b0_used, r_init=prev_p, n_quad=n_quad)
            off_pos[t] = st.position
            off_val[t] = bool(st.valid)
            if bool(st.valid):
                prev_p = st.position
    off_e = np.where(off_val, np.linalg.norm(off_pos - rec.r_true, axis=-1), np.nan)

    # 3b. ML Causal Online
    state = CalibratorState(mdl, b0_used, init_window=16)
    on_pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    on_val = np.zeros(t_len, dtype=np.bool_)
    on_r_hat = np.zeros(t_len, dtype=np.float64)
    on_l_hat = np.zeros(t_len, dtype=np.float64)
    on_conf = np.zeros(t_len, dtype=np.float64)
    prev_p = None
    for t in range(t_len):
        cal_t = state.update(a_m[t], b_m[t])
        on_r_hat[t] = cal_t.R_hat
        on_l_hat[t] = cal_t.L_hat
        on_conf[t] = cal_t.conf
        sol_t = correct(a_m[t], b_m[t], cal_t, b0_used, r_init=prev_p, n_quad=n_quad)
        on_pos[t] = sol_t.position
        on_val[t] = bool(sol_t.valid)
        if bool(sol_t.valid):
            prev_p = sol_t.position
    on_e = np.where(on_val, np.linalg.norm(on_pos - rec.r_true, axis=-1), np.nan)

    # Диагностика худшего кадра ML Online в [2.0, 3.0) на этой траектории
    worst_2_3: dict[str, Any] | None = None
    m23 = (rho_t >= 2.0) & (rho_t < 3.0) & on_val & np.isfinite(on_e)
    if np.any(m23):
        idx23 = np.flatnonzero(m23)
        j = int(idx23[int(np.argmax(on_e[idx23]))])
        worst_2_3 = {
            "beacon_id": rec.beacon_id,
            "traj_id": rec.traj_id,
            "aspect": float(rec.aspect),
            "regime": rec.regime,
            "t": j,
            "T": t_len,
            "rho": float(rho_t[j]),
            "err_online_mm": float(on_e[j] * 1e3),
            "err_offline_mm": float(off_e[j] * 1e3) if np.isfinite(off_e[j]) else float("nan"),
            "err_dip_mm": float(dip_e[j] * 1e3) if np.isfinite(dip_e[j]) else float("nan"),
            "conf_t": float(on_conf[j]),
            "R_ratio": float(on_r_hat[j] / max(rec.radius, EPS)),
            "L_ratio": float(on_l_hat[j] / max(rec.length, EPS)),
        }

    # 4. Oracle LM
    or_pos = np.full((t_len, 3), np.nan, dtype=np.float64)
    or_val = np.zeros(t_len, dtype=np.bool_)
    prev_p = None
    for t in range(t_len):
        sol_or = solve_position_parametric(
            a_m[t], b_m[t], b0_used, rec.radius, rec.length,
            r_init=prev_p, n_quad=n_quad, apply_safeguard=True,
        )
        or_pos[t] = sol_or.position
        or_val[t] = bool(sol_or.valid)
        if bool(sol_or.valid):
            prev_p = sol_or.position
    or_e = np.where(or_val, np.linalg.norm(or_pos - rec.r_true, axis=-1), np.nan)

    return {
        "rho": rho_t,
        "regime": rec.regime,
        "s": rec.s,
        "worst_online_2_3": worst_2_3,
        "encoder_diag": {
            "regime": rec.regime,
            "p1_true": float(p1_true),
            "dp2_true": float(dp2_true),
            "p1_raw": float(cal_off.p1_raw),
            "dp2_raw": float(cal_off.dp2_raw),
            "p1_eff": float(cal_off.p1),
            "dp2_eff": float(cal_off.dp2),
            "std_p1": float(cal_off.std_p1),
            "std_dp2": float(cal_off.std_dp2),
            "gate_p1": float(cal_off.gate_p1),
            "gate_dp2": float(cal_off.gate_dp2),
            "conf": float(cal_off.conf),
            "rel_err_R": float(abs(cal_off.R_hat - rec.radius) / max(rec.radius, EPS)),
            "rel_err_L": float(abs(cal_off.L_hat - rec.length) / max(rec.length, EPS)),
        },
        "errs": {
            "dipole": dip_e,
            "ekf": ekf_e,
            "ml_offline": off_e,
            "ml_online": on_e,
            "oracle_lm": or_e,
        },
        "vals": {
            "dipole": dip_ok,
            "ekf": ekf_ok,
            "ml_offline": off_val,
            "ml_online": on_val,
            "oracle_lm": or_val,
        },
    }


def _aggregate_encoder_by_regime(diags: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for reg in TRAJECTORY_REGIMES:
        sub = [d for d in diags if d["regime"] == reg]
        if not sub:
            continue
        e_p1_raw = np.array([d["p1_raw"] - d["p1_true"] for d in sub], dtype=np.float64)
        e_dp2_raw = np.array([d["dp2_raw"] - d["dp2_true"] for d in sub], dtype=np.float64)
        e_p1_eff = np.array([d["p1_eff"] - d["p1_true"] for d in sub], dtype=np.float64)
        e_dp2_eff = np.array([d["dp2_eff"] - d["dp2_true"] for d in sub], dtype=np.float64)
        std_p1 = np.array([d["std_p1"] for d in sub], dtype=np.float64)
        std_dp2 = np.array([d["std_dp2"] for d in sub], dtype=np.float64)
        cov_p1_2s = float(np.mean(np.abs(e_p1_raw) <= 2.0 * np.maximum(std_p1, EPS)))
        cov_dp2_2s = float(np.mean(np.abs(e_dp2_raw) <= 2.0 * np.maximum(std_dp2, EPS)))
        out[reg] = {
            "n_trajs": len(sub),
            "rmse_p1_raw": float(np.sqrt(np.mean(e_p1_raw**2))),
            "rmse_dp2_raw": float(np.sqrt(np.mean(e_dp2_raw**2))),
            "rmse_p1_eff": float(np.sqrt(np.mean(e_p1_eff**2))),
            "rmse_dp2_eff": float(np.sqrt(np.mean(e_dp2_eff**2))),
            "med_rel_err_R": float(np.median([d["rel_err_R"] for d in sub])),
            "med_rel_err_L": float(np.median([d["rel_err_L"] for d in sub])),
            "mean_std_p1": float(np.mean(std_p1)),
            "mean_std_dp2": float(np.mean(std_dp2)),
            "cov_2sigma_p1": cov_p1_2s,
            "cov_2sigma_dp2": cov_dp2_2s,
            "mean_gate_p1": float(np.mean([d["gate_p1"] for d in sub])),
            "mean_gate_dp2": float(np.mean([d["gate_dp2"] for d in sub])),
            "mean_conf": float(np.mean([d["conf"] for d in sub])),
        }
    return out


def _evaluate_split_noise_mode(
    ckpt_path: Path,
    model: Any,
    test_records: list[TrajectoryRecord],
    ekf_cfg: CVEKFConfig,
    noise_cfg: NoiseAugmentConfig,
    *,
    seed: int,
    n_quad: int,
    n_workers: int,
    label: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    child_seeds = np.random.SeedSequence(seed).spawn(len(test_records))
    tasks = [
        (rec, ekf_cfg, noise_cfg, int(cs.generate_state(1, dtype=np.uint32)[0]), n_quad)
        for rec, cs in zip(test_records, child_seeds, strict=True)
    ]

    eff_workers = max(1, min(n_workers, len(tasks)))
    print(f"  [{label}] оценка {len(tasks)} траекторий (workers={eff_workers}, n_quad={n_quad})...", end=" ", flush=True)
    if eff_workers == 1:
        outputs = [_eval_single_trajectory(task, model=model) for task in tasks]
    else:
        chunksize = max(1, len(tasks) // (eff_workers * 4))
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_eval_worker,
            initargs=(str(ckpt_path),),
        ) as pool:
            outputs = list(pool.map(_eval_single_trajectory, tasks, chunksize=chunksize))
    print(f"готово за {time.perf_counter() - t0:.1f} с", flush=True)

    methods = ("dipole", "ekf", "ml_offline", "ml_online", "oracle_lm")
    rhos_all = [o["rho"] for o in outputs]
    regimes_all = [np.full(len(o["rho"]), o["regime"]) for o in outputs]
    beacon_s_all = [np.full(len(o["rho"]), o["s"]) for o in outputs]
    enc_diags = [o["encoder_diag"] for o in outputs]

    worst_list = [o["worst_online_2_3"] for o in outputs if o["worst_online_2_3"] is not None]
    worst_list.sort(key=lambda d: d["err_online_mm"], reverse=True)

    rho_cat = np.concatenate(rhos_all)
    reg_cat = np.concatenate(regimes_all)
    s_cat = np.concatenate(beacon_s_all)
    e_cat = {m: np.concatenate([o["errs"][m] for o in outputs]) for m in methods}
    v_cat = {m: np.concatenate([o["vals"][m] for o in outputs]) for m in methods}

    by_bin: dict[str, Any] = {}
    for (lo, hi), lbl in zip(RHO_BINS, RHO_BIN_LABELS, strict=True):
        m_bin = (rho_cat >= lo) & (rho_cat <= hi if hi == 15.0 else rho_cat < hi)
        by_bin[lbl] = {m: _bin_stats(e_cat[m][m_bin], v_cat[m][m_bin]) for m in methods}

    m_near = (rho_cat >= 1.05) & (rho_cat < 3.0)
    near_105_30 = {m: _bin_stats(e_cat[m][m_near], v_cat[m][m_near]) for m in methods}

    s_med = float(np.median(s_cat))
    do_no_harm: dict[str, Any] = {}
    for reg in ("far_only", "near_axis"):
        m_reg = (reg_cat == reg) & (s_cat >= s_med)
        if not np.any(m_reg):
            m_reg = reg_cat == reg
        st_d = _bin_stats(e_cat["dipole"][m_reg], v_cat["dipole"][m_reg])
        st_off = _bin_stats(e_cat["ml_offline"][m_reg], v_cat["ml_offline"][m_reg])
        st_on = _bin_stats(e_cat["ml_online"][m_reg], v_cat["ml_online"][m_reg])
        reg_confs = [d["conf"] for d in enc_diags if d["regime"] == reg]
        do_no_harm[reg] = {
            "dipole": st_d,
            "ml_offline": st_off,
            "ml_online": st_on,
            "ratio_offline_vs_dip": st_off["rms_mm"] / max(st_d["rms_mm"], EPS),
            "ratio_online_vs_dip": st_on["rms_mm"] / max(st_d["rms_mm"], EPS),
            "mean_conf": float(np.mean(reg_confs)) if reg_confs else 0.0,
        }

    return {
        "by_bin": by_bin,
        "near_1p05_3p0": near_105_30,
        "do_no_harm": do_no_harm,
        "encoder_by_regime": _aggregate_encoder_by_regime(enc_diags),
        "worst_online_2_3_top5": worst_list[:5],
    }


def _profile_causal_step(
    model: Any,
    test_records: list[TrajectoryRecord],
    *,
    n_quad: int,
) -> dict[str, float]:
    """Профилирование одного каузального шага CalibratorState.update + correct (мс/кадр)."""
    rec = next((r for r in test_records if r.regime == "rich" and r.r_true.shape[0] >= 40), test_records[0])
    t_len = rec.r_true.shape[0]

    # Warmup
    st_w = CalibratorState(model, rec.b0_true, init_window=16)
    c_w = st_w.update(rec.a_true[0], rec.b_true[0])
    _ = correct(rec.a_true[0], rec.b_true[0], c_w, rec.b0_true, n_quad=n_quad)

    state = CalibratorState(model, rec.b0_true, init_window=16)
    t_upd = 0.0
    t_cor = 0.0
    prev_p = None
    for t in range(t_len):
        t0 = time.perf_counter()
        cal_t = state.update(rec.a_true[t], rec.b_true[t])
        t1 = time.perf_counter()
        sol_t = correct(rec.a_true[t], rec.b_true[t], cal_t, rec.b0_true, r_init=prev_p, n_quad=n_quad)
        t2 = time.perf_counter()
        t_upd += t1 - t0
        t_cor += t2 - t1
        if bool(sol_t.valid):
            prev_p = sol_t.position

    upd_ms = t_upd / t_len * 1e3
    cor_ms = t_cor / t_len * 1e3
    tot_ms = upd_ms + cor_ms
    return {
        "n_frames_profiled": int(t_len),
        "update_ms_per_frame": float(upd_ms),
        "correct_ms_per_frame": float(cor_ms),
        "total_ms_per_frame": float(tot_ms),
        "throughput_hz": float(1000.0 / max(tot_ms, 1e-9)),
    }


def _test_pipeline_scale_covariance(
    model: Any,
    test_records: list[TrajectoryRecord],
    *,
    n_quad: int,
) -> dict[str, Any]:
    rich_recs = [r for r in test_records if r.regime == "rich"][:4] or test_records[:4]
    max_diff = 0.0
    per_lam: dict[str, float] = {}
    for lam in (0.1, 10.0):
        lam_max = 0.0
        for rec in rich_recs:
            a0, b0_vec = rec.a_true, rec.b_true
            b0 = rec.b0_true
            dip0 = solve_position(a0, b0_vec, b0, quadrant_policy="relaxed")
            cal0 = calibrate(model, a0, b0_vec, b0, init_window=16)
            sol0 = correct(a0, b0_vec, cal0, b0, max_iter=10, n_quad=n_quad)

            b0_s = (lam**3) * b0
            a_s, b_s = crossed_solenoids_ab(
                lam * rec.r_true, b0_s, lam * rec.radius, lam * rec.length, n_quad=n_quad
            )
            dip_s = solve_position(a_s, b_s, b0_s, quadrant_policy="relaxed")
            cal_s = calibrate(model, a_s, b_s, b0_s, init_window=16)
            sol_s = correct(a_s, b_s, cal_s, b0_s, max_iter=10, n_quad=n_quad)

            ok = dip0.valid & dip_s.valid & sol0.valid & sol_s.valid
            if np.any(ok):
                u0 = (sol0.position[ok] - dip0.points[ok]) / np.linalg.norm(dip0.points[ok], axis=-1, keepdims=True)
                us = (sol_s.position[ok] - dip_s.points[ok]) / np.linalg.norm(dip_s.points[ok], axis=-1, keepdims=True)
                d = float(np.max(np.abs(us - u0)))
                lam_max = max(lam_max, d)
                max_diff = max(max_diff, d)
        per_lam[str(lam)] = lam_max
    return {
        "max_u_corr_diff": max_diff,
        "per_lam": per_lam,
        "passed": bool(max_diff < 1e-5),
    }


def _test_b0_robustness(
    model: Any,
    test_records: list[TrajectoryRecord],
    *,
    n_quad: int,
) -> dict[str, Any]:
    rich_recs = [r for r in test_records if r.regime == "rich"][:6] or test_records[:6]
    ratios: list[float] = []
    for eps in (-0.01, 0.01):
        theo = abs((1.0 + eps) ** (1.0 / 3.0) - 1.0)
        for rec in rich_recs:
            b0_true = rec.b0_true
            b0_pert = b0_true * (1.0 + eps)
            cal_t = calibrate(model, rec.a_true, rec.b_true, b0_true, init_window=16)
            sol_t = correct(rec.a_true, rec.b_true, cal_t, b0_true, n_quad=n_quad)
            cal_p = calibrate(model, rec.a_true, rec.b_true, b0_pert, init_window=16)
            sol_p = correct(rec.a_true, rec.b_true, cal_p, b0_pert, n_quad=n_quad)
            ok = sol_t.valid & sol_p.valid
            if np.any(ok):
                rel_shift = np.linalg.norm(sol_p.position[ok] - sol_t.position[ok], axis=-1) / np.maximum(
                    np.linalg.norm(sol_t.position[ok], axis=-1), EPS
                )
                ratios.append(float(np.mean(rel_shift) / theo))
    max_ratio = float(max(ratios)) if ratios else float("nan")
    mean_ratio = float(np.mean(ratios)) if ratios else float("nan")
    return {
        "mean_ratio_to_theoretical": mean_ratio,
        "max_ratio_to_theoretical": max_ratio,
        "passed": bool(np.isfinite(max_ratio) and max_ratio <= 1.05),
    }


def run_eval_phase1(
    cache_dir: Path,
    models_dir: Path,
    *,
    seed: int = 20260401,
    n_quad: int = 16,
    n_workers: int = 0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache = TrajectoryCache.load(cache_dir)
    workers = available_cpu_count() if n_workers == 0 else max(1, int(n_workers))

    splits_out: dict[str, Any] = {}
    all_criteria: dict[str, bool] = {}
    training_times: dict[str, float] = {}
    profiling: dict[str, float] | None = None

    for sm in ("by_beacon", "by_geometry_extrap"):
        ckpt_path = models_dir / f"calibrator_{sm}.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Не найден чекпоинт {ckpt_path}. Сначала запустите scripts/train_calibrator.py"
            )
        model, ckpt_meta = load_calibrator_checkpoint(ckpt_path, device="cpu")
        training_times[sm] = float(ckpt_meta.get("elapsed_seconds", float("nan")))

        splits = split_beacons(cache.beacons, sm, seed=seed)  # type: ignore[arg-type]
        val_records = cache.subset(splits["val"])
        test_records = cache.subset(splits["test"])

        if profiling is None:
            profiling = _profile_causal_step(model, test_records, n_quad=n_quad)

        print(f"\n=== Сплит {sm}: val={len(val_records)} траект., test={len(test_records)} траект. ===", flush=True)
        rng_val = np.random.default_rng(seed + 303)
        val_ekf_items = []
        for rec in val_records:
            a_m, b_m, b0_u, _ = augment_trajectory(
                rec.a_true, rec.b_true, rec.b0_true, rng_val, NoiseAugmentConfig.eval_noisy_1nT()
            )
            dip = solve_position(a_m, b_m, b0_u, quadrant_policy="relaxed")
            dip_ok = dip.valid & np.all(np.isfinite(dip.points), axis=-1) & np.all(dip.points >= -1e-9, axis=-1)
            val_ekf_items.append((dip.points, dip_ok, rec.r_true))
        ekf_cfg = tune_cv_ekf_on_val(val_ekf_items)
        print(f"  [EKF tuned on val] q_accel={ekf_cfg.q_accel:.1e}, r_meas={ekf_cfg.r_meas:.1e}", flush=True)

        res_clean = _evaluate_split_noise_mode(
            ckpt_path, model, test_records, ekf_cfg, NoiseAugmentConfig.eval_noiseless(),
            seed=seed + 11, n_quad=n_quad, n_workers=workers, label=f"{sm} | sigma=0",
        )
        res_noisy = _evaluate_split_noise_mode(
            ckpt_path, model, test_records, ekf_cfg, NoiseAugmentConfig.eval_noisy_1nT(),
            seed=seed + 22, n_quad=n_quad, n_workers=workers, label=f"{sm} | sigma=1nT",
        )
        cov_test = _test_pipeline_scale_covariance(model, test_records, n_quad=n_quad)
        b0_test = _test_b0_robustness(model, test_records, n_quad=n_quad)

        c1_gain_off = res_clean["near_1p05_3p0"]["dipole"]["rms_mm"] / max(
            res_clean["near_1p05_3p0"]["ml_offline"]["rms_mm"], EPS
        )
        c1_gain_on = res_clean["near_1p05_3p0"]["dipole"]["rms_mm"] / max(
            res_clean["near_1p05_3p0"]["ml_online"]["rms_mm"], EPS
        )
        c1_far_ratio = res_clean["by_bin"]["[5.0, 15.0]"]["ml_offline"]["rms_mm"] / max(
            res_clean["by_bin"]["[5.0, 15.0]"]["dipole"]["rms_mm"], EPS
        )
        crit1 = bool(
            c1_gain_off >= 3.0
            and res_clean["near_1p05_3p0"]["ml_offline"]["valid_rate"] >= 0.98
            and c1_far_ratio <= 1.05
        )

        n_near_ml = res_noisy["near_1p05_3p0"]["ml_offline"]["rms_mm"]
        n_near_dip = res_noisy["near_1p05_3p0"]["dipole"]["rms_mm"]
        n_near_ekf = res_noisy["near_1p05_3p0"]["ekf"]["rms_mm"]
        n_mid_ml = res_noisy["by_bin"]["[3.0, 5.0)"]["ml_offline"]["rms_mm"]
        n_mid_dip = res_noisy["by_bin"]["[3.0, 5.0)"]["dipole"]["rms_mm"]
        n_mid_ekf = res_noisy["by_bin"]["[3.0, 5.0)"]["ekf"]["rms_mm"]
        n_far_ratio = res_noisy["by_bin"]["[5.0, 15.0]"]["ml_offline"]["rms_mm"] / max(
            res_noisy["by_bin"]["[5.0, 15.0]"]["dipole"]["rms_mm"], EPS
        )
        crit2 = bool(
            n_near_ml < n_near_dip
            and n_near_ml < n_near_ekf
            and n_mid_ml < n_mid_dip
            and n_mid_ml < n_mid_ekf
            and n_far_ratio <= 1.05
        )

        dnh_far = res_clean["do_no_harm"]["far_only"]["ratio_offline_vs_dip"]
        dnh_axis = res_clean["do_no_harm"]["near_axis"]["ratio_offline_vs_dip"]
        crit3 = bool(dnh_far <= 1.02 and dnh_axis <= 1.02)

        crit4 = bool(cov_test["passed"])
        crit5 = bool(b0_test["passed"])

        split_passed = crit1 and crit2 and crit3 and crit4 and crit5
        all_criteria[sm] = split_passed

        splits_out[sm] = {
            "n_test_beacons": len(splits["test"]),
            "n_test_trajectories": len(test_records),
            "train_elapsed_seconds": training_times[sm],
            "ekf_config": {"q_accel": ekf_cfg.q_accel, "r_meas": ekf_cfg.r_meas},
            "noiseless": res_clean,
            "noisy_1nT": res_noisy,
            "scale_covariance": cov_test,
            "b0_robustness": b0_test,
            "acceptance": {
                "passed_all": split_passed,
                "c1_noiseless_near_gain_offline": float(c1_gain_off),
                "c1_noiseless_near_gain_online": float(c1_gain_on),
                "c1_noiseless_far_ratio": float(c1_far_ratio),
                "c1_valid_rate_offline": float(res_clean["near_1p05_3p0"]["ml_offline"]["valid_rate"]),
                "c1_valid_rate_online": float(res_clean["near_1p05_3p0"]["ml_online"]["valid_rate"]),
                "c1_passed": crit1,
                "c2_noisy_far_ratio": float(n_far_ratio),
                "c2_passed": crit2,
                "c3_far_only_ratio": float(dnh_far),
                "c3_near_axis_ratio": float(dnh_axis),
                "c3_passed": crit3,
                "c4_scale_cov_passed": crit4,
                "c5_b0_robust_passed": crit5,
            },
        }

    total_train_s = float(sum(v for v in training_times.values() if np.isfinite(v)))
    return {
        "meta": {
            "seed": seed,
            "n_quad": n_quad,
            "workers_used": workers,
            "elapsed_seconds": float(time.perf_counter() - t0),
            "total_train_seconds": total_train_s,
            "train_seconds_by_split": training_times,
            "overall_decision": "PASS" if all(all_criteria.values()) else "FAIL",
        },
        "profiling_causal_step": profiling or {},
        "splits": splits_out,
    }


def render_markdown_report(data: dict[str, Any]) -> str:
    lines: list[str] = []
    m = data["meta"]
    prof = data["profiling_causal_step"]
    lines.append("# Отчёт Фазы 1 — Приёмка калибратора CrossedSolenoids (Вариант B, 2P)")
    lines.append("")
    lines.append(
        f"- **Итоговый вердикт приёмки Фазы 1:** **{m['overall_decision']}** | "
        f"**Seed:** `{m['seed']}` | **Workers:** `{m['workers_used']}` | "
        f"**n_quad:** `{m['n_quad']}` | **Время оценки:** `{m['elapsed_seconds']:.1f} с`"
    )
    lines.append(
        f"- **Общее время обучения (оба сплита):** `{m['total_train_seconds']:.1f} с` "
        + "(" + ", ".join(f"`{k}`: `{v:.1f} с`" for k, v in m["train_seconds_by_split"].items()) + ")"
    )
    if prof:
        lines.append(
            f"- **Профилирование каузального шага (`CalibratorState.update + correct`, {prof['n_frames_profiled']} кадров):** "
            f"`update = {prof['update_ms_per_frame']:.3f} мс`, `correct = {prof['correct_ms_per_frame']:.3f} мс`, "
            f"**итого `{prof['total_ms_per_frame']:.3f} мс/кадр` ({prof['throughput_hz']:.1f} Гц)**"
        )
    lines.append("")

    for sm, sp in data["splits"].items():
        acc = sp["acceptance"]
        lines.append(f"## Сплит `{sm}` (маяков test: {sp['n_test_beacons']}, траекторий: {sp['n_test_trajectories']})")
        lines.append("")
        lines.append("| Критерий приёмки | Результат | Статус |")
        lines.append("|---|---|---|")
        lines.append(
            f"| 1. Бесшумный `[1.05, 3.0)` выигрыш off/on, valid off/on, `[5,15]` ratio | "
            f"`{acc['c1_noiseless_near_gain_offline']:.2f}x` / `{acc['c1_noiseless_near_gain_online']:.2f}x`, "
            f"valid `{acc['c1_valid_rate_offline']*100:.2f}%`/`{acc['c1_valid_rate_online']*100:.2f}%`, "
            f"far `{acc['c1_noiseless_far_ratio']:.3f}` | **{'PASS' if acc['c1_passed'] else 'FAIL'}** |"
        )
        lines.append(
            f"| 2. Шум `1 нТл`: превосходство над Dipole и EKF в `[1.05,3)` и `[3,5)`, far ratio | "
            f"far `{acc['c2_noisy_far_ratio']:.3f}` | **{'PASS' if acc['c2_passed'] else 'FAIL'}** |"
        )
        lines.append(
            f"| 3. «Не вреди» (`far_only` / `near_axis` <= 1.02) | "
            f"`{acc['c3_far_only_ratio']:.4f}` / `{acc['c3_near_axis_ratio']:.4f}` | **{'PASS' if acc['c3_passed'] else 'FAIL'}** |"
        )
        lines.append(
            f"| 4. Масштабная ковариантность (`lam in {{0.1, 10}}`, `< 1e-5`) | "
            f"`max diff = {sp['scale_covariance']['max_u_corr_diff']:.2e}` | **{'PASS' if acc['c4_scale_cov_passed'] else 'FAIL'}** |"
        )
        lines.append(
            f"| 5. Робастность к `B0 ±1%` (`ratio <= 1.05`) | "
            f"`max ratio = {sp['b0_robustness']['max_ratio_to_theoretical']:.4f}` | **{'PASS' if acc['c5_b0_robust_passed'] else 'FAIL'}** |"
        )
        lines.append("")

        for mode_label, mode_key in (("Бесшумный режим (`sigma = 0`)", "noiseless"), ("Шумный режим (`sigma = 1 нТл`)", "noisy_1nT")):
            lines.append(f"### {mode_label} — RMS / p95 (мм) и `valid_rate` по бинам `rho`")
            lines.append("")
            lines.append("| Бин `rho` | Dipole RMS/p95 (val%) | Causal EKF RMS/p95 (val%) | ML Offline RMS/p95 (val%) | ML Online RMS/p95 (val%) | Oracle LM RMS/p95 (val%) |")
            lines.append("|---|---|---|---|---|---|")
            bb = sp[mode_key]["by_bin"]
            for lbl in RHO_BIN_LABELS:
                cells = [
                    f"{bb[lbl][k]['rms_mm']:.2f}/{bb[lbl][k]['p95_mm']:.2f} ({bb[lbl][k]['valid_rate']*100:.1f}%)"
                    for k in ("dipole", "ekf", "ml_offline", "ml_online", "oracle_lm")
                ]
                lines.append(f"| `{lbl}` | " + " | ".join(cells) + " |")
            n_agg = sp[mode_key]["near_1p05_3p0"]
            cells_n = [
                f"{n_agg[k]['rms_mm']:.2f}/{n_agg[k]['p95_mm']:.2f} ({n_agg[k]['valid_rate']*100:.1f}%)"
                for k in ("dipole", "ekf", "ml_offline", "ml_online", "oracle_lm")
            ]
            lines.append("| **`[1.05, 3.0)`** | " + " | ".join(cells_n) + " |")
            lines.append("")

        # Разбивка точности энкодера и калибровки неопределённости по 5 режимам (sigma=0 и sigma=1 nT)
        for mode_label, mode_key in (("Точность энкодера и калибровка неопределённости (`sigma = 0`)", "noiseless"), ("Точность энкодера и калибровка неопределённости (`sigma = 1 нТл`)", "noisy_1nT")):
            lines.append(f"### {mode_label} — по 5 режимам траекторий")
            lines.append("")
            lines.append("| Режим (N) | RMSE p1 (raw/eff) | RMSE dp2 (raw/eff) | Med err R / L | mean std p1 / dp2 | 2σ cov p1 / dp2 | gate g_p1 / g_dp2 / conf |")
            lines.append("|---|---|---|---|---|---|---|")
            ebr = sp[mode_key]["encoder_by_regime"]
            for reg in TRAJECTORY_REGIMES:
                if reg not in ebr:
                    continue
                r = ebr[reg]
                lines.append(
                    f"| `{reg}` ({r['n_trajs']}) | {r['rmse_p1_raw']:.3f} / {r['rmse_p1_eff']:.3f} | "
                    f"{r['rmse_dp2_raw']:.3f} / {r['rmse_dp2_eff']:.3f} | "
                    f"{r['med_rel_err_R']*100:.1f}% / {r['med_rel_err_L']*100:.1f}% | "
                    f"{r['mean_std_p1']:.3f} / {r['mean_std_dp2']:.3f} | "
                    f"{r['cov_2sigma_p1']*100:.1f}% / {r['cov_2sigma_dp2']*100:.1f}% | "
                    f"{r['mean_gate_p1']:.2f} / {r['mean_gate_dp2']:.2f} / {r['mean_conf']:.2f} |"
                )
            lines.append("")

        # Диагностика худших кадров ML Online в [2.0, 3.0) (sigma=0)
        w23 = sp["noiseless"]["worst_online_2_3_top5"]
        if w23:
            lines.append("### Диагностика топ-5 худших кадров `ML Online` в `[2.0, 3.0)` (`sigma = 0`)")
            lines.append("")
            lines.append("| beacon / aspect | режим | кадр `t/T` | `rho` | err Online / Offline / Dip (мм) | `conf_t` | `R_hat/R` / `L_hat/L` |")
            lines.append("|---|---|---|---|---|---|---|")
            for w in w23:
                lines.append(
                    f"| b{w['beacon_id']} (`{w['aspect']:.2f}`) | `{w['regime']}` | `{w['t']}/{w['T']}` | `{w['rho']:.2f}` | "
                    f"**{w['err_online_mm']:.1f}** / {w['err_offline_mm']:.1f} / {w['err_dip_mm']:.1f} | "
                    f"`{w['conf_t']:.2f}` | `{w['R_ratio']:.2f}` / `{w['L_ratio']:.2f}` |"
                )
            lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "cache")
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "models")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "phase1")
    parser.add_argument("--n-quad", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0, help="0 = все доступные CPU, 1 = последовательно")
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch не установлен. Установите CPU-версию (`uv pip install torch` или `uv sync --extra ml`) и повторите запуск."
        ) from exc

    result = run_eval_phase1(
        args.cache_dir, args.models_dir, seed=args.seed, n_quad=args.n_quad, n_workers=args.workers
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "phase1_report.json"
    md_path = args.out_dir / "phase1_report.md"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(result)
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"\nSaved JSON: {json_path.resolve()}")
    print(f"Saved Markdown: {md_path.resolve()}")


if __name__ == "__main__":
    main()
