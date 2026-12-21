#!/usr/bin/env python3
"""Gate 0.5 — Валидация параметрического декартова LM-декодера для CrossedSolenoids (Вариант B).

Автономный воспроизводимый скрипт (seed=20260401, 16 маяков Sobol из source_factory.py):
1. Оракульная точность и valid_rate (sigma = 0) по бинам rho:
   [1.05, 1.5), [1.5, 2.0), [2.0, 3.0), [3.0, 5.0), [5.0, 15.0],
   включая восстановление точек, где solve_position вернул valid=False.
2. Чувствительность к ошибке калибровки параметров (R, L): ±5%, ±10%, ±20%,
   а также точный октуполь p1 при delta_p2 = 0.
3. Стресс-тест на шум (sigma = 1 нТл) с предохранителем res_final < res_dipole
   и тест на асимметрию вложенных катушек (R_y = 0.85*R_x, L_y = 1.10*L_x): 2P vs 4P.
4. Бенчмарк производительности (1 кадр онлайн, батч 1000 кадров, сравнение с Derby–Olbert cel).
5. Формальная оценка Go / No-Go к Фазе 1.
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

from mag_nav.ml.geometry import bounding_radius
from mag_nav.ml.source_factory import make_source, sobol_beacon_params
from mag_nav.navigation.parametric_decoder import (
    canonical_to_rl,
    crossed_solenoids_ab,
    rl_to_canonical,
    solve_position_parametric,
)
from mag_nav.navigation.position import solve_position
from mag_nav.source.solenoid import CrossedSolenoids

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


def sample_first_octant_shell(
    n: int,
    r_min: float,
    r_max: float,
    *,
    rng: np.random.Generator,
    min_dir_cos: float = 0.08,
) -> NDArray[np.float64]:
    """Равномерное по log(r) и по телесному углу сэмплирование в 1-м октанте."""
    out = np.empty((n, 3), dtype=np.float64)
    filled = 0
    while filled < n:
        batch = max((n - filled) * 2, 64)
        u = np.abs(rng.standard_normal((batch, 3)))
        u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), EPS)
        ok = np.all(u >= min_dir_cos, axis=-1)
        u = u[ok]
        take = min(len(u), n - filled)
        if take > 0:
            r = np.exp(rng.uniform(np.log(r_min), np.log(r_max), size=take))
            out[filled : filled + take] = r[:, None] * u[:take]
            filled += take
    return out


def error_stats(err: NDArray[np.float64], valid: NDArray[np.bool_]) -> dict[str, float]:
    v = np.asarray(valid, dtype=bool)
    e = np.asarray(err, dtype=np.float64)
    mask = v & np.isfinite(e)
    e_ok = e[mask]
    if e_ok.size == 0:
        raise ValueError("Нет конечных валидных точек для расчёта метрик")
    return {
        "n_total": int(e.size),
        "n_valid": int(e_ok.size),
        "valid_rate": float(e_ok.size / e.size),
        "rms_mm": float(np.sqrt(np.mean(e_ok**2)) * 1e3),
        "p90_mm": float(np.percentile(e_ok, 90) * 1e3),
        "p95_mm": float(np.percentile(e_ok, 95) * 1e3),
        "max_mm": float(np.max(e_ok) * 1e3),
    }


def _bulirsch_cel(kc: NDArray[np.float64], p: NDArray[np.float64], c: float, s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Векторизованный обобщённый эллиптический интеграл Булирша cel(kc, p, c, s)."""
    kc, p, s = np.broadcast_arrays(np.abs(kc), p, s)
    kc = np.maximum(kc, 1e-15).copy()
    pp = np.sqrt(np.maximum(p, 1e-30))
    ss = s / pp
    cc = np.full_like(kc, float(c))
    e = kc.copy()
    m = np.ones_like(kc)
    for _ in range(12):
        f = cc
        cc = cc + ss / pp
        g = e / pp
        ss = 2.0 * (ss + f * g)
        pp = g + pp
        g = m
        m = kc + m
        if np.all(np.abs(g - kc) <= 1e-14 * g):
            break
        kc = 2.0 * np.sqrt(e)
        e = kc * m
    return (0.5 * np.pi) * (cc * m + ss) / (m * (m + pp))


def _derby_olbert_single(
    points: NDArray[np.float64], b0: float, radius: float, length: float, axis: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Замкнутая формула Derby–Olbert (2010) через Bulirsch cel для бенчмарка."""
    e = axis.reshape(3)
    z = np.sum(points * e, axis=-1)
    r_perp = points - z[..., None] * e
    rho = np.linalg.norm(r_perp, axis=-1)
    half_l = 0.5 * length
    zp, zm = z + half_l, z - half_l
    rp, rm = rho + radius, radius - rho
    ap_sq, am_sq = zp * zp + rp * rp, zm * zm + rp * rp
    ap, am = 1.0 / np.sqrt(ap_sq), 1.0 / np.sqrt(am_sq)
    bp, bm = zp * ap, zm * am
    gamma = rm / rp
    gamma_safe = np.where(np.abs(gamma) < 1e-12, 1e-12, gamma)
    kp = np.sqrt(np.maximum(zp * zp + rm * rm, 1e-300) / ap_sq)
    km = np.sqrt(np.maximum(zm * zm + rm * rm, 1e-300) / am_sq)
    # B0 = mu0 * N * I * R^2 / 4 => mu0 * n * I / pi = 4 * B0 / (pi * R^2 * L)
    # Derby-Olbert (2010) eqs. (1)-(2): B_rho = (mu0*n*I*R / pi) * [ap*cel(kp,1,1,-1) - am*cel(km,1,1,-1)]
    # с фактором 1/2 для тонкостенного соленоида: (2 * B0) / (pi * R * L)
    pref = 2.0 * b0 / (np.pi * radius * length)
    b_rho = pref * (
        ap * _bulirsch_cel(kp, np.ones_like(kp), 1.0, -np.ones_like(kp))
        - am * _bulirsch_cel(km, np.ones_like(km), 1.0, -np.ones_like(km))
    )
    b_z = (pref * radius / rp) * (
        bp * _bulirsch_cel(kp, gamma_safe * gamma_safe, 1.0, gamma_safe)
        - bm * _bulirsch_cel(km, gamma_safe * gamma_safe, 1.0, gamma_safe)
    )
    rho_hat = np.divide(r_perp, rho[..., None], out=np.zeros_like(r_perp), where=(rho[..., None] > 0.0))
    return b_z[..., None] * e + b_rho[..., None] * rho_hat


def run_gate05(
    *,
    seed: int = 20260401,
    n_beacons: int = 16,
    n_points_per_bin: int = 60,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)

    sobol = sobol_beacon_params(n_beacons, seed)
    beacons: list[CrossedSolenoids] = []
    for b_idx in range(n_beacons):
        sol_raw = make_source(b_idx, seed, sobol_row=sobol[b_idx])
        assert isinstance(sol_raw, CrossedSolenoids)
        beacons.append(
            CrossedSolenoids(
                origin=sol_raw.origin,
                n_turns=sol_raw.n_turns,
                current=sol_raw.current,
                radius=sol_raw.radius,
                length=sol_raw.length,
                n_quad=48,
                quadrant_policy="off",
            )
        )

    # Хранилища для 1) оракула, 2) чувствительности к ошибке параметров, 3) шума 1 нТл, 4) 2P vs 4P
    pert_keys = ("err_5pct", "err_10pct", "err_20pct", "exact_p1_dp2_0")

    dip_err_by_bin: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    dip_val_by_bin: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    lm_err_by_bin: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    lm_val_by_bin: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    lm_iters_by_bin: dict[str, list[NDArray[np.int32]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    lm_restart_by_bin: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    recovered_invalid_errs: list[NDArray[np.float64]] = []
    total_dip_invalid = 0
    total_lm_recovered_invalid = 0

    pert_err_by_bin: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        pk: {lbl: [] for lbl in RHO_BIN_LABELS} for pk in pert_keys
    }
    pert_val_by_bin: dict[str, dict[str, list[NDArray[np.bool_]]]] = {
        pk: {lbl: [] for lbl in RHO_BIN_LABELS} for pk in pert_keys
    }

    noise_dip_err: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    noise_dip_val: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    noise_lm_err: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    noise_lm_val: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    noise_lm_fb: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}

    asym_dip_err: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    asym_dip_val: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    asym_2p_err: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    asym_2p_val: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    asym_4p_err: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    asym_4p_val: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}

    sigma_nT = 1.0e-9  # 1 нТл

    for sol in beacons:
        s = bounding_radius(sol)
        b0 = sol.dipole_constant
        R, L = sol.radius, sol.length

        # Случайные знаки возмущений параметров для каждого маяка (имитация ошибки энкодера)
        s_r = float(rng.choice([-1.0, 1.0]))
        s_l = float(rng.choice([-1.0, 1.0]))
        pert_params: dict[str, tuple[float, float]] = {
            "err_5pct": (R * (1.0 + 0.05 * s_r), L * (1.0 + 0.05 * s_l)),
            "err_10pct": (R * (1.0 + 0.10 * s_r), L * (1.0 + 0.10 * s_l)),
            "err_20pct": (R * (1.0 + 0.20 * s_r), L * (1.0 + 0.20 * s_l)),
        }
        # Точный октуполь p1, но delta_p2 = 0
        p1_exact, _ = rl_to_canonical(R / s, L / s)
        rn_dp0, ln_dp0 = canonical_to_rl(p1_exact, 0.0)
        pert_params["exact_p1_dp2_0"] = (rn_dp0 * s, ln_dp0 * s)

        # Асимметричные вложенные катушки: R_y = 0.85 * R_x, L_y = 1.10 * L_x
        rx_a, lx_a = R, L
        ry_a, ly_a = 0.85 * R, 1.10 * L
        s_asym = max(float(np.hypot(0.5 * lx_a, rx_a)), float(np.hypot(0.5 * ly_a, ry_a)))
        r_2p_avg = 0.5 * (rx_a + ry_a)
        l_2p_avg = 0.5 * (lx_a + ly_a)

        for (rho_lo, rho_hi), lbl in zip(RHO_BINS, RHO_BIN_LABELS, strict=True):
            pts = sample_first_octant_shell(n_points_per_bin, rho_lo * s, rho_hi * s, rng=rng)
            a_ex, b_ex = crossed_solenoids_ab(pts, b0, R, L, n_quad=48)

            # 1) Чистый диполь и оракульный LM
            dip = solve_position(a_ex, b_ex, b0, quadrant_policy="relaxed")
            dip_ok = dip.valid & np.all(dip.points >= -1e-9, axis=-1)
            dip_e = np.where(dip_ok, np.linalg.norm(dip.points - pts, axis=-1), np.nan)
            dip_err_by_bin[lbl].append(dip_e)
            dip_val_by_bin[lbl].append(dip_ok)

            lm = solve_position_parametric(a_ex, b_ex, b0, R, L, max_iter=8, n_quad=48)
            lm_e = np.where(lm.valid, np.linalg.norm(lm.position - pts, axis=-1), np.nan)
            lm_err_by_bin[lbl].append(lm_e)
            lm_val_by_bin[lbl].append(lm.valid)
            lm_iters_by_bin[lbl].append(lm.n_iters)
            lm_restart_by_bin[lbl].append(lm.restarted)

            inv_mask = ~dip_ok
            n_inv = int(np.sum(inv_mask))
            total_dip_invalid += n_inv
            if n_inv > 0:
                rec_mask = inv_mask & lm.valid
                total_lm_recovered_invalid += int(np.sum(rec_mask))
                if np.any(rec_mask):
                    recovered_invalid_errs.append(lm_e[rec_mask])

            # 2) Чувствительность к ошибкам параметров
            for pk, (rh, lh) in pert_params.items():
                sol_p = solve_position_parametric(a_ex, b_ex, b0, rh, lh, max_iter=8, n_quad=48)
                pe = np.where(sol_p.valid, np.linalg.norm(sol_p.position - pts, axis=-1), np.nan)
                pert_err_by_bin[pk][lbl].append(pe)
                pert_val_by_bin[pk][lbl].append(sol_p.valid)

            # 3a) Шум sigma = 1 нТл
            a_noisy = a_ex + rng.normal(0.0, sigma_nT, size=a_ex.shape)
            b_noisy = b_ex + rng.normal(0.0, sigma_nT, size=b_ex.shape)
            dip_n = solve_position(a_noisy, b_noisy, b0, quadrant_policy="relaxed")
            dip_n_ok = dip_n.valid & np.all(dip_n.points >= -1e-9, axis=-1)
            dip_n_e = np.where(dip_n_ok, np.linalg.norm(dip_n.points - pts, axis=-1), np.nan)
            noise_dip_err[lbl].append(dip_n_e)
            noise_dip_val[lbl].append(dip_n_ok)

            lm_n = solve_position_parametric(
                a_noisy, b_noisy, b0, R, L, max_iter=8, n_quad=48, apply_safeguard=True
            )
            lm_n_e = np.where(lm_n.valid, np.linalg.norm(lm_n.position - pts, axis=-1), np.nan)
            noise_lm_err[lbl].append(lm_n_e)
            noise_lm_val[lbl].append(lm_n.valid)
            noise_lm_fb[lbl].append(lm_n.used_fallback)

            # 3b) Асимметричные вложенные катушки (2P vs 4P)
            pts_a = sample_first_octant_shell(
                max(n_points_per_bin // 2, 20), rho_lo * s_asym, rho_hi * s_asym, rng=rng
            )
            a_as, b_as = crossed_solenoids_ab(pts_a, b0, rx_a, lx_a, ry_a, ly_a, n_quad=48)
            dip_a = solve_position(a_as, b_as, b0, quadrant_policy="relaxed")
            dip_a_ok = dip_a.valid & np.all(dip_a.points >= -1e-9, axis=-1)
            asym_dip_err[lbl].append(
                np.where(dip_a_ok, np.linalg.norm(dip_a.points - pts_a, axis=-1), np.nan)
            )
            asym_dip_val[lbl].append(dip_a_ok)

            lm_2p = solve_position_parametric(a_as, b_as, b0, r_2p_avg, l_2p_avg, max_iter=8, n_quad=48)
            asym_2p_err[lbl].append(
                np.where(lm_2p.valid, np.linalg.norm(lm_2p.position - pts_a, axis=-1), np.nan)
            )
            asym_2p_val[lbl].append(lm_2p.valid)

            lm_4p = solve_position_parametric(
                a_as, b_as, b0, rx_a, lx_a, ry_a, ly_a, max_iter=8, n_quad=48
            )
            asym_4p_err[lbl].append(
                np.where(lm_4p.valid, np.linalg.norm(lm_4p.position - pts_a, axis=-1), np.nan)
            )
            asym_4p_val[lbl].append(lm_4p.valid)

    # Агрегация таблиц
    oracle_by_bin: dict[str, Any] = {}
    pert_by_bin: dict[str, Any] = {lbl: {} for lbl in RHO_BIN_LABELS}
    noise_by_bin: dict[str, Any] = {}
    asym_by_bin: dict[str, Any] = {}

    for lbl in RHO_BIN_LABELS:
        de = np.concatenate(dip_err_by_bin[lbl])
        dv = np.concatenate(dip_val_by_bin[lbl])
        le = np.concatenate(lm_err_by_bin[lbl])
        lv = np.concatenate(lm_val_by_bin[lbl])
        li = np.concatenate(lm_iters_by_bin[lbl])
        lr = np.concatenate(lm_restart_by_bin[lbl])

        d_st = error_stats(de, dv)
        l_st = error_stats(le, lv)
        l_st["gain_rms"] = d_st["rms_mm"] / max(l_st["rms_mm"], 1e-12)
        l_st["mean_iters"] = float(np.mean(li))
        l_st["restart_rate"] = float(np.mean(lr))
        oracle_by_bin[lbl] = {"dipole": d_st, "lm_oracle": l_st}

        for pk in pert_keys:
            pe = np.concatenate(pert_err_by_bin[pk][lbl])
            pv = np.concatenate(pert_val_by_bin[pk][lbl])
            p_st = error_stats(pe, pv)
            p_st["gain_rms"] = d_st["rms_mm"] / max(p_st["rms_mm"], 1e-12)
            pert_by_bin[lbl][pk] = p_st

        nde = np.concatenate(noise_dip_err[lbl])
        ndv = np.concatenate(noise_dip_val[lbl])
        nle = np.concatenate(noise_lm_err[lbl])
        nlv = np.concatenate(noise_lm_val[lbl])
        nlf = np.concatenate(noise_lm_fb[lbl])
        nd_st = error_stats(nde, ndv)
        nl_st = error_stats(nle, nlv)
        nl_st["gain_rms"] = nd_st["rms_mm"] / max(nl_st["rms_mm"], 1e-12)
        nl_st["fallback_rate"] = float(np.mean(nlf))
        noise_by_bin[lbl] = {"dipole": nd_st, "lm_safeguard": nl_st}

        ade = np.concatenate(asym_dip_err[lbl])
        adv = np.concatenate(asym_dip_val[lbl])
        a2e = np.concatenate(asym_2p_err[lbl])
        a2v = np.concatenate(asym_2p_val[lbl])
        a4e = np.concatenate(asym_4p_err[lbl])
        a4v = np.concatenate(asym_4p_val[lbl])
        ad_st = error_stats(ade, adv)
        a2_st = error_stats(a2e, a2v)
        a4_st = error_stats(a4e, a4v)
        a2_st["gain_rms"] = ad_st["rms_mm"] / max(a2_st["rms_mm"], 1e-12)
        a4_st["gain_rms"] = ad_st["rms_mm"] / max(a4_st["rms_mm"], 1e-12)
        asym_by_bin[lbl] = {"dipole": ad_st, "lm_2p": a2_st, "lm_4p": a4_st}

    # Сводка по восстановлению invalid точек solve_position
    rec_all = np.concatenate(recovered_invalid_errs) if recovered_invalid_errs else np.array([], dtype=np.float64)
    invalid_recovery = {
        "total_dip_invalid": total_dip_invalid,
        "lm_recovered_count": total_lm_recovered_invalid,
        "recovery_rate": float(total_lm_recovered_invalid / max(total_dip_invalid, 1)),
        "recovered_rms_mm": float(np.sqrt(np.mean(rec_all**2)) * 1e3) if rec_all.size else 0.0,
        "recovered_p95_mm": float(np.percentile(rec_all, 95) * 1e3) if rec_all.size else 0.0,
    }

    # 4) Бенчмарк производительности (1 кадр онлайн + батч 1000 кадров + оценка Derby-Olbert)
    bench_sol = beacons[0]
    s_b = bounding_radius(bench_sol)
    pts_1000 = sample_first_octant_shell(1000, 1.5 * s_b, 4.0 * s_b, rng=rng)
    a_1000, b_1000 = crossed_solenoids_ab(pts_1000, bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, n_quad=48)

    # Warmup
    _ = solve_position_parametric(a_1000[0], b_1000[0], bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, n_quad=48)

    t0 = time.perf_counter()
    for i in range(100):
        _ = solve_position_parametric(a_1000[i], b_1000[i], bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, n_quad=48)
    online_ms_48 = (time.perf_counter() - t0) / 100.0 * 1e3

    t0 = time.perf_counter()
    _ = solve_position_parametric(a_1000, b_1000, bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, n_quad=48)
    batch_1000_s_48 = time.perf_counter() - t0

    # Оценка n_quad=16 и Derby-Olbert cel на 6-точечном вызове якобиана
    t0 = time.perf_counter()
    for i in range(100):
        _ = solve_position_parametric(a_1000[i], b_1000[i], bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, n_quad=16)
    online_ms_16 = (time.perf_counter() - t0) / 100.0 * 1e3

    p6 = pts_1000[:6]
    t0 = time.perf_counter()
    for _ in range(300):
        crossed_solenoids_ab(p6, bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, n_quad=48)
    gl48_6pt_ms = (time.perf_counter() - t0) / 300.0 * 1e3

    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    t0 = time.perf_counter()
    for _ in range(300):
        _derby_olbert_single(p6, bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, ex)
        _derby_olbert_single(p6, bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, ey)
    do_6pt_ms = (time.perf_counter() - t0) / 300.0 * 1e3

    # Проверка точности Derby-Olbert против GL-48
    a_do = _derby_olbert_single(pts_1000[:50], bench_sol.dipole_constant, bench_sol.radius, bench_sol.length, ex)
    do_rel_err = float(
        np.max(np.linalg.norm(a_do - a_1000[:50], axis=-1) / np.linalg.norm(a_1000[:50], axis=-1))
    )

    benchmark = {
        "online_1frame_nquad48_ms": float(online_ms_48),
        "batch_1000_nquad48_s": float(batch_1000_s_48),
        "batch_1000_nquad48_ms_per_frame": float(batch_1000_s_48),
        "online_1frame_nquad16_ms": float(online_ms_16),
        "jacobian_6pt_gl48_ms": float(gl48_6pt_ms),
        "jacobian_6pt_derby_olbert_py_ms": float(do_6pt_ms),
        "derby_olbert_vs_gl48_max_rel_err": do_rel_err,
    }

    # 5) Проверка формальных критериев Go / No-Go
    bins_15_30 = ["[1.5, 2.0)", "[2.0, 3.0)"]
    dip_15_30 = np.concatenate([np.concatenate(dip_err_by_bin[b]) for b in bins_15_30])
    dip_v_15_30 = np.concatenate([np.concatenate(dip_val_by_bin[b]) for b in bins_15_30])
    lm_15_30 = np.concatenate([np.concatenate(lm_err_by_bin[b]) for b in bins_15_30])
    lm_v_15_30 = np.concatenate([np.concatenate(lm_val_by_bin[b]) for b in bins_15_30])
    p10_15_30 = np.concatenate([np.concatenate(pert_err_by_bin["err_10pct"][b]) for b in bins_15_30])
    p10_v_15_30 = np.concatenate([np.concatenate(pert_val_by_bin["err_10pct"][b]) for b in bins_15_30])

    rms_dip_15_30 = error_stats(dip_15_30, dip_v_15_30)["rms_mm"]
    st_lm_15_30 = error_stats(lm_15_30, lm_v_15_30)
    st_p10_15_30 = error_stats(p10_15_30, p10_v_15_30)

    gain_oracle_15_30 = rms_dip_15_30 / max(st_lm_15_30["rms_mm"], 1e-12)
    gain_oracle_105_15 = oracle_by_bin["[1.05, 1.5)"]["lm_oracle"]["gain_rms"]
    valid_oracle_105_15 = oracle_by_bin["[1.05, 1.5)"]["lm_oracle"]["valid_rate"]
    gain_p10_15_30 = rms_dip_15_30 / max(st_p10_15_30["rms_mm"], 1e-12)
    far_noise_ratio = (
        noise_by_bin["[5.0, 15.0]"]["lm_safeguard"]["rms_mm"]
        / max(noise_by_bin["[5.0, 15.0]"]["dipole"]["rms_mm"], 1e-12)
    )

    crit_oracle_15_30 = bool(
        gain_oracle_15_30 >= 10.0 and st_lm_15_30["rms_mm"] < 5.0 and st_lm_15_30["valid_rate"] >= 0.98
    )
    crit_oracle_105_15 = bool(gain_oracle_105_15 >= 5.0 and valid_oracle_105_15 >= 0.98)
    crit_pert_10pct = bool(gain_p10_15_30 >= 3.0)
    crit_noise_far = bool(far_noise_ratio <= 1.02)

    go_passed = crit_oracle_15_30 and crit_oracle_105_15 and crit_pert_10pct and crit_noise_far

    return {
        "meta": {
            "source_model": "CrossedSolenoids",
            "decoder": "locally_normalized_cartesian_LM",
            "seed": seed,
            "n_beacons": n_beacons,
            "n_points_per_bin_per_beacon": n_points_per_bin,
            "total_eval_points": n_beacons * n_points_per_bin * len(RHO_BINS),
            "elapsed_seconds": float(time.perf_counter() - t_start),
        },
        "oracle_by_bin": oracle_by_bin,
        "invalid_dipole_recovery": invalid_recovery,
        "param_sensitivity_by_bin": pert_by_bin,
        "noise_1nT_by_bin": noise_by_bin,
        "asymmetric_2p_vs_4p_by_bin": asym_by_bin,
        "benchmark": benchmark,
        "go_no_go": {
            "decision": "GO" if go_passed else "NO_GO",
            "criteria": {
                "oracle_1p5_3p0_gain_ge_10x_and_rms_lt_5mm": {
                    "passed": crit_oracle_15_30,
                    "gain_rms": float(gain_oracle_15_30),
                    "rms_mm": float(st_lm_15_30["rms_mm"]),
                    "valid_rate": float(st_lm_15_30["valid_rate"]),
                },
                "oracle_1p05_1p5_gain_ge_5x_and_valid_ge_0p98": {
                    "passed": crit_oracle_105_15,
                    "gain_rms": float(gain_oracle_105_15),
                    "rms_mm": float(oracle_by_bin["[1.05, 1.5)"]["lm_oracle"]["rms_mm"]),
                    "valid_rate": float(valid_oracle_105_15),
                },
                "pert_10pct_1p5_3p0_gain_ge_3x": {
                    "passed": crit_pert_10pct,
                    "gain_rms": float(gain_p10_15_30),
                    "rms_mm": float(st_p10_15_30["rms_mm"]),
                },
                "noise_1nT_5p0_15p0_ratio_le_1p02": {
                    "passed": crit_noise_far,
                    "rms_lm_over_rms_dip": float(far_noise_ratio),
                },
            },
        },
    }


def render_markdown_report(data: dict[str, Any]) -> str:
    lines: list[str] = []
    m = data["meta"]
    gng = data["go_no_go"]
    c = gng["criteria"]

    lines.append("# Отчёт Gate 0.5 — Параметрический декартов LM-декодер (`CrossedSolenoids`, Вариант B)")
    lines.append("")
    lines.append(
        f"- **Seed:** `{m['seed']}` | **Маяков (Sobol):** `{m['n_beacons']}` | "
        f"**Точек на бин/маяк:** `{m['n_points_per_bin_per_beacon']}` "
        f"(всего `{m['total_eval_points']}` точек) | **Время прогона:** `{m['elapsed_seconds']:.2f} с`"
    )
    lines.append(f"- **Формальное решение Go/No-Go к Фазе 1:** **{gng['decision']}**")
    lines.append("")

    # Сводка критериев Go/No-Go
    lines.append("## Сводка критериев Go / No-Go")
    lines.append("")
    lines.append("| Критерий | Фактическое значение | Порог | Статус |")
    lines.append("|---|---|---|---|")
    c1 = c["oracle_1p5_3p0_gain_ge_10x_and_rms_lt_5mm"]
    c2 = c["oracle_1p05_1p5_gain_ge_5x_and_valid_ge_0p98"]
    c3 = c["pert_10pct_1p5_3p0_gain_ge_3x"]
    c4 = c["noise_1nT_5p0_15p0_ratio_le_1p02"]
    lines.append(
        f"| Оракул `[1.5, 3.0)`: выигрыш / RMS / valid | `{c1['gain_rms']:.1f}x` / `{c1['rms_mm']:.4f} мм` / `{c1['valid_rate']*100:.2f}%` | `>=10x`, `<5 мм`, `>=98%` | {'PASS' if c1['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| Оракул `[1.05, 1.5)`: выигрыш / RMS / valid | `{c2['gain_rms']:.1f}x` / `{c2['rms_mm']:.4f} мм` / `{c2['valid_rate']*100:.2f}%` | `>=5x`, `>=98%` | {'PASS' if c2['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| Ошибка параметров `±10%` в `[1.5, 3.0)` | `{c3['gain_rms']:.2f}x` (`{c3['rms_mm']:.2f} мм`) | `>=3x` | {'PASS' if c3['passed'] else 'FAIL'} |"
    )
    lines.append(
        f"| Шум `1 нТл` в `[5.0, 15.0]`: `RMS_LM / RMS_dip` | `{c4['rms_lm_over_rms_dip']:.4f}` | `<= 1.02` | {'PASS' if c4['passed'] else 'FAIL'} |"
    )
    lines.append("")

    # 1. Оракульная точность
    lines.append("## 1. Оракульная точность и `valid_rate` (бесшумный режим, `sigma = 0`)")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS / p95 (мм) | Диполь valid | LM RMS / p90 / p95 / max (мм) | LM valid | Выигрыш RMS | Ср. итер. / рестарты |")
    lines.append("|---|---|---|---|---|---|---|")
    for lbl in RHO_BIN_LABELS:
        d = data["oracle_by_bin"][lbl]["dipole"]
        l = data["oracle_by_bin"][lbl]["lm_oracle"]
        lines.append(
            f"| `{lbl}` | {d['rms_mm']:.2f} / {d['p95_mm']:.2f} | {d['valid_rate']*100:.1f}% | "
            f"{l['rms_mm']:.4f} / {l['p90_mm']:.4f} / {l['p95_mm']:.4f} / {l['max_mm']:.3f} | "
            f"{l['valid_rate']*100:.2f}% | **{l['gain_rms']:.1f}x** | {l['mean_iters']:.2f} / {l['restart_rate']*100:.1f}% |"
        )
    lines.append("")
    rec = data["invalid_dipole_recovery"]
    lines.append(
        f"- **Восстановление невалидных точек `solve_position`:** из `{rec['total_dip_invalid']}` точек с `dip_valid=False` "
        f"LM-декодер восстановил `{rec['lm_recovered_count']}` (`{rec['recovery_rate']*100:.2f}%`) "
        f"с точностью RMS `{rec['recovered_rms_mm']:.4f} мм` (p95 `{rec['recovered_p95_mm']:.4f} мм`)."
    )
    lines.append("")

    # 2. Чувствительность к ошибке параметров
    lines.append("## 2. Чувствительность к ошибке калибровки параметров `(R, L)`")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS (мм) | `±5%` RMS (выигрыш) | `±10%` RMS (выигрыш) | `±20%` RMS (выигрыш) | Точный `p1`, `delta_p2=0` (выигрыш) |")
    lines.append("|---|---|---|---|---|---|")
    for lbl in RHO_BIN_LABELS:
        d_rms = data["oracle_by_bin"][lbl]["dipole"]["rms_mm"]
        pb = data["param_sensitivity_by_bin"][lbl]
        cells = [
            f"{pb[k]['rms_mm']:.2f} мм (**{pb[k]['gain_rms']:.2f}x**)"
            for k in ("err_5pct", "err_10pct", "err_20pct", "exact_p1_dp2_0")
        ]
        lines.append(f"| `{lbl}` | {d_rms:.2f} | " + " | ".join(cells) + " |")
    lines.append("")

    # 3. Шум 1 нТл и асимметрия 2P vs 4P
    lines.append("## 3. Стресс-тест на шум (`sigma = 1 нТл`) и предохранитель `res_final < res_dipole`")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS (мм) | LM + предохранитель RMS (мм) | Выигрыш RMS | Доля fallback |")
    lines.append("|---|---|---|---|---|")
    for lbl in RHO_BIN_LABELS:
        nd = data["noise_1nT_by_bin"][lbl]["dipole"]
        nl = data["noise_1nT_by_bin"][lbl]["lm_safeguard"]
        lines.append(
            f"| `{lbl}` | {nd['rms_mm']:.2f} | {nl['rms_mm']:.2f} | **{nl['gain_rms']:.2f}x** | {nl['fallback_rate']*100:.1f}% |"
        )
    lines.append("")

    lines.append("## 4. Асимметричные вложенные катушки (`R_y = 0.85·R_x`, `L_y = 1.10·L_x`): 2P vs 4P")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS (мм) | LM 2P (ср. R, L) RMS (выигрыш) | LM 4P (точные R_x,L_x,R_y,L_y) RMS (выигрыш) |")
    lines.append("|---|---|---|---|")
    for lbl in RHO_BIN_LABELS:
        ab = data["asymmetric_2p_vs_4p_by_bin"][lbl]
        lines.append(
            f"| `{lbl}` | {ab['dipole']['rms_mm']:.2f} | "
            f"{ab['lm_2p']['rms_mm']:.2f} мм (**{ab['lm_2p']['gain_rms']:.2f}x**) | "
            f"{ab['lm_4p']['rms_mm']:.4f} мм (**{ab['lm_4p']['gain_rms']:.1f}x**) |"
        )
    lines.append("")

    # 5. Бенчмарк производительности
    b = data["benchmark"]
    lines.append("## 5. Бенчмарк производительности")
    lines.append("")
    lines.append(f"- **1 кадр (онлайн, `n_quad=48`):** `{b['online_1frame_nquad48_ms']:.3f} мс/кадр`")
    lines.append(f"- **1 кадр (онлайн, `n_quad=16`):** `{b['online_1frame_nquad16_ms']:.3f} мс/кадр`")
    lines.append(
        f"- **Батч 1000 кадров (`n_quad=48`):** `{b['batch_1000_nquad48_s']:.2f} с` (`{b['batch_1000_nquad48_ms_per_frame']:.3f} мс/кадр`)"
    )
    lines.append(
        f"- **Оценка Derby–Olbert (`cel`) на 6-точечном вызове якобиана:** "
        f"GL-48 (`scipy.special` в C) = `{b['jacobian_6pt_gl48_ms']:.3f} мс`, "
        f"чистый Python Derby–Olbert `cel` = `{b['jacobian_6pt_derby_olbert_py_ms']:.3f} мс` "
        f"(отн. расхождение с GL-48: `{b['derby_olbert_vs_gl48_max_rel_err']:.2e}`). "
        f"В чистом Python/NumPy цикл `cel` медленнее C-векторизованного `ellipk/ellipe`; "
        f"главный резерв ускорения < 1 мс/кадр — Cython/Numba или компилируемый C-ядро для `cel`/LM."
    )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--n-beacons", type=int, default=16)
    parser.add_argument("--n-points-per-bin", type=int, default=60)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "gate05")
    args = parser.parse_args()

    result = run_gate05(
        seed=args.seed,
        n_beacons=args.n_beacons,
        n_points_per_bin=args.n_points_per_bin,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "gate05_report.json"
    md_path = args.out_dir / "gate05_report.md"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(result)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"\nSaved JSON: {json_path.resolve()}")
    print(f"Saved Markdown: {md_path.resolve()}")


if __name__ == "__main__":
    main()
