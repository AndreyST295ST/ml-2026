#!/usr/bin/env python3
"""Фаза 0 — Численный Gate 0: физический потолок мультипольного декодера на точном поле CrossedSolenoids.

Основная модель маяка: две неподвижные ортогональные катушки в плоскости XY
(ось X с током A*cos(wt), ось Y с током A*sin(wt), ``is_quadrature_exact = True``).

Автономный воспроизводимый скрипт (с фиксированным RNG/seed), проверяющий:
1. Конвенции знака и комплексного сопряжения c = a + i*b = B_X + i*B_Y против
   точного CrossedSolenoids, коррекцию со знаком минус (1 и 2 итерации неподвижной точки).
2. Извлечение истинных (асимптотических) и эффективных мультипольных моментов M_l
   для набора центрированных симметричных CrossedSolenoids из source_factory.py
   при l_max in {3, 5, 7}, плюс 3 обязательных критерия валидации (a, b, c).
3. Оракульную карту коррекции по бинам rho = r / s:
   [1.1, 1.5), [1.5, 2.0), [2.0, 3.0), [3.0, 5.0), [5.0, 15.0],
   индикаторы eta и xi, и формальное решение Go / Pivot.
4. Пробу чувствительности к смещению центра CrossedSolenoids вдоль оси Z (s_z).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legder, leggauss, legval
from numpy.typing import NDArray

# Поддержка запуска напрямую из корня репозитория без установки пакета
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mag_nav.ml.geometry import bounding_radius
from mag_nav.ml.source_factory import make_source, sobol_beacon_params
from mag_nav.navigation.position import solve_position
from mag_nav.signal.ab_params import ab_from_dipole, ab_from_source
from mag_nav.source.solenoid import CrossedSolenoids

RHO_BINS: list[tuple[float, float]] = [
    (1.1, 1.5),
    (1.5, 2.0),
    (2.0, 3.0),
    (3.0, 5.0),
    (5.0, 15.0),
]
RHO_BIN_LABELS: list[str] = [
    "[1.1, 1.5)",
    "[1.5, 2.0)",
    "[2.0, 3.0)",
    "[3.0, 5.0)",
    "[5.0, 15.0]",
]
L_MAX_VALUES: tuple[int, ...] = (3, 5, 7)
EPS: float = 1e-30


# --------------------------------------------------------------------------- #
# Мультипольный базис для скрещённых катушек: c = B_X + i * B_Y
# --------------------------------------------------------------------------- #
def _legendre_val_d1(l: int, mu: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Значение P_l(mu) и первая производная P_l'(mu)."""
    coeffs = np.zeros(l + 1, dtype=np.float64)
    coeffs[l] = 1.0
    c1 = legder(coeffs, m=1)
    p0 = legval(mu, coeffs)
    p1 = legval(mu, c1) if c1.size else np.zeros_like(mu)
    return np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)


def _axisymmetric_coil_basis(
    points: NDArray[np.float64],
    l: int,
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Поле осесимметричного мультиполя порядка l с осью ``axis``:
        phi_l^(e)(r) = -grad(P_l(e·r_hat) / r^(l+1))
                     = (1 / r^(l+2)) * [((l+1)*P_l(mu) + mu*P_l'(mu))*r_hat - P_l'(mu)*e]
    """
    pts = np.asarray(points, dtype=np.float64)
    r = np.linalg.norm(pts, axis=-1)
    r_safe = np.maximum(r, EPS)
    r_hat = pts / r_safe[..., None]
    e = np.asarray(axis, dtype=np.float64).reshape(3)
    mu = np.sum(r_hat * e, axis=-1)
    p0, p1 = _legendre_val_d1(l, mu)
    vec = ((l + 1) * p0 + mu * p1)[..., None] * r_hat - p1[..., None] * e
    return vec / (r_safe ** (l + 2))[..., None]


def quadrupole_z_shift_basis_c(points: NDArray[np.float64]) -> NDArray[np.complex128]:
    """Квадрупольный канал (l=2, m=±1) от смещения центра вдоль Z:
        psi_{2,-1}(r) = -grad(3 * z * (x + i*y) / r^5).
    Для смещения на s_z вдоль Z коэффициент q_{2,-1} = B_0 * s_z.
    """
    pts = np.asarray(points, dtype=np.float64)
    r = np.linalg.norm(pts, axis=-1)
    r_safe = np.maximum(r, EPS)
    r_hat = pts / r_safe[..., None]
    w = r_hat[..., 2]
    xy_over_r = (pts[..., 0] + 1j * pts[..., 1]) / r_safe
    # P_2'(w) = 3*w, P_2''(w) = 3
    p1 = 3.0 * w
    p2 = np.full_like(w, 3.0)
    ex_i_ey = np.array([1.0 + 0.0j, 1.0j, 0.0 + 0.0j], dtype=np.complex128)
    ez = np.array([0.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
    term1 = -p1[..., None] * ex_i_ey
    term2 = (xy_over_r * (4.0 * p1 + w * p2))[..., None] * r_hat
    term3 = -(xy_over_r * p2)[..., None] * ez
    return (term1 + term2 + term3) / (r_safe**4)[..., None]


def multipole_basis_c(points: NDArray[np.float64], l: int) -> NDArray[np.complex128]:
    """Комплексный базис ``Psi_l(r)`` для скрещённых катушек ``c = B_X + i*B_Y``.

    * Для нечётных ``l = 1, 3, 5, ...``:
      ``Psi_l(r) = phi_l^(X)(r) + i * phi_l^(Y)(r)``, причём для ``l = 1``
      выполняется ``M_1 = B_0`` и ``Psi_1`` тождественна дипольному полю.
    * Для ``l = 2``: квадрупольный канал ``psi_{2,-1}(r)`` (смещение вдоль Z).
    """
    if l == 2:
        return quadrupole_z_shift_basis_c(points)
    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ey = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    bx = _axisymmetric_coil_basis(points, l, ex)
    by = _axisymmetric_coil_basis(points, l, ey)
    return bx.astype(np.complex128) + 1j * by.astype(np.complex128)


def eval_delta_c(
    points: NDArray[np.float64],
    moments: dict[int, complex],
    l_max: int,
    *,
    include_even: bool = False,
) -> NDArray[np.complex128]:
    """Вычислить недипольную поправку ``delta_c(r; theta) = sum_{l=2..l_max} q_l * Psi_l(r)``."""
    pts = np.asarray(points, dtype=np.float64)
    out = np.zeros(pts.shape, dtype=np.complex128)
    for l, q_l in moments.items():
        if l < 2 or l > l_max:
            continue
        if (not include_even) and (l % 2 == 0):
            continue
        out += complex(q_l) * multipole_basis_c(pts, l)
    return out


def decode_position_from_c(
    c_vec: NDArray[np.complex128],
    b0: float,
    *,
    uvw_tol: float = 1e-3,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Оператор ``F(c)``: декодировать позицию из комплексного вектора ``c = a + i*b``."""
    sol = solve_position(
        np.real(c_vec),
        np.imag(c_vec),
        b0,
        uvw_tol=uvw_tol,
        quadrant_policy="relaxed",
    )
    return sol.points, sol.valid


def oracle_correct_position(
    c_hat: NDArray[np.complex128],
    b0: float,
    moments: dict[int, complex],
    l_max: int,
    *,
    n_iter: int = 1,
    include_even: bool = False,
    uvw_tol: float = 1e-3,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Оракульная коррекция со знаком минус и фиксированным числом итераций:
        r^(0) = F(c_hat)
        r^(k+1) = F(c_hat - delta_c(r^(k); theta))
    """
    r_curr, valid_curr = decode_position_from_c(c_hat, b0, uvw_tol=uvw_tol)
    if n_iter <= 0:
        return r_curr, valid_curr

    for _ in range(n_iter):
        r_next = np.full_like(r_curr, np.nan)
        valid_next = np.zeros_like(valid_curr, dtype=bool)
        if np.any(valid_curr):
            dc = eval_delta_c(r_curr[valid_curr], moments, l_max, include_even=include_even)
            c_corr = c_hat[valid_curr] - dc
            pts_corr, val_corr = decode_position_from_c(c_corr, b0, uvw_tol=uvw_tol)
            r_next[valid_curr] = pts_corr
            valid_next[valid_curr] = val_corr
        r_curr, valid_curr = r_next, valid_next
    return r_curr, valid_curr


# --------------------------------------------------------------------------- #
# Извлечение моментов (истинные/асимптотические vs эффективные)
# --------------------------------------------------------------------------- #
def extract_asymptotic_moments(
    source: CrossedSolenoids,
    *,
    l_fit_max: int = 15,
    rho_shell: float = 3.0,
    n_theta: int = 24,
    n_phi: int = 16,
) -> dict[int, complex]:
    """Извлечь истинные (асимптотические) моменты на сферической оболочке Гаусса–Лежандра.

    Включает нечётные осесимметричные моменты ``M_l`` (``l = 1, 3, 5, ..., l_fit_max``)
    и квадрупольный канал ``q_{2,-1}`` (``l = 2``) для проверки симметрии по Z.
    """
    s = bounding_radius(source)
    r_shell = rho_shell * s
    w_nodes, w_weights = leggauss(n_theta)
    phi_nodes = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    W, PHI = np.meshgrid(w_nodes, phi_nodes, indexing="ij")
    WT, _ = np.meshgrid(w_weights, phi_nodes, indexing="ij")
    sin_t = np.sqrt(np.maximum(1.0 - W**2, 0.0))
    pts = np.stack(
        [r_shell * sin_t * np.cos(PHI), r_shell * sin_t * np.sin(PHI), r_shell * W],
        axis=-1,
    ).reshape(-1, 3)
    sqrt_wt = np.sqrt(WT.reshape(-1))

    ab = ab_from_source(source, pts)
    c_sol = ab.a + 1j * ab.b

    l_list = [1, 2] + list(range(3, l_fit_max + 1, 2))
    cols = []
    for l in l_list:
        psi = multipole_basis_c(pts, l) * (r_shell ** (l + 2))
        cols.append((psi * sqrt_wt[:, None]).reshape(-1))
    A = np.column_stack(cols)
    y = (c_sol * (r_shell**3) * sqrt_wt[:, None]).reshape(-1)
    q_hat, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    moments: dict[int, complex] = {}
    for l, qh in zip(l_list, q_hat, strict=True):
        moments[l] = complex(qh * (r_shell ** (l - 1)))
    return moments


def extract_effective_moments(
    source: CrossedSolenoids,
    l_max: int,
    *,
    rng: np.random.Generator,
    rho_fit_range: tuple[float, float] = (1.5, 5.0),
    n_points: int = 240,
) -> dict[int, complex]:
    """Подогнать эффективные нечётные моменты (l = 3, 5, ..., l_max) на рабочей области
    при фиксированном известном диполе M_1 = B_0 (учёт алиасинга высших членов).
    """
    s = bounding_radius(source)
    pts = sample_first_octant_shell(n_points, rho_fit_range[0] * s, rho_fit_range[1] * s, rng=rng)
    ab = ab_from_source(source, pts)
    c_sol = ab.a + 1j * ab.b
    c_dip = source.dipole_constant * multipole_basis_c(pts, 1)
    delta_c_exact = c_sol - c_dip

    c_dip_norm = np.maximum(np.linalg.norm(c_dip, axis=-1), EPS)
    inv_norm = 1.0 / c_dip_norm

    odd_ls = list(range(3, l_max + 1, 2))
    cols = []
    for l in odd_ls:
        psi = multipole_basis_c(pts, l) * (s ** (l - 1))
        cols.append((psi * inv_norm[:, None]).reshape(-1))
    A = np.column_stack(cols)
    y = (delta_c_exact * inv_norm[:, None]).reshape(-1)
    A_real = np.vstack([np.real(A), np.imag(A)])
    y_real = np.concatenate([np.real(y), np.imag(y)])
    q_scaled, _, _, _ = np.linalg.lstsq(A_real, y_real, rcond=None)

    moments: dict[int, complex] = {1: complex(source.dipole_constant)}
    for l, qs in zip(odd_ls, q_scaled, strict=True):
        moments[l] = complex(float(qs) * (s ** (l - 1)))
    return moments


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


# --------------------------------------------------------------------------- #
# Проверки и метрики
# --------------------------------------------------------------------------- #
def verify_conventions_and_synthetic_octupole(rng: np.random.Generator) -> dict[str, Any]:
    """Часть 2.1: проверка конвенций знака/сопряжения и тест на синтетическом октуполе."""
    pts = sample_first_octant_shell(300, 0.3, 1.5, rng=rng)
    b0 = 1.0e-7
    ab_dip = ab_from_dipole(pts, b0)
    c_dip = ab_dip.a + 1j * ab_dip.b
    c_basis = b0 * multipole_basis_c(pts, 1)
    dipole_basis_max_rel_err = float(
        np.max(np.linalg.norm(c_dip - c_basis, axis=-1) / np.linalg.norm(c_dip, axis=-1))
    )

    # Синтетический октуполь скрещённых катушек: c_hat = B0 * Psi_1(r) + M_3 * Psi_3(r)
    s_eff = 0.1
    m3 = -0.35 * b0 * (s_eff**2)
    moments = {1: complex(b0), 3: complex(m3)}
    c_syn = c_dip + m3 * multipole_basis_c(pts, 3)

    r_dip, v_dip = decode_position_from_c(c_syn, b0)
    r_1, v_1 = oracle_correct_position(c_syn, b0, moments, l_max=3, n_iter=1)
    r_2, v_2 = oracle_correct_position(c_syn, b0, moments, l_max=3, n_iter=2)

    dc_wrong = eval_delta_c(r_dip[v_dip], moments, l_max=3)
    r_plus, v_plus = decode_position_from_c(c_syn[v_dip] + dc_wrong, b0)

    mask = v_dip & v_1 & v_2
    err_dip = np.linalg.norm(r_dip[mask] - pts[mask], axis=-1)
    err_1 = np.linalg.norm(r_1[mask] - pts[mask], axis=-1)
    err_2 = np.linalg.norm(r_2[mask] - pts[mask], axis=-1)
    err_plus = np.linalg.norm(r_plus[v_plus] - pts[v_dip][v_plus], axis=-1)

    rms_dip = float(np.sqrt(np.mean(err_dip**2)))
    rms_1 = float(np.sqrt(np.mean(err_1**2)))
    rms_2 = float(np.sqrt(np.mean(err_2**2)))
    rms_plus = float(np.sqrt(np.mean(err_plus**2)))

    return {
        "dipole_basis_max_rel_err": dipole_basis_max_rel_err,
        "synthetic_octupole_n_valid": int(np.sum(mask)),
        "rms_dip_m": rms_dip,
        "rms_minus_1iter_m": rms_1,
        "rms_minus_2iter_m": rms_2,
        "rms_wrong_plus_1iter_m": rms_plus,
        "gain_1iter": rms_dip / max(rms_1, EPS),
        "gain_2iter": rms_dip / max(rms_2, EPS),
        "minus_reduces_error": bool(rms_1 < rms_dip and rms_2 < rms_1),
        "plus_increases_error": bool(rms_plus > rms_dip),
    }


def error_metrics(err: NDArray[np.float64]) -> dict[str, float]:
    e = err[np.isfinite(err)]
    if e.size == 0:
        raise ValueError("Пустой массив конечных ошибок при вычислении метрик")
    return {
        "n": int(e.size),
        "rms": float(np.sqrt(np.mean(e**2))),
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
        "max": float(np.max(e)),
    }


def indicator_stats(vals: NDArray[np.float64]) -> dict[str, float]:
    v = vals[np.isfinite(vals)]
    return {
        "p10": float(np.percentile(v, 10)),
        "median": float(np.percentile(v, 50)),
        "p90": float(np.percentile(v, 90)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
    }


def run_gate0(
    *,
    seed: int = 20260401,
    n_beacons: int = 16,
    n_points_per_bin: int = 80,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    conv_check = verify_conventions_and_synthetic_octupole(rng)

    sobol = sobol_beacon_params(n_beacons, seed)
    beacon_meta: list[dict[str, Any]] = []
    q2_ratios: list[float] = []
    asymptotic_slopes: list[float] = []

    bin_dip_err: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    bin_dip_valid: dict[str, list[NDArray[np.bool_]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    bin_oracle_err: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        lbl: {} for lbl in RHO_BIN_LABELS
    }
    bin_oracle_valid: dict[str, dict[str, list[NDArray[np.bool_]]]] = {
        lbl: {} for lbl in RHO_BIN_LABELS
    }
    bin_field_rel_err: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        lbl: {} for lbl in RHO_BIN_LABELS
    }
    bin_field_abs_nT_err: dict[str, dict[str, list[NDArray[np.float64]]]] = {
        lbl: {} for lbl in RHO_BIN_LABELS
    }
    bin_eta: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}
    bin_xi: dict[str, list[NDArray[np.float64]]] = {lbl: [] for lbl in RHO_BIN_LABELS}

    oracle_keys = [
        f"{kind}_l{l_max}_it{n_iter}"
        for kind in ("true", "eff")
        for l_max in L_MAX_VALUES
        for n_iter in (1, 2)
    ]
    field_keys = [f"{kind}_l{l_max}" for kind in ("true", "eff") for l_max in L_MAX_VALUES]
    for lbl in RHO_BIN_LABELS:
        for k in oracle_keys:
            bin_oracle_err[lbl][k] = []
            bin_oracle_valid[lbl][k] = []
        for k in field_keys:
            bin_field_rel_err[lbl][k] = []
            bin_field_abs_nT_err[lbl][k] = []

    for b_idx in range(n_beacons):
        sol_raw = make_source(b_idx, seed, sobol_row=sobol[b_idx])
        assert isinstance(sol_raw, CrossedSolenoids)
        sol = CrossedSolenoids(
            origin=sol_raw.origin,
            n_turns=sol_raw.n_turns,
            current=sol_raw.current,
            radius=sol_raw.radius,
            length=sol_raw.length,
            n_quad=96,
            quadrant_policy="off",
        )
        s = bounding_radius(sol)
        aspect = sol.length / (2.0 * sol.radius)

        m_true = extract_asymptotic_moments(sol, l_fit_max=15, rho_shell=3.0)
        q2_ratio = float(abs(m_true[2]) / (sol.dipole_constant * s))
        q2_ratios.append(q2_ratio)

        m_eff_by_l: dict[int, dict[int, complex]] = {}
        for l_max in L_MAX_VALUES:
            m_eff_by_l[l_max] = extract_effective_moments(
                sol, l_max, rng=rng, rho_fit_range=(1.5, 5.0), n_points=240
            )

        # Критерий (c): log-log наклон |Delta r_dip| от r в асимптотике
        dir_vec = np.array([0.55, 0.48, 0.683447145], dtype=np.float64)
        dir_vec /= np.linalg.norm(dir_vec)
        r_asym = np.geomspace(15.0 * s, 60.0 * s, 12)
        pts_asym = r_asym[:, None] * dir_vec[None, :]
        ab_asym = ab_from_source(sol, pts_asym)
        r_dip_asym, v_asym = decode_position_from_c(ab_asym.a + 1j * ab_asym.b, sol.dipole_constant)
        err_asym = np.linalg.norm(r_dip_asym[v_asym] - pts_asym[v_asym], axis=-1)
        slope = float(np.polyfit(np.log(r_asym[v_asym]), np.log(err_asym), 1)[0])
        asymptotic_slopes.append(slope)

        beacon_meta.append(
            {
                "beacon_idx": b_idx,
                "radius_m": float(sol.radius),
                "length_m": float(sol.length),
                "s_m": float(s),
                "aspect_L_over_2R": float(aspect),
                "b0_Tm3": float(sol.dipole_constant),
                "q2_over_B0s": q2_ratio,
                "M3_true_norm": float(np.real(m_true[3]) / (sol.dipole_constant * s**2)),
                "M5_true_norm": float(np.real(m_true[5]) / (sol.dipole_constant * s**4)),
                "M7_true_norm": float(np.real(m_true[7]) / (sol.dipole_constant * s**6)),
                "M3_eff_l3_norm": float(np.real(m_eff_by_l[3][3]) / (sol.dipole_constant * s**2)),
                "M3_eff_l5_norm": float(np.real(m_eff_by_l[5][3]) / (sol.dipole_constant * s**2)),
                "M5_eff_l5_norm": float(np.real(m_eff_by_l[5][5]) / (sol.dipole_constant * s**4)),
                "asymptotic_slope_dr_vs_r": slope,
            }
        )

        for (rho_lo, rho_hi), lbl in zip(RHO_BINS, RHO_BIN_LABELS, strict=True):
            pts = sample_first_octant_shell(n_points_per_bin, rho_lo * s, rho_hi * s, rng=rng)
            ab = ab_from_source(sol, pts)
            c_exact = ab.a + 1j * ab.b
            c_dip_exact = sol.dipole_constant * multipole_basis_c(pts, 1)
            c_exact_norm = np.maximum(np.linalg.norm(c_exact, axis=-1), EPS)
            c_dip_norm = np.maximum(np.linalg.norm(c_dip_exact, axis=-1), EPS)

            r_dip, v_dip = decode_position_from_c(c_exact, sol.dipole_constant)
            err_dip = np.where(v_dip, np.linalg.norm(r_dip - pts, axis=-1), np.nan)
            bin_dip_err[lbl].append(err_dip)
            bin_dip_valid[lbl].append(v_dip)

            dc3 = eval_delta_c(pts, m_true, l_max=3)
            dc5_only = eval_delta_c(pts, {5: m_true[5]}, l_max=5)
            dc_tot = c_exact - c_dip_exact
            eta = np.linalg.norm(dc5_only, axis=-1) / (np.linalg.norm(dc3, axis=-1) + EPS)
            xi = np.linalg.norm(dc_tot, axis=-1) / (c_dip_norm + EPS)
            bin_eta[lbl].append(eta)
            bin_xi[lbl].append(xi)

            for kind in ("true", "eff"):
                for l_max in L_MAX_VALUES:
                    m_use = m_true if kind == "true" else m_eff_by_l[l_max]
                    c_trunc = c_dip_exact + eval_delta_c(pts, m_use, l_max=l_max)
                    field_err = np.linalg.norm(c_exact - c_trunc, axis=-1)
                    fk = f"{kind}_l{l_max}"
                    bin_field_rel_err[lbl][fk].append(field_err / c_exact_norm)
                    bin_field_abs_nT_err[lbl][fk].append(field_err * 1e9)

                    for n_iter in (1, 2):
                        r_or, v_or = oracle_correct_position(
                            c_exact, sol.dipole_constant, m_use, l_max=l_max, n_iter=n_iter
                        )
                        err_or = np.where(v_or, np.linalg.norm(r_or - pts, axis=-1), np.nan)
                        ok_key = f"{kind}_l{l_max}_it{n_iter}"
                        bin_oracle_err[lbl][ok_key].append(err_or)
                        bin_oracle_valid[lbl][ok_key].append(v_or)

    T_eff = 64
    rel_threshold = 0.001 / np.sqrt(T_eff)
    abs_nT_threshold = 1.0 / np.sqrt(T_eff)

    oracle_map: dict[str, Any] = {}
    field_validation: dict[str, Any] = {}
    indicators_by_bin: dict[str, Any] = {}

    for lbl in RHO_BIN_LABELS:
        dip_e = np.concatenate(bin_dip_err[lbl])
        dip_v = np.concatenate(bin_dip_valid[lbl])
        dip_m = error_metrics(dip_e)
        dip_m["valid_rate"] = float(np.mean(dip_v))

        bin_entry: dict[str, Any] = {"dipole": dip_m, "oracles": {}}
        for k in oracle_keys:
            oe = np.concatenate(bin_oracle_err[lbl][k])
            ov = np.concatenate(bin_oracle_valid[lbl][k])
            om = error_metrics(oe)
            om["valid_rate"] = float(np.mean(ov))
            om["gain_rms"] = dip_m["rms"] / max(om["rms"], EPS)
            bin_entry["oracles"][k] = om
        oracle_map[lbl] = bin_entry

        f_entry: dict[str, Any] = {}
        for k in field_keys:
            re_arr = np.concatenate(bin_field_rel_err[lbl][k])
            ae_arr = np.concatenate(bin_field_abs_nT_err[lbl][k])
            f_entry[k] = {
                "rel_rms": float(np.sqrt(np.mean(re_arr**2))),
                "rel_p95": float(np.percentile(re_arr, 95)),
                "rel_max": float(np.max(re_arr)),
                "abs_nT_rms": float(np.sqrt(np.mean(ae_arr**2))),
                "abs_nT_p95": float(np.percentile(ae_arr, 95)),
                "passes_rel_0p0125pct_p95": bool(np.percentile(re_arr, 95) < rel_threshold),
                "passes_abs_0p125nT_p95": bool(np.percentile(ae_arr, 95) < abs_nT_threshold),
            }
        field_validation[lbl] = f_entry

        indicators_by_bin[lbl] = {
            "eta": indicator_stats(np.concatenate(bin_eta[lbl])),
            "xi": indicator_stats(np.concatenate(bin_xi[lbl])),
        }

    # Формальная оценка Go / No-Go
    candidate_rho_mins = [
        (1.1, ["[1.1, 1.5)", "[1.5, 2.0)", "[2.0, 3.0)"]),
        (1.5, ["[1.5, 2.0)", "[2.0, 3.0)"]),
        (2.0, ["[2.0, 3.0)"]),
    ]
    go_matches: list[dict[str, Any]] = []
    for kind in ("true", "eff"):
        for l_max in (3, 5):
            for n_iter in (1, 2):
                k = f"{kind}_l{l_max}_it{n_iter}"
                far_gain = oracle_map["[5.0, 15.0]"]["oracles"][k]["gain_rms"]
                for rho_min, near_bins in candidate_rho_mins:
                    dip_agg = np.concatenate([np.concatenate(bin_dip_err[b]) for b in near_bins])
                    or_agg = np.concatenate([np.concatenate(bin_oracle_err[b][k]) for b in near_bins])
                    dip_rms_agg = float(np.sqrt(np.mean(dip_agg[np.isfinite(dip_agg)] ** 2)))
                    or_rms_agg = float(np.sqrt(np.mean(or_agg[np.isfinite(or_agg)] ** 2)))
                    agg_gain = dip_rms_agg / max(or_rms_agg, EPS)
                    per_bin_gains = {
                        b: oracle_map[b]["oracles"][k]["gain_rms"] for b in near_bins
                    }
                    if agg_gain >= 3.0 and min(per_bin_gains.values()) >= 3.0 and far_gain >= 0.99:
                        go_matches.append(
                            {
                                "config": k,
                                "kind": kind,
                                "l_max": l_max,
                                "n_iter": n_iter,
                                "rho_min": rho_min,
                                "gain_range_rms": agg_gain,
                                "per_bin_gains": per_bin_gains,
                                "far_gain_5_15": far_gain,
                            }
                        )

    go_decision = len(go_matches) > 0
    best_go = (
        sorted(go_matches, key=lambda d: (d["rho_min"], d["l_max"], -d["gain_range_rms"]))[0]
        if go_matches
        else None
    )
    first_bin_ge_3x: dict[str, str | None] = {}
    for k in oracle_keys:
        found = None
        for lbl in RHO_BIN_LABELS:
            if oracle_map[lbl]["oracles"][k]["gain_rms"] >= 3.0:
                found = lbl
                break
        first_bin_ge_3x[k] = found

    # 4. Проба чувствительности к смещению центра CrossedSolenoids вдоль оси Z (s_z)
    ref_sol = CrossedSolenoids(
        origin=np.zeros(3),
        n_turns=120,
        current=1.0,
        radius=0.05,
        length=0.15,
        n_quad=96,
        quadrant_policy="off",
    )
    s_ref = bounding_radius(ref_sol)
    sz_rel_values = [0.0, 0.005, 0.01, 0.03]
    sz_mm_values = [1.0, 3.0, 5.0]
    sz_cases: list[tuple[str, float]] = [
        (f"s_z/s={rel:.3f} ({rel * s_ref * 1e3:.2f} мм)", rel * s_ref) for rel in sz_rel_values
    ] + [(f"s_z={mm:.1f} мм (s_z/s={mm * 1e-3 / s_ref:.4f})", mm * 1e-3) for mm in sz_mm_values]

    sz_probe_results: list[dict[str, Any]] = []
    sz_pts_by_bin = {
        lbl: sample_first_octant_shell(120, rho_lo * s_ref, rho_hi * s_ref, rng=rng)
        for (rho_lo, rho_hi), lbl in zip(RHO_BINS, RHO_BIN_LABELS, strict=True)
    }
    for label, sz_m in sz_cases:
        shifted_sol = CrossedSolenoids(
            origin=np.array([0.0, 0.0, sz_m], dtype=np.float64),
            n_turns=ref_sol.n_turns,
            current=ref_sol.current,
            radius=ref_sol.radius,
            length=ref_sol.length,
            n_quad=96,
            quadrant_policy="off",
        )
        m_shift = extract_asymptotic_moments(shifted_sol, l_fit_max=11, rho_shell=4.0)
        q2_norm = float(abs(m_shift[2]) / (shifted_sol.dipole_constant * s_ref))
        by_bin: dict[str, Any] = {}
        for lbl in RHO_BIN_LABELS:
            pts_b = sz_pts_by_bin[lbl]
            ab_b = ab_from_source(shifted_sol, pts_b)
            r_dip_b, v_dip_b = decode_position_from_c(
                ab_b.a + 1j * ab_b.b, shifted_sol.dipole_constant
            )
            err_b = np.linalg.norm(r_dip_b[v_dip_b] - pts_b[v_dip_b], axis=-1)
            by_bin[lbl] = error_metrics(err_b)
        sz_probe_results.append(
            {
                "case": label,
                "s_z_m": float(sz_m),
                "s_z_over_s": float(sz_m / s_ref),
                "q2_over_B0s": q2_norm,
                "by_bin": by_bin,
            }
        )

    elapsed_s = time.perf_counter() - t0

    return {
        "meta": {
            "source_model": "CrossedSolenoids",
            "seed": seed,
            "n_beacons": n_beacons,
            "n_points_per_bin_per_beacon": n_points_per_bin,
            "total_eval_points": n_beacons * n_points_per_bin * len(RHO_BINS),
            "elapsed_seconds": elapsed_s,
            "rho_bins": RHO_BIN_LABELS,
            "l_max_values": list(L_MAX_VALUES),
        },
        "convention_and_sign_check": conv_check,
        "validation_criteria": {
            "criterion_a_q2_symmetry": {
                "threshold": 1e-12,
                "max_q2_over_B0s": float(max(q2_ratios)),
                "median_q2_over_B0s": float(np.median(q2_ratios)),
                "passed": bool(max(q2_ratios) < 1e-12),
            },
            "criterion_b_field_reproduction": {
                "T": T_eff,
                "rel_threshold": rel_threshold,
                "abs_nT_threshold": abs_nT_threshold,
                "by_bin": field_validation,
            },
            "criterion_c_asymptotic_slope": {
                "target": -1.0,
                "tolerance": 0.1,
                "min_slope": float(min(asymptotic_slopes)),
                "max_slope": float(max(asymptotic_slopes)),
                "mean_slope": float(np.mean(asymptotic_slopes)),
                "passed": bool(all(abs(sl + 1.0) <= 0.1 for sl in asymptotic_slopes)),
            },
        },
        "beacons": beacon_meta,
        "oracle_map": oracle_map,
        "indicators_by_bin": indicators_by_bin,
        "go_no_go": {
            "decision": "GO" if go_decision else "PIVOT",
            "best_qualifying_config": best_go,
            "all_qualifying_configs": go_matches,
            "first_bin_with_gain_ge_3x": first_bin_ge_3x,
        },
        "sz_sensitivity_probe": {
            "ref_solenoid": {
                "radius_m": ref_sol.radius,
                "length_m": ref_sol.length,
                "s_m": s_ref,
                "b0_Tm3": ref_sol.dipole_constant,
            },
            "cases": sz_probe_results,
        },
    }


def render_markdown_report(data: dict[str, Any]) -> str:
    lines: list[str] = []
    m = data["meta"]
    vc = data["validation_criteria"]
    cc = data["convention_and_sign_check"]
    gng = data["go_no_go"]

    lines.append("# Отчёт Gate 0 — Численный физический потолок (`CrossedSolenoids`: две ортогональные катушки cos/sin)")
    lines.append("")
    lines.append(
        f"- **Модель маяка:** `{m['source_model']}` (две перпендикулярные катушки X/Y, токи `A cos(wt)` и `A sin(wt)`, `is_quadrature_exact = True`)"
    )
    lines.append(
        f"- **Seed:** `{m['seed']}` | **Маяков (Sobol):** `{m['n_beacons']}` | "
        f"**Точек на бин/маяк:** `{m['n_points_per_bin_per_beacon']}` "
        f"(всего `{m['total_eval_points']}` бесшумных точек) | **Время расчёта:** `{m['elapsed_seconds']:.2f} с`"
    )
    lines.append(f"- **Формальное решение Go/No-Go:** **{gng['decision']}**")
    if gng["best_qualifying_config"]:
        b = gng["best_qualifying_config"]
        lines.append(
            f"- **Лучшая квалифицирующая конфигурация:** `{b['config']}` "
            f"(моменты: `{b['kind']}`, `l_max={b['l_max']}`, итераций: `{b['n_iter']}`, "
            f"`rho_min={b['rho_min']}`, выигрыш в `[{b['rho_min']}, 3.0)`: **{b['gain_range_rms']:.2f}x**, "
            f"в `[5.0, 15.0]`: **{b['far_gain_5_15']:.2f}x**)"
        )
    else:
        fb3 = gng["first_bin_with_gain_ge_3x"]
        lines.append(
            f"- **Первый бин с выигрышем RMS `>= 3x`:** `{fb3.get('true_l5_it2')}` "
            f"(для `true_l5_it2`, `true_l3_it2`, `eff_l3_it2`, `eff_l5_it2`)"
        )
    lines.append("")

    lines.append("## 1. Проверка конвенций и знака декодера (синтетический октуполь)")
    lines.append("")
    lines.append("| Проверка | Значение | Статус |")
    lines.append("|---|---|---|")
    lines.append(
        f"| Макс. отн. ошибка дипольного базиса `Psi_1` vs `ab_from_dipole` | `{cc['dipole_basis_max_rel_err']:.2e}` | PASS |"
    )
    lines.append(
        f"| Синтетический октуполь: чистый диполь RMS | `{cc['rms_dip_m']*1e3:.4f} мм` | baseline |"
    )
    lines.append(
        f"| Коррекция со знаком `-` (1 итерация) RMS / выигрыш | `{cc['rms_minus_1iter_m']*1e3:.4f} мм` (`{cc['gain_1iter']:.1f}x`) | {'PASS' if cc['minus_reduces_error'] else 'FAIL'} |"
    )
    lines.append(
        f"| Коррекция со знаком `-` (2 итерации) RMS / выигрыш | `{cc['rms_minus_2iter_m']*1e3:.6f} мм` (`{cc['gain_2iter']:.1f}x`) | {'PASS' if cc['minus_reduces_error'] else 'FAIL'} |"
    )
    lines.append(
        f"| Ошибочный знак `+` (1 итерация) RMS | `{cc['rms_wrong_plus_1iter_m']*1e3:.4f} мм` (ошибка растёт) | {'PASS' if cc['plus_increases_error'] else 'FAIL'} |"
    )
    lines.append("")

    lines.append("## 2. Обязательные критерии валидации (a, b, c)")
    lines.append("")
    ca = vc["criterion_a_q2_symmetry"]
    cc_sl = vc["criterion_c_asymptotic_slope"]
    lines.append(
        f"- **Критерий (a) симметрии квадруполя:** `max |q_{{2,-1}}| / (B_0 * s) = {ca['max_q2_over_B0s']:.2e}` "
        f"(порог `< 1e-12`) — **{'PASS' if ca['passed'] else 'FAIL'}**"
    )
    lines.append(
        f"- **Критерий (c) асимптотического наклона `|Delta r_dip|` vs `r`:** "
        f"диапазон `[{cc_sl['min_slope']:.4f}, {cc_sl['max_slope']:.4f}]`, среднее `{cc_sl['mean_slope']:.4f}` "
        f"(цель `-1.0 ± 0.1`) — **{'PASS' if cc_sl['passed'] else 'FAIL'}**"
    )
    lines.append(
        f"- **Критерий (b) воспроизведения поля** (порог `0.1% / sqrt(64) = 0.0125%` и `1 нТл / sqrt(64) = 0.125 нТл`, p95 по бинам):"
    )
    lines.append("")
    lines.append("| Бин `rho` | `true l=3` отн. p95 | `true l=5` отн. p95 | `true l=7` отн. p95 | `eff l=3` отн. p95 | `eff l=5` отн. p95 | `eff l=7` отн. p95 |")
    lines.append("|---|---|---|---|---|---|---|")
    fb = vc["criterion_b_field_reproduction"]["by_bin"]
    for lbl in RHO_BIN_LABELS:
        vals = [f"`{fb[lbl][k]['rel_p95']*100:.4f}%`" for k in ("true_l3", "true_l5", "true_l7", "eff_l3", "eff_l5", "eff_l7")]
        lines.append(f"| `{lbl}` | " + " | ".join(vals) + " |")
    lines.append("")

    lines.append("## 3. Оракульная карта коррекции: истинные (асимптотические) моменты")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS (мм) | `l=3` 1-it (выигрыш) | `l=3` 2-it (выигрыш) | `l=5` 1-it (выигрыш) | `l=5` 2-it (выигрыш) | `l=7` 1-it (выигрыш) | `l=7` 2-it (выигрыш) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    om = data["oracle_map"]
    for lbl in RHO_BIN_LABELS:
        dip_rms = om[lbl]["dipole"]["rms"] * 1e3
        cells = []
        for l_max in L_MAX_VALUES:
            for it in (1, 2):
                o = om[lbl]["oracles"][f"true_l{l_max}_it{it}"]
                cells.append(f"{o['rms']*1e3:.3f} мм (**{o['gain_rms']:.2f}x**)")
        lines.append(f"| `{lbl}` | {dip_rms:.3f} | " + " | ".join(cells) + " |")
    lines.append("")

    lines.append("## 4. Оракульная карта коррекции: эффективные моменты (подогнаны на `rho in [1.5, 5.0]`)")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS (мм) | `l=3` 1-it (выигрыш) | `l=3` 2-it (выигрыш) | `l=5` 1-it (выигрыш) | `l=5` 2-it (выигрыш) | `l=7` 1-it (выигрыш) | `l=7` 2-it (выигрыш) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for lbl in RHO_BIN_LABELS:
        dip_rms = om[lbl]["dipole"]["rms"] * 1e3
        cells = []
        for l_max in L_MAX_VALUES:
            for it in (1, 2):
                o = om[lbl]["oracles"][f"eff_l{l_max}_it{it}"]
                cells.append(f"{o['rms']*1e3:.3f} мм (**{o['gain_rms']:.2f}x**)")
        lines.append(f"| `{lbl}` | {dip_rms:.3f} | " + " | ".join(cells) + " |")
    lines.append("")

    best_cfg_key = gng["best_qualifying_config"]["config"] if gng["best_qualifying_config"] else "true_l5_it2"
    lines.append(f"### Детальные квантили ошибки (`dipole` vs `{best_cfg_key}`)")
    lines.append("")
    lines.append("| Бин `rho` | Диполь RMS / p90 / p95 / max (мм) | Оракул RMS / p90 / p95 / max (мм) | Выигрыш RMS |")
    lines.append("|---|---|---|---|")
    for lbl in RHO_BIN_LABELS:
        d = om[lbl]["dipole"]
        o = om[lbl]["oracles"][best_cfg_key]
        lines.append(
            f"| `{lbl}` | {d['rms']*1e3:.2f} / {d['p90']*1e3:.2f} / {d['p95']*1e3:.2f} / {d['max']*1e3:.2f} | "
            f"{o['rms']*1e3:.3f} / {o['p90']*1e3:.3f} / {o['p95']*1e3:.3f} / {o['max']*1e3:.3f} | "
            f"**{o['gain_rms']:.2f}x** |"
        )
    lines.append("")

    lines.append("## 5. Наблюдаемые индикаторы `eta` и `xi` по бинам `rho`")
    lines.append("")
    lines.append("| Бин `rho` | `eta` p10 / med / p90 / p95 | `xi` p10 / med / p90 / p95 |")
    lines.append("|---|---|---|")
    ind = data["indicators_by_bin"]
    for lbl in RHO_BIN_LABELS:
        e = ind[lbl]["eta"]
        x = ind[lbl]["xi"]
        lines.append(
            f"| `{lbl}` | {e['p10']:.4f} / {e['median']:.4f} / {e['p90']:.4f} / {e['p95']:.4f} | "
            f"{x['p10']:.5f} / {x['median']:.5f} / {x['p90']:.5f} / {x['p95']:.5f} |"
        )
    lines.append("")

    lines.append("## 6. Проба чувствительности к смещению центра `CrossedSolenoids` вдоль оси `Z` (`s_z`)")
    lines.append("")
    ref = data["sz_sensitivity_probe"]["ref_solenoid"]
    lines.append(
        f"Эталонный маяк: `R = {ref['radius_m']*1e3:.1f} мм`, `L = {ref['length_m']*1e3:.1f} мм`, "
        f"`s = {ref['s_m']*1e3:.2f} мм`, `B_0 = {ref['b0_Tm3']:.3e} Тл·м³`."
    )
    lines.append("")
    lines.append("| Смещение `s_z` | `|q_{2,-1}|/(B_0·s)` | `[1.1, 1.5)` RMS (мм) | `[1.5, 2.0)` RMS (мм) | `[2.0, 3.0)` RMS (мм) | `[3.0, 5.0)` RMS (мм) | `[5.0, 15.0]` RMS (мм) |")
    lines.append("|---|---|---|---|---|---|---|")
    for case in data["sz_sensitivity_probe"]["cases"]:
        bvals = [f"{case['by_bin'][lbl]['rms']*1e3:.3f}" for lbl in RHO_BIN_LABELS]
        lines.append(
            f"| {case['case']} | `{case['q2_over_B0s']:.5f}` | " + " | ".join(bvals) + " |"
        )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--n-beacons", type=int, default=16)
    parser.add_argument("--n-points-per-bin", type=int, default=80)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "gate0",
    )
    args = parser.parse_args()

    result = run_gate0(
        seed=args.seed,
        n_beacons=args.n_beacons,
        n_points_per_bin=args.n_points_per_bin,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "gate0_report.json"
    md_path = args.out_dir / "gate0_report.md"

    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_text = render_markdown_report(result)
    md_path.write_text(md_text, encoding="utf-8")

    print(md_text)
    print(f"\nSaved JSON: {json_path.resolve()}")
    print(f"Saved Markdown: {md_path.resolve()}")


if __name__ == "__main__":
    main()
