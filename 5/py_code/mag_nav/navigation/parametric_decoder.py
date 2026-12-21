"""Параметрическая прямая модель CrossedSolenoids и локально-нормированный декартов LM-декодер.

Реализация Варианта B (Gate 0.5):
- единая функция поля ``crossed_solenoids_ab`` (2P и 4P) с гладкими аналитическими
  пределами (диполь, тонкая катушка / два магнитных полюса, плоский круговой виток
  с осевой веткой);
- каноническая биекция ``(p1, delta_p2) <-> (R/r0, L/r0)``, выровненная по наблюдаемости
  октуполя ``p1 = v - 3u``;
- всегда-валидный полевой радиус ``r_eff = (sqrt(3)*B0 / sqrt(||a||^2 + ||b||^2))^(1/3)``;
- локально-нормированный декартов решатель Левенберга–Марквардта ``solve_position_parametric``
  с экстерьерной проекцией, рестартом при высоком остатке и предохранителем по 6D невязке.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ellipe, ellipk

from ..convention import EPS, MU_0, as_points
from ..signal.ab_params import ab_invariants
from ..source.base import orthonormal_frame
from ..source.solenoid import gauss_legendre, loop_field_cylindrical
from .position import solve_position

__all__ = [
    "ParametricSolution",
    "crossed_solenoids_ab",
    "canonical_to_rl",
    "rl_to_canonical",
    "field_radius_eff",
    "solve_position_parametric",
]

_LIMIT_DIPOLE_RATIO: Final[float] = 1e-4
_LIMIT_THIN_RATIO: Final[float] = 1e-4
_LIMIT_LOOP_RATIO: Final[float] = 1e-4
_LIMIT_AXIS_RATIO: Final[float] = 1e-5
_SQRT3: Final[float] = float(np.sqrt(3.0))
_AXIS_X: Final[NDArray[np.float64]] = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_AXIS_Y: Final[NDArray[np.float64]] = np.array([0.0, 1.0, 0.0], dtype=np.float64)


# --------------------------------------------------------------------------- #
# 1. Каноническая биекция параметров (p1, delta_p2) <-> (R/r0, L/r0)
# --------------------------------------------------------------------------- #
def rl_to_canonical(
    r_norm: float | NDArray[np.float64],
    l_norm: float | NDArray[np.float64],
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Преобразовать безразмерные ``(R/r0, L/r0)`` в каноническую пару ``(p1, delta_p2)``.

    ``u = (R/r0)^2 >= 0``, ``v = (L/r0)^2 >= 0``,
    ``p1 = v - 3*u``, ``p2 = u + v/4``,
    ``delta_p2 = p2 - max(p1/4, -p1/3) >= 0``.
    """
    is_scalar = np.ndim(r_norm) == 0 and np.ndim(l_norm) == 0
    rn = np.asarray(r_norm, dtype=np.float64)
    ln = np.asarray(l_norm, dtype=np.float64)
    if np.any(rn < 0.0) or np.any(ln < 0.0):
        raise ValueError("r_norm и l_norm должны быть неотрицательными")
    u = rn * rn
    v = ln * ln
    p1 = v - 3.0 * u
    p2 = u + 0.25 * v
    p2_min = np.maximum(0.25 * p1, -p1 / 3.0)
    delta_p2 = np.maximum(p2 - p2_min, 0.0)
    if is_scalar:
        return float(p1.item()), float(delta_p2.item())
    return p1, delta_p2


def canonical_to_rl(
    p1: float | NDArray[np.float64],
    delta_p2: float | NDArray[np.float64],
) -> tuple[float | NDArray[np.float64], float | NDArray[np.float64]]:
    """Обратная биекция ``(p1 in R, delta_p2 >= 0) -> (R/r0, L/r0)`` без невалидных состояний."""
    is_scalar = np.ndim(p1) == 0 and np.ndim(delta_p2) == 0
    p1_a = np.asarray(p1, dtype=np.float64)
    dp2_a = np.asarray(delta_p2, dtype=np.float64)
    if np.any(dp2_a < -1e-12):
        raise ValueError("delta_p2 должен быть неотрицательным")
    dp2_safe = np.maximum(dp2_a, 0.0)
    p2 = np.maximum(0.25 * p1_a, -p1_a / 3.0) + dp2_safe
    u = np.maximum((4.0 * p2 - p1_a) / 7.0, 0.0)
    v = np.maximum((12.0 * p2 + 4.0 * p1_a) / 7.0, 0.0)
    rn = np.sqrt(u)
    ln = np.sqrt(v)
    if is_scalar:
        return float(rn.item()), float(ln.item())
    return rn, ln


# --------------------------------------------------------------------------- #
# 2. Прямая модель CrossedSolenoids с аналитическими предельными ветками
# --------------------------------------------------------------------------- #
def _dipole_field_single(
    points: NDArray[np.float64],
    b0: float,
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    r2 = np.sum(points * points, axis=-1, keepdims=True)
    r2_safe = np.maximum(r2, EPS)
    r5_safe = r2_safe * r2_safe * np.sqrt(r2_safe)
    e_dot_r = np.sum(points * axis, axis=-1, keepdims=True)
    return (float(b0) / r5_safe) * (3.0 * e_dot_r * points - r2 * axis)


def _thin_coil_field_single(
    points: NDArray[np.float64],
    b0: float,
    length: float,
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    half_l = 0.5 * float(length)
    r_plus = points - half_l * axis
    r_minus = points + half_l * axis
    d_plus = np.maximum(np.sum(r_plus * r_plus, axis=-1, keepdims=True), EPS) ** 1.5
    d_minus = np.maximum(np.sum(r_minus * r_minus, axis=-1, keepdims=True), EPS) ** 1.5
    return (float(b0) / float(length)) * (r_plus / d_plus - r_minus / d_minus)


def _flat_loop_field_single(
    points: NDArray[np.float64],
    b0: float,
    radius: float,
    axis: NDArray[np.float64],
) -> NDArray[np.float64]:
    R = float(radius)
    R2 = R * R
    z_cyl = np.sum(points * axis, axis=-1)
    r_perp = points - z_cyl[..., None] * axis
    rho_cyl = np.linalg.norm(r_perp, axis=-1)

    beta_sq = (R + rho_cyl) ** 2 + z_cyl**2
    beta = np.sqrt(np.maximum(beta_sq, EPS))
    alpha_sq = np.maximum((R - rho_cyl) ** 2 + z_cyl**2, EPS)

    on_axis = rho_cyl < _LIMIT_AXIS_RATIO * beta

    # Общая ветка (эллиптические интегралы)
    k2 = np.clip(4.0 * R * rho_cyl / np.maximum(beta_sq, EPS), 0.0, 1.0 - 1e-14)
    K = ellipk(k2)
    E = ellipe(k2)
    pref = 2.0 * float(b0) / (np.pi * R2 * beta)

    bz_off = pref * (K + (R2 - rho_cyl**2 - z_cyl**2) / alpha_sq * E)
    rho_safe = np.where(on_axis, 1.0, rho_cyl)
    # B_rho / rho_cyl — прямое умножение на r_perp исключает деление на 0 у оси
    brho_over_rho_off = (pref * z_cyl / (rho_safe * rho_safe)) * (
        -K + (R2 + rho_cyl**2 + z_cyl**2) / alpha_sq * E
    )

    # Осевая ветка (гладкое разложение при rho_cyl / beta < 1e-5)
    rz_sq = np.maximum(R2 + z_cyl**2, EPS)
    bz_on = 2.0 * float(b0) / (rz_sq**1.5)
    brho_over_rho_on = 3.0 * float(b0) * z_cyl / (rz_sq**2.5)

    bz = np.where(on_axis, bz_on, bz_off)
    brho_over_rho = np.where(on_axis, brho_over_rho_on, brho_over_rho_off)

    return bz[..., None] * axis + brho_over_rho[..., None] * r_perp


def _general_solenoid_field_single(
    points: NDArray[np.float64],
    b0: float,
    radius: float,
    length: float,
    axis: NDArray[np.float64],
    n_quad: int = 48,
) -> NDArray[np.float64]:
    pz = np.sum(points * axis, axis=-1)
    r_perp = points - pz[..., None] * axis
    rho = np.linalg.norm(r_perp, axis=-1)

    t_nodes, weights = gauss_legendre(int(n_quad))
    half_l = 0.5 * float(length)
    node_shape = (int(n_quad),) + (1,) * pz.ndim
    rho_all = np.broadcast_to(rho[np.newaxis, ...], (int(n_quad),) + rho.shape)
    zeta_all = pz[np.newaxis, ...] - half_l * t_nodes.reshape(node_shape)
    br_all, bz_all = loop_field_cylindrical(rho_all, zeta_all, float(radius), current=1.0)
    weight_shape = weights.reshape(node_shape)
    b_rho = np.sum(br_all * weight_shape, axis=0)
    b_zeta = np.sum(bz_all * weight_shape, axis=0)

    # B0 = mu0 * N * I * R^2 / 4  =>  0.5 * N * I = 2 * B0 / (mu0 * R^2)
    factor = 2.0 * float(b0) / (MU_0 * float(radius) ** 2)
    b_rho *= factor
    b_zeta *= factor
    rho_hat = np.divide(
        r_perp, rho[..., None], out=np.zeros_like(r_perp), where=(rho[..., None] > 0.0)
    )
    return b_zeta[..., None] * axis + b_rho[..., None] * rho_hat


def _single_solenoid_field_b0(
    points: NDArray[np.float64],
    b0: float,
    radius: float,
    length: float,
    axis: NDArray[np.float64],
    *,
    n_quad: int = 48,
) -> NDArray[np.float64]:
    """Поле одной катушки с известной дипольной константой ``B0`` и гладкими пределами."""
    R = float(radius)
    L = float(length)
    if R < 0.0 or L < 0.0:
        raise ValueError(f"Радиус и длина должны быть >= 0, получено R={R}, L={L}")

    s = float(np.hypot(0.5 * L, R))
    if s == 0.0:
        return _dipole_field_single(points, b0, axis)

    r_norm = np.linalg.norm(points, axis=-1)
    dip_mask = (s / np.maximum(r_norm, EPS)) < _LIMIT_DIPOLE_RATIO

    if np.all(dip_mask):
        return _dipole_field_single(points, b0, axis)

    if R < _LIMIT_THIN_RATIO * s and L > 0.0:
        full = _thin_coil_field_single(points, b0, L, axis)
    elif L < _LIMIT_LOOP_RATIO * s and R > 0.0:
        full = _flat_loop_field_single(points, b0, R, axis)
    else:
        full = _general_solenoid_field_single(points, b0, R, L, axis, n_quad=n_quad)

    if np.any(dip_mask):
        dip = _dipole_field_single(points, b0, axis)
        return np.where(dip_mask[..., None], dip, full)
    return full


def crossed_solenoids_ab(
    r: ArrayLike,
    b0: float,
    r_x: float,
    l_x: float,
    r_y: float | None = None,
    l_y: float | None = None,
    *,
    n_quad: int = 48,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Прямая модель ``(a, b)`` для двух перпендикулярных катушек (режимы 2P и 4P).

    При ``r_y is None`` используется симметричный режим 2P (``r_y = r_x``, ``l_y = l_x``).
    Поддерживает любые формы ``r`` с последней осью 3: ``(3,)`` или ``(..., 3)``.
    """
    pts = as_points(r)
    rx = float(r_x)
    lx = float(l_x)
    ry = rx if r_y is None else float(r_y)
    ly = lx if l_y is None else float(l_y)

    a = _single_solenoid_field_b0(pts, float(b0), rx, lx, _AXIS_X, n_quad=n_quad)
    b = _single_solenoid_field_b0(pts, float(b0), ry, ly, _AXIS_Y, n_quad=n_quad)
    return a, b


# --------------------------------------------------------------------------- #
# 3. Всегда-валидный полевой радиус и декартов LM-декодер
# --------------------------------------------------------------------------- #
def field_radius_eff(a: ArrayLike, b: ArrayLike, b0: float) -> NDArray[np.float64]:
    """Всегда-валидный полевой радиус ``r_eff = (sqrt(3)*B0 / sqrt(||a||^2 + ||b||^2))^(1/3)``."""
    a_arr = as_points(a)
    b_arr = as_points(b)
    s_norm = np.sqrt(np.sum(a_arr * a_arr, axis=-1) + np.sum(b_arr * b_arr, axis=-1))
    return np.cbrt(_SQRT3 * float(b0) / np.maximum(s_norm, EPS))


def _inside_either_cylinder(
    r_bar: NDArray[np.float64],
    rx: float,
    lx: float,
    ry: float,
    ly: float,
    margin: float,
) -> bool:
    x, y, z = float(r_bar[0]), float(r_bar[1]), float(r_bar[2])
    in_x = (np.hypot(y, z) < rx + margin) and (abs(x) < 0.5 * lx + margin)
    in_y = (np.hypot(x, z) < ry + margin) and (abs(y) < 0.5 * ly + margin)
    return bool(in_x or in_y)


def _project_to_domain(
    r_bar: NDArray[np.float64],
    rx: float,
    lx: float,
    ry: float,
    ly: float,
    s_bar: float,
    *,
    is_init: bool = False,
) -> NDArray[np.float64]:
    """Проекция в 1-й октант снаружи объединения двух цилиндров с зазором 0.02*s_bar."""
    p = np.maximum(np.asarray(r_bar, dtype=np.float64), 0.0)
    r_norm = float(np.linalg.norm(p))
    if r_norm < 1e-6:
        r_hat = np.array([1.0, 1.0, 1.0], dtype=np.float64) / _SQRT3
        return r_hat * max(1.0, 1.05 * s_bar)

    if s_bar <= 0.0:
        return p

    margin = 0.02 * s_bar
    if _inside_either_cylinder(p, rx, lx, ry, ly, margin):
        r_hat = p / r_norm
        target_r = max(1.0, 1.05 * s_bar) if is_init else max(r_norm, 1.05 * s_bar)
        return r_hat * target_r
    return p


def _clamped_dipole_direction(
    a_vec: NDArray[np.float64], b_vec: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Fallback-направление в 1-м октанте из инвариантов, когда solve_position невалиден."""
    inv = ab_invariants(a_vec, b_vec)
    asq = float(inv.asq.item())
    bsq = float(inv.bsq.item())
    scale = max(asq + bsq, EPS)
    denom = max(float(inv.denominator.item()), 1e-12 * scale)
    temp = 2.0 / (3.0 * denom)
    u = float(np.sqrt(max(temp * asq - 1.0 / 3.0, 0.0)))
    v = float(np.sqrt(max(temp * bsq - 1.0 / 3.0, 0.0)))
    w = float(np.sqrt(max(5.0 / 3.0 - temp * (asq + bsq), 0.0)))
    uvw = np.array([u, v, w], dtype=np.float64)
    n = float(np.linalg.norm(uvw))
    if n < 1e-9 or not np.isfinite(n):
        return np.array([1.0, 1.0, 1.0], dtype=np.float64) / _SQRT3
    return uvw / n


@dataclass(frozen=True)
class ParametricSolution:
    """Результат работы локально-нормированного декартова LM-декодера."""

    position: NDArray[np.float64]
    converged: NDArray[np.bool_]
    n_iters: NDArray[np.int32]
    res_dipole: NDArray[np.float64]
    res_final: NDArray[np.float64]
    valid: NDArray[np.bool_]
    used_fallback: NDArray[np.bool_]
    restarted: NDArray[np.bool_]


def _run_lm_single(
    r0_bar: NDArray[np.float64],
    y_bar: NDArray[np.float64],
    y_norm: float,
    rx: float,
    lx: float,
    ry: float,
    ly: float,
    s_bar: float,
    *,
    max_iter: int,
    n_quad: int,
    fd_eps: float = 1e-6,
) -> tuple[NDArray[np.float64], float, int, bool]:
    """Один запуск декартова LM в безразмерных координатах."""
    r_curr = _project_to_domain(r0_bar, rx, lx, ry, ly, s_bar, is_init=True)

    def eval_res_vec(pts: NDArray[np.float64]) -> NDArray[np.float64]:
        a_m, b_m = crossed_solenoids_ab(pts, 1.0, rx, lx, ry, ly, n_quad=n_quad)
        f_m = np.concatenate([a_m, b_m], axis=-1)
        return (f_m - y_bar) / y_norm

    e_curr = eval_res_vec(r_curr)
    cost_curr = 0.5 * float(np.dot(e_curr, e_curr))
    res_curr = float(np.sqrt(2.0 * cost_curr))
    if res_curr < 1e-12:
        return r_curr, res_curr, 0, True

    lam = 1e-3
    converged = False
    iters_done = 0

    # Векторизованные прямые конечные разности (3 точки за 1 вызов — вдвое быстрее)
    eye3 = np.eye(3, dtype=np.float64)
    offsets_fwd = eye3 * fd_eps

    for it in range(1, max_iter + 1):
        iters_done = it
        probe_fwd = r_curr[None, :] + offsets_fwd
        e_fwd = eval_res_vec(probe_fwd)
        J = ((e_fwd - e_curr[None, :]) / fd_eps).T  # (6, 3)

        jtj = J.T @ J
        g = J.T @ e_curr
        diag_scale = np.diag(np.diag(jtj) + 1e-12)

        accepted = False
        step_norm = 0.0
        for _ in range(10):
            A_sys = jtj + lam * diag_scale
            try:
                dr = -np.linalg.solve(A_sys, g)
            except np.linalg.LinAlgError:
                lam = min(lam * 10.0, 1e8)
                continue
            step_norm = float(np.linalg.norm(dr))
            if not np.isfinite(step_norm):
                lam = min(lam * 10.0, 1e8)
                continue
            if step_norm > 0.5:
                dr = dr * (0.5 / step_norm)
                step_norm = 0.5

            r_cand = _project_to_domain(r_curr + dr, rx, lx, ry, ly, s_bar, is_init=False)
            e_cand = eval_res_vec(r_cand)
            cost_cand = 0.5 * float(np.dot(e_cand, e_cand))

            if np.isfinite(cost_cand) and cost_cand < cost_curr:
                r_curr = r_cand
                e_curr = e_cand
                cost_curr = cost_cand
                res_curr = float(np.sqrt(2.0 * cost_curr))
                lam = max(lam * 0.25, 1e-9)
                accepted = True
                break
            lam = min(lam * 4.0, 1e8)

        if not accepted:
            converged = res_curr < 1e-5
            break
        if step_norm < 1e-10 or res_curr < 1e-11:
            converged = True
            break

    return r_curr, res_curr, iters_done, converged


def solve_position_parametric(
    a: ArrayLike,
    b: ArrayLike,
    b0: float,
    r_x: float,
    l_x: float,
    r_y: float | None = None,
    l_y: float | None = None,
    *,
    r_init: ArrayLike | None = None,
    max_iter: int = 8,
    n_quad: int = 48,
    restart_threshold: float = 0.05,
    apply_safeguard: bool = True,
    max_rel_corr: float = 5.0,
) -> ParametricSolution:
    """Локально-нормированный декартов LM-декодер для ``CrossedSolenoids``.

    Принимает как одиночный кадр ``(3,)``, так и батч ``(N, 3)``.
    """
    if not (b0 > 0.0):
        raise ValueError(f"b0 должен быть > 0, получено {b0}")

    a_arr = as_points(a)
    b_arr = as_points(b)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Формы a и b не совпадают: {a_arr.shape} vs {b_arr.shape}")

    single_input = a_arr.ndim == 1
    a_2d = a_arr.reshape(-1, 3)
    b_2d = b_arr.reshape(-1, 3)
    n = a_2d.shape[0]

    r_init_2d: NDArray[np.float64] | None = None
    if r_init is not None:
        r_init_2d = as_points(r_init).reshape(-1, 3)
        if r_init_2d.shape[0] != n:
            raise ValueError("r_init должен совпадать по числу кадров с a, b")

    rx_m = float(r_x)
    lx_m = float(l_x)
    ry_m = rx_m if r_y is None else float(r_y)
    ly_m = lx_m if l_y is None else float(l_y)

    # Дипольная оценка и всегда-валидный полевой радиус (векторизованно)
    dip_sol = solve_position(a_2d, b_2d, float(b0), quadrant_policy="relaxed")
    r_eff_all = field_radius_eff(a_2d, b_2d, float(b0))

    pos_out = np.full((n, 3), np.nan, dtype=np.float64)
    conv_out = np.zeros(n, dtype=np.bool_)
    iters_out = np.zeros(n, dtype=np.int32)
    res_dip_out = np.full(n, np.nan, dtype=np.float64)
    res_fin_out = np.full(n, np.nan, dtype=np.float64)
    valid_out = np.zeros(n, dtype=np.bool_)
    fallback_out = np.zeros(n, dtype=np.bool_)
    restarted_out = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        ai = a_2d[i]
        bi = b_2d[i]
        if not (np.all(np.isfinite(ai)) and np.all(np.isfinite(bi))):
            continue
        r_eff = float(r_eff_all[i])
        if not np.isfinite(r_eff) or r_eff <= 0.0:
            continue

        dip_ok = bool(dip_sol.valid[i]) and bool(np.all(dip_sol.points[i] >= -1e-9))
        if dip_ok:
            r_dip_vec = np.maximum(dip_sol.points[i], 0.0)
            r_dip_norm = float(np.linalg.norm(r_dip_vec))
            if r_dip_norm > 0.0:
                r_ref = r_dip_norm
                r_dip_bar = r_dip_vec / r_ref
            else:
                dip_ok = False
                r_ref = r_eff
                r_dip_bar = _clamped_dipole_direction(ai, bi)
        else:
            r_ref = r_eff
            r_dip_bar = _clamped_dipole_direction(ai, bi)

        scale_b = float(b0) / (r_ref**3)
        y_bar = np.concatenate([ai, bi]) / scale_b
        y_norm = float(np.linalg.norm(y_bar))
        if y_norm <= EPS or not np.isfinite(y_norm):
            continue

        rx_bar = rx_m / r_ref
        lx_bar = lx_m / r_ref
        ry_bar = ry_m / r_ref
        ly_bar = ly_m / r_ref
        s_bar = float(max(np.hypot(0.5 * lx_bar, rx_bar), np.hypot(0.5 * ly_bar, ry_bar)))

        # 6D невязка дипольной модели
        if dip_ok:
            ad, bd = crossed_solenoids_ab(r_dip_bar, 1.0, 0.0, 0.0, n_quad=n_quad)
            e_dip = (np.concatenate([ad, bd]) - y_bar) / y_norm
            res_dip = float(np.linalg.norm(e_dip))
            if s_bar == 0.0:
                # Точный диполь: LM-итерации не требуются
                pos_out[i] = r_ref * r_dip_bar
                conv_out[i] = True
                iters_out[i] = 0
                res_dip_out[i] = res_dip
                res_fin_out[i] = res_dip
                valid_out[i] = True
                fallback_out[i] = False
                restarted_out[i] = False
                continue
        else:
            res_dip = float("inf")

        if r_init_2d is not None and np.all(np.isfinite(r_init_2d[i])):
            r0_bar = r_init_2d[i] / r_ref
        else:
            r0_bar = r_dip_bar

        r_best, res_best, it_best, conv_best = _run_lm_single(
            r0_bar,
            y_bar,
            y_norm,
            rx_bar,
            lx_bar,
            ry_bar,
            ly_bar,
            s_bar,
            max_iter=max_iter,
            n_quad=n_quad,
        )

        did_restart = False
        if res_best > restart_threshold:
            did_restart = True
            r_hat = r0_bar / max(float(np.linalg.norm(r0_bar)), EPS)
            r_alt0 = max(1.0, 1.35 * s_bar) * r_hat
            r_alt, res_alt, it_alt, conv_alt = _run_lm_single(
                r_alt0,
                y_bar,
                y_norm,
                rx_bar,
                lx_bar,
                ry_bar,
                ly_bar,
                s_bar,
                max_iter=max_iter,
                n_quad=n_quad,
            )
            if res_alt < res_best:
                r_best, res_best, it_best, conv_best = r_alt, res_alt, it_best + it_alt, conv_alt
            else:
                it_best = it_best + it_alt

            # Если невязка всё ещё высока (попали в локальный минимум от плохого r_dip), пробуем центр октанта
            if res_best > restart_threshold:
                r_mid0 = (np.array([1.0, 1.0, 1.0]) / _SQRT3) * max(1.0, 1.35 * s_bar)
                r_mid, res_mid, it_mid, conv_mid = _run_lm_single(
                    r_mid0,
                    y_bar,
                    y_norm,
                    rx_bar,
                    lx_bar,
                    ry_bar,
                    ly_bar,
                    s_bar,
                    max_iter=max_iter,
                    n_quad=n_quad,
                )
                if res_mid < res_best:
                    r_best, res_best, it_best, conv_best = (
                        r_mid,
                        res_mid,
                        it_best + it_mid,
                        conv_mid,
                    )
                else:
                    it_best = it_best + it_mid

        used_fb = False
        if apply_safeguard and dip_ok:
            u_corr_norm = float(np.linalg.norm(r_best - r_dip_bar))
            if (res_best >= res_dip) or (u_corr_norm > max_rel_corr):
                r_best = r_dip_bar
                res_best = res_dip
                used_fb = True

        pos_out[i] = r_ref * r_best
        conv_out[i] = conv_best
        iters_out[i] = it_best
        res_dip_out[i] = res_dip
        res_fin_out[i] = res_best
        valid_out[i] = bool(np.all(np.isfinite(pos_out[i])))
        fallback_out[i] = used_fb
        restarted_out[i] = did_restart

    if single_input:
        return ParametricSolution(
            position=pos_out[0],
            converged=conv_out[0],
            n_iters=iters_out[0],
            res_dipole=res_dip_out[0],
            res_final=res_fin_out[0],
            valid=valid_out[0],
            used_fallback=fallback_out[0],
            restarted=restarted_out[0],
        )

    return ParametricSolution(
        position=pos_out,
        converged=conv_out,
        n_iters=iters_out,
        res_dipole=res_dip_out,
        res_final=res_fin_out,
        valid=valid_out,
        used_fallback=fallback_out,
        restarted=restarted_out,
    )
