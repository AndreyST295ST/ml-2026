"""Строго инвариантный пайплайн 21 безразмерного признака для калибратора CrossedSolenoids.

Единая чистая функция ``extract_frame_features(a, b, b0, r0)``, общая для train и serve.
Не использует никаких скрытых параметров маяка (``source_*``, ``src_s``), истинных
координат (``true_*``) или размерных величин (``dip_r``).
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..convention import EPS, as_points
from ..navigation.parametric_decoder import crossed_solenoids_ab, field_radius_eff
from ..navigation.position import solve_position

__all__ = [
    "FEATURE_WHITELIST",
    "N_FEATURES",
    "compute_session_r0",
    "extract_frame_features",
]

FEATURE_WHITELIST: Final[tuple[str, ...]] = (
    # 1. Нормированные векторы поля (6)
    "a_hat_x",
    "a_hat_y",
    "a_hat_z",
    "b_hat_x",
    "b_hat_y",
    "b_hat_z",
    # 2. Безразмерная лог-дальность относительно замороженного r0 (1)
    "log_r_eff_over_r0",
    # 3. Инварианты пары векторов (3)
    "ab_dot",
    "a_minus_b_norm",
    "ab_cross_norm",
    # 4. Валидность и направление дипольного решателя (5)
    "dip_valid",
    "dip_dir_x",
    "dip_dir_y",
    "dip_dir_z",
    "log_r_dip_over_r_eff",
    # 5. Нормированная 6D дипольная невязка поля (6)
    "e_dip_ax",
    "e_dip_ay",
    "e_dip_az",
    "e_dip_bx",
    "e_dip_by",
    "e_dip_bz",
)

N_FEATURES: Final[int] = len(FEATURE_WHITELIST)
assert N_FEATURES == 21


def compute_session_r0(
    a_seq: ArrayLike,
    b_seq: ArrayLike,
    b0: float,
    *,
    init_window: int = 16,
    r_floor: float = 1e-3,
) -> float:
    """Вычислить замороженный сессионный масштаб ``r0 = max(median(r_eff[:T_init]), r_floor)``."""
    a_2d = as_points(a_seq).reshape(-1, 3)
    b_2d = as_points(b_seq).reshape(-1, 3)
    if a_2d.shape[0] == 0:
        raise ValueError("Пустая последовательность кадров для вычисления r0")
    t_init = min(a_2d.shape[0], max(1, int(init_window)))
    r_eff = field_radius_eff(a_2d[:t_init], b_2d[:t_init], float(b0))
    finite = r_eff[np.isfinite(r_eff)]
    if finite.size == 0:
        return float(r_floor)
    return float(max(float(np.median(finite)), float(r_floor)))


def extract_frame_features(
    a: ArrayLike,
    b: ArrayLike,
    b0: float,
    r0: float,
) -> NDArray[np.float64]:
    """Извлечь строго 21 безразмерный признак на каждый кадр.

    Parameters
    ----------
    a, b : (3,) or (T, 3)
        Векторы первой гармоники (поля катушек X и Y), Тл.
    b0 : float
        Используемая паспортная дипольная константа маяка, Тл*м^3.
    r0 : float
        Замороженный масштаб сессии, м (``> 0``).

    Returns
    -------
    features : (21,) или (T, 21), float64
        Безразмерный вектор признаков, строго инвариантный к масштабированию
        ``(r, R, L, B0) -> (lam*r, lam*R, lam*L, lam^3*B0)`` и к ошибке ``B0``.
    """
    if not (b0 > 0.0) or not (r0 > 0.0):
        raise ValueError(f"b0 и r0 должны быть > 0, получено b0={b0}, r0={r0}")

    a_arr = as_points(a)
    b_arr = as_points(b)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Формы a и b не совпадают: {a_arr.shape} vs {b_arr.shape}")

    single = a_arr.ndim == 1
    a_2d = a_arr.reshape(-1, 3)
    b_2d = b_arr.reshape(-1, 3)
    t_len = a_2d.shape[0]

    # 1. Нормированные векторы поля
    s_norm = np.sqrt(np.sum(a_2d * a_2d, axis=-1) + np.sum(b_2d * b_2d, axis=-1)) + EPS
    a_hat = a_2d / s_norm[:, None]
    b_hat = b_2d / s_norm[:, None]

    # 2. Лог-отношение всегда-валидного полевого радиуса к r0
    r_eff = field_radius_eff(a_2d, b_2d, float(b0))
    log_r_eff_r0 = np.log(np.maximum(r_eff, EPS) / float(r0))

    # 3. Инварианты пары нормированных векторов
    ab_dot = np.sum(a_hat * b_hat, axis=-1)
    a_minus_b = np.linalg.norm(a_hat, axis=-1) - np.linalg.norm(b_hat, axis=-1)
    ab_cross = np.linalg.norm(np.cross(a_hat, b_hat), axis=-1)

    # 4. Дипольное решение (валидность, единичное направление, log(r_dip / r_eff))
    dip_sol = solve_position(a_2d, b_2d, float(b0), quadrant_policy="relaxed")
    dip_valid = (
        dip_sol.valid
        & np.all(np.isfinite(dip_sol.points), axis=-1)
        & np.all(dip_sol.points >= -1e-9, axis=-1)
    )
    v_t = dip_valid.astype(np.float64)

    dip_dir = np.zeros((t_len, 3), dtype=np.float64)
    log_r_dip_eff = np.zeros(t_len, dtype=np.float64)
    e_dip = np.zeros((t_len, 6), dtype=np.float64)

    if np.any(dip_valid):
        pts_v = np.maximum(dip_sol.points[dip_valid], 0.0)
        r_dip_v = np.linalg.norm(pts_v, axis=-1)
        good_r = r_dip_v > EPS
        idx_valid = np.flatnonzero(dip_valid)
        if np.any(good_r):
            idx_good = idx_valid[good_r]
            pts_g = pts_v[good_r]
            r_g = r_dip_v[good_r]
            dip_dir[idx_good] = pts_g / r_g[:, None]
            log_r_dip_eff[idx_good] = np.log(r_g / np.maximum(r_eff[idx_good], EPS))

            # 5. Нормированная 6D дипольная невязка поля
            a_d, b_d = crossed_solenoids_ab(pts_g, float(b0), 0.0, 0.0)
            diff_6 = np.concatenate([a_2d[idx_good] - a_d, b_2d[idx_good] - b_d], axis=-1)
            e_dip[idx_good] = diff_6 / s_norm[idx_good, None]
        if np.any(~good_r):
            v_t[idx_valid[~good_r]] = 0.0

    feats = np.column_stack(
        [
            a_hat,                   # 0..2
            b_hat,                   # 3..5
            log_r_eff_r0[:, None],   # 6
            ab_dot[:, None],         # 7
            a_minus_b[:, None],      # 8
            ab_cross[:, None],       # 9
            v_t[:, None],            # 10
            dip_dir,                 # 11..13
            log_r_dip_eff[:, None],  # 14
            e_dip,                   # 15..20
        ]
    )
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    if single:
        return feats[0]
    return feats
