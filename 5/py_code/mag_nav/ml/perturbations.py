"""Изолированные физические возмущения поля CrossedSolenoids для стресс-тестов Спринта 2.

Не модифицирует штатную физику в ``mag_nav.source`` и ``mag_nav.navigation``.
При нулевых возмущениях (``s_z=0``, ``delta_alpha=0``, ``k_ratio=1.0``) все функции
тождественно совпадают с базовой 2P-моделью ``crossed_solenoids_ab`` (< 1e-14).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..convention import as_points
from ..navigation.parametric_decoder import crossed_solenoids_ab

__all__ = [
    "field_sz_offset",
    "field_non_orthogonal",
    "field_coil_asymmetry_4p",
    "b0_theoretical_rel_error_pct",
]


def field_sz_offset(
    points: ArrayLike,
    b0: float,
    radius: float,
    length: float,
    s_z_m: float,
    *,
    n_quad: int = 16,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Поле сборки катушек, смещённой вдоль оси Z на ``s_z_m`` [м]:
    ``B_true(r) = B_ideal(r - (0, 0, s_z)^T)``.
    """
    pts = as_points(points)
    if s_z_m == 0.0:
        return crossed_solenoids_ab(pts, b0, radius, length, n_quad=n_quad)
    shifted = pts.copy()
    shifted[..., 2] = shifted[..., 2] - float(s_z_m)
    return crossed_solenoids_ab(shifted, b0, radius, length, n_quad=n_quad)


def field_non_orthogonal(
    points: ArrayLike,
    b0: float,
    radius: float,
    length: float,
    delta_alpha_deg: float,
    *,
    n_quad: int = 16,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Поле неортогональных катушек: катушка X вдоль +X, катушка Y повёрнута вокруг Z
    на угол ``delta_alpha_deg`` [град] от номинального 90°:
    ``b_true(r) = R_z(delta_alpha) @ B_sol_y(R_z(-delta_alpha) @ r)``.
    """
    pts = as_points(points)
    if delta_alpha_deg == 0.0:
        return crossed_solenoids_ab(pts, b0, radius, length, n_quad=n_quad)

    a_vec, _ = crossed_solenoids_ab(pts, b0, radius, length, n_quad=n_quad)

    ang = float(np.deg2rad(delta_alpha_deg))
    c, s = float(np.cos(ang)), float(np.sin(ang))
    # Матрица R_z(ang) для векторов-столбцов:
    # (R_z(-ang) @ r)^T = r^T @ R_z(ang); (R_z(+ang) @ b)^T = b^T @ R_z(ang)^T
    rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pts_rot = pts @ rz
    _, b_rot = crossed_solenoids_ab(pts_rot, b0, radius, length, n_quad=n_quad)
    b_vec = b_rot @ rz.T
    return a_vec, b_vec


def field_coil_asymmetry_4p(
    points: ArrayLike,
    b0: float,
    r_nom: float,
    l_nom: float,
    k_ratio: float,
    *,
    n_quad: int = 16,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Асимметрия радиусов вложенных катушек (выход за 2P в 4P):
    ``R_x = r_nom``, ``R_y = k_ratio * r_nom``, ``L_x = L_y = l_nom`` при строго
    одинаковой дипольной константе ``B0_x = B0_y = b0``.
    """
    if not (k_ratio > 0.0):
        raise ValueError(f"k_ratio должен быть > 0, получено {k_ratio}")
    pts = as_points(points)
    return crossed_solenoids_ab(
        pts,
        b0,
        float(r_nom),
        float(l_nom),
        r_y=float(k_ratio) * float(r_nom),
        l_y=float(l_nom),
        n_quad=n_quad,
    )


def b0_theoretical_rel_error_pct(delta_pct: ArrayLike) -> NDArray[np.float64]:
    """Теоретическая относительная ошибка масштаба диполя ``|(1 + delta)^(1/3) - 1| * 100%``."""
    d = np.asarray(delta_pct, dtype=np.float64) / 100.0
    return np.abs(np.cbrt(1.0 + d) - 1.0) * 100.0
