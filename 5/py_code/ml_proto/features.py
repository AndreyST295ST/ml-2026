"""Общие функции формирования признаков и инференса для моделей ``ml_proto``.

Используются как при генерации датасетов (``make_dataset.py``), так и при
оценке полётов и параметрических свипах (``eval_flight.py``), без дублирования
формул.
"""

from __future__ import annotations

from typing import Final

import numpy as np
from numpy.typing import NDArray

DEFAULT_SOLENOID_PARAMS: Final[dict[str, float | int]] = {
    "n_turns": 200,
    "current": 0.5,
    "radius": 0.04,
    "length": 0.08,
    "n_quad": 96,
}

FEATURE_NAMES: list[str] = [
    # инварианты, нормированные на S = |a|^2 + |b|^2 (не зависят от дальности)
    "A_S",
    "B_S",
    "C_S",
    "D_S",
    # амплитуда сигнала — несёт дальность и отношение сигнал/шум
    "log10_sqrtS",
    # компоненты a, b, нормированные на sqrt(S)
    "ax_n",
    "ay_n",
    "az_n",
    "bx_n",
    "by_n",
    "bz_n",
    # дипольная оценка
    "log10_r_dip",
    "u_dip",
    "v_dip",
    "w_dip",
    "x_dip",
    "y_dip",
    "z_dip",
]

BEACON_FEATURE_NAMES: list[str] = [
    "log10_n_turns",
    "log10_current",
    "log10_radius",
    "log10_length",
    "log10_b0",
]

MULTI_FEATURE_NAMES: list[str] = FEATURE_NAMES + BEACON_FEATURE_NAMES

N_SINGLE_FEATURES: Final[int] = len(FEATURE_NAMES)  # 18
N_MULTI_FEATURES: Final[int] = len(MULTI_FEATURE_NAMES)  # 23


def features_from_ab(
    a: NDArray[np.float64], b: NDArray[np.float64], b0: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Признаки по измеренным a/b. Та же функция используется на обучении и инференсе.

    Returns
    -------
    (X, p_dip, valid) : ``(n, 18)``, ``(n, 3)``, ``(n,)``
    """
    from mag_nav import solve_position

    sol = solve_position(a, b, b0)
    inv = sol.invariants
    s = inv.asq + inv.bsq
    r_dip = sol.r
    with np.errstate(divide="ignore", invalid="ignore"):
        sqrt_s = np.sqrt(s)
        X = np.column_stack(
            [
                inv.asq / s,
                inv.bsq / s,
                inv.ab / s,
                inv.denominator / s,
                np.log10(sqrt_s),
                a / sqrt_s[:, None],
                b / sqrt_s[:, None],
                np.log10(r_dip),
                sol.uvw,
                sol.points,
            ]
        )
    valid = sol.valid & np.isfinite(X).all(axis=1)
    return X, sol.points, valid


def beacon_feature_vector(source: object) -> NDArray[np.float64]:
    """Вектор из 5 логарифмических параметров маяка-соленоида (multi-beacon)."""
    n_turns = float(getattr(source, "n_turns"))
    current = float(getattr(source, "current"))
    radius = float(getattr(source, "radius"))
    length = float(getattr(source, "length"))
    b0 = float(getattr(source, "dipole_constant"))
    return np.array(
        [
            np.log10(n_turns),
            np.log10(current),
            np.log10(radius),
            np.log10(length),
            np.log10(b0),
        ],
        dtype=np.float64,
    )


def build_features(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    source: object,
    *,
    multi_beacon: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Сформировать матрицу признаков для single- или multi-beacon модели.

    Returns
    -------
    (X, p_dip, valid) : ``(n, 18 | 23)``, ``(n, 3)``, ``(n,)``
    """
    b0 = float(getattr(source, "dipole_constant"))
    X, p_dip, valid = features_from_ab(a, b, b0)
    if not multi_beacon:
        return X, p_dip, valid

    beacon_vec = beacon_feature_vector(source)
    beacon_block = np.tile(beacon_vec, (X.shape[0], 1))
    X_ext = np.hstack([X, beacon_block])
    valid_ext = valid & np.isfinite(X_ext).all(axis=1)
    return X_ext, p_dip, valid_ext


def apply_octant_reflection(p_dip: NDArray[np.float64]) -> NDArray[np.float64]:
    """Базовая постобработка без ML: отражение дипольной оценки в 1-й октант."""
    return np.abs(np.asarray(p_dip, dtype=np.float64))


def apply_ml_correction(
    p_dip: NDArray[np.float64], delta: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Применить безразмерную поправку модели: ``p = p_dip + r_dip * delta``."""
    p = np.asarray(p_dip, dtype=np.float64)
    d = np.asarray(delta, dtype=np.float64)
    r_dip = np.linalg.norm(p, axis=-1, keepdims=True)
    return p + r_dip * d
