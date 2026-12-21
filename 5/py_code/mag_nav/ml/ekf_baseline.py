"""Каузальный фильтр Калмана с постоянной скоростью (CV-EKF) поверх r_dip(t).

Обязательный сглаживающий бейзлайн Фазы 1 для сравнения в шумном режиме (sigma = 1 нТл).
Параметры шума процесса (q_accel) и шума измерения (r_meas) настраиваются на val-сплите.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["CVEKFConfig", "run_causal_cv_ekf", "tune_cv_ekf_on_val"]


@dataclass(frozen=True)
class CVEKFConfig:
    """Параметры каузального 6-мерного фильтра постоянной скорости ``[x, y, z, vx, vy, vz]``."""

    dt: float = 1.0
    q_accel: float = 1e-4
    r_meas: float = 1e-4
    init_vel_var: float = 1e-2


def run_causal_cv_ekf(
    r_dip_seq: ArrayLike,
    valid_mask: ArrayLike,
    config: CVEKFConfig,
) -> NDArray[np.float64]:
    """Прогнать строго каузальный фильтр постоянной скорости по траектории ``r_dip(t)``.

    На шагах с ``valid_mask[t] == False`` выполняется только шаг предсказания (без
    обновления измерением), без заглядывания в будущее.
    """
    z_seq = np.asarray(r_dip_seq, dtype=np.float64).reshape(-1, 3)
    valid = np.asarray(valid_mask, dtype=bool).reshape(-1)
    t_len = z_seq.shape[0]
    if t_len == 0:
        return np.empty((0, 3), dtype=np.float64)

    dt = float(config.dt)
    F = np.eye(6, dtype=np.float64)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt

    H = np.zeros((3, 6), dtype=np.float64)
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    H[2, 2] = 1.0

    # Непрерывный шум ускорения -> дискретная матрица Q
    q = float(config.q_accel)
    q11 = 0.25 * (dt**4) * q
    q12 = 0.5 * (dt**3) * q
    q22 = (dt**2) * q
    Q = np.zeros((6, 6), dtype=np.float64)
    for ax in range(3):
        Q[ax, ax] = q11
        Q[ax, ax + 3] = q12
        Q[ax + 3, ax] = q12
        Q[ax + 3, ax + 3] = q22

    R = np.eye(3, dtype=np.float64) * float(config.r_meas)
    I6 = np.eye(6, dtype=np.float64)

    out = np.full((t_len, 3), np.nan, dtype=np.float64)
    initialized = False
    x = np.zeros(6, dtype=np.float64)
    P = np.eye(6, dtype=np.float64)

    for t in range(t_len):
        obs_ok = bool(valid[t]) and bool(np.all(np.isfinite(z_seq[t])))
        if not initialized:
            if obs_ok:
                x[:3] = z_seq[t]
                x[3:] = 0.0
                P = np.diag(
                    [
                        float(config.r_meas),
                        float(config.r_meas),
                        float(config.r_meas),
                        float(config.init_vel_var),
                        float(config.init_vel_var),
                        float(config.init_vel_var),
                    ]
                )
                initialized = True
                out[t] = x[:3]
            continue

        # Predict
        x = F @ x
        P = F @ P @ F.T + Q

        # Update (if valid observation)
        if obs_ok:
            y = z_seq[t] - x[:3]
            S = P[:3, :3] + R
            K = np.linalg.solve(S.T, P[:, :3].T).T
            x = x + K @ y
            I_KH = I6 - K @ H
            P = I_KH @ P @ I_KH.T + K @ R @ K.T

        out[t] = np.maximum(x[:3], 0.0)

    return out


def tune_cv_ekf_on_val(
    val_items: list[tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]],
    *,
    q_grid: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
    r_grid: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2),
) -> CVEKFConfig:
    """Подобрать ``(q_accel, r_meas)`` по минимальному RMS на val-сплите.

    ``val_items``: список кортежей ``(r_dip_seq, dip_valid_mask, r_true_seq)``.
    """
    best_cfg = CVEKFConfig()
    best_rms = float("inf")
    for q in q_grid:
        for r in r_grid:
            cfg = CVEKFConfig(q_accel=q, r_meas=r)
            sq_errs = []
            for r_dip, v_mask, r_true in val_items:
                est = run_causal_cv_ekf(r_dip, v_mask, cfg)
                ok = np.all(np.isfinite(est), axis=-1)
                if np.any(ok):
                    sq_errs.append(np.sum((est[ok] - r_true[ok]) ** 2, axis=-1))
            if not sq_errs:
                continue
            rms = float(np.sqrt(np.mean(np.concatenate(sq_errs))))
            if rms < best_rms:
                best_rms = rms
                best_cfg = cfg
    return best_cfg
