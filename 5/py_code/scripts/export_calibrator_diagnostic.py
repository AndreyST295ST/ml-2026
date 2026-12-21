#!/usr/bin/env python3
"""Экспорт детерминированной 2D-карты ошибки калибратора в пространстве (R, L) при B0 = const.

Выходной JSON полностью совместим по схеме с ``s03_catboost_rl_map.json`` из
``scripts/export_catboost_diagnostics.py`` (для рендера тем же шаблоном Typst/lilaq).

Протокол для каждой ячейки (R, L):
  1. Калибровка: используется ОДНА И ТА ЖЕ детерминированная безразмерная
     ``rich``-траектория (96 кадров, rho in [1.08, 4.2]), масштабируемая на
     радиус описанной сферы ``s = hypot(L/2, R)`` текущей ячейки. Это убирает
     случайный разброс от выбора траектории между соседними ячейками.
  2. Рабочий режим: с полученной калибровкой ``cal`` выполняется ``correct(...)``
     на диагональном луче в 1-м октанте (как в карте CatBoost) с гарантией
     ``r_min = max(map_r_min, 1.05 * s)``.

Примечание: карта CatBoost строилась для модели ``Solenoid``, а калибратор
обучен на ``CrossedSolenoids`` (две ортогональные катушки cos/sin).

Пример запуска из корня проекта:
    uv run scripts/export_calibrator_diagnostic.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mag_nav.ml.calibrator import calibrate, correct, load_calibrator_checkpoint
from mag_nav.navigation.parametric_decoder import crossed_solenoids_ab
from mag_nav.navigation.position import solve_position
from mag_nav.sim.trajectory import radial_rays

DIAGONAL_ANGLE_DEG = float(np.degrees(np.arcsin(1.0 / np.sqrt(3.0))))


def _format_mm(val: float) -> str:
    if val >= 10.0:
        return f"{int(round(val))} мм"
    if val >= 1.0:
        return f"{val:g} мм"
    return f"{val:.1f} мм"


def _make_unit_rich_trajectory(t_len: int = 96) -> np.ndarray:
    """Единая детерминированная безразмерная rich-траектория (s = 1.0) в 1-м октанте.

    Покрывает rho in [1.08, 4.2] с плавным обходом углов theta, phi,
    аналогично демо-траектории из collect_viz_sprint1.py.
    """
    t = np.linspace(0.0, 1.0, t_len)
    rho = 4.0 - 2.85 * np.sin(0.85 * np.pi * t) + 0.20 * np.cos(2.0 * np.pi * t)
    rho = np.clip(rho, 1.08, 4.20)
    theta = np.deg2rad(18.0 + 58.0 * t + 8.0 * np.sin(2.5 * np.pi * t))
    phi = np.deg2rad(15.0 + 62.0 * (1.0 - 0.5 * t) + 12.0 * np.cos(2.0 * np.pi * t))
    x = rho * np.sin(theta) * np.cos(phi)
    y = rho * np.sin(theta) * np.sin(phi)
    z = rho * np.cos(theta)
    return np.column_stack([x, y, z])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Экспорт детерминированной 2D-карты (R, L) для калибратора CrossedSolenoids при B0 = const.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "artifacts_phase1" / "models" / "calibrator_by_beacon.pt",
        help="Путь к чекпоинту калибратора (.pt).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "presentation" / "data" / "s07_calibrator_rl_map.json",
        help="Путь к выходному JSON-файлу.",
    )
    ap.add_argument(
        "--ref-b0",
        type=float,
        default=1.0e-7,
        help="Фиксированная дипольная константа B0, Тл·м³ (для сопоставимости с картой CatBoost).",
    )
    ap.add_argument(
        "--sigma",
        type=float,
        default=0.0,
        help="СКО аддитивного гауссова шума поля, Тл (0.0 — чистая геометрия, как на карте CatBoost; 1e-9 — 1 нТл).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20260401,
        help="Базовый seed ГСЧ (используется только при sigma > 0).",
    )
    ap.add_argument(
        "--n-quad", type=int, default=16, help="Число узлов квадратуры Гаусса–Лежандра."
    )
    ap.add_argument("--init-window", type=int, default=16, help="Окно заморозки r0.")
    ap.add_argument(
        "--cal-points",
        type=int,
        default=96,
        help="Число кадров единой калибровочной rich-траектории.",
    )

    ap.add_argument(
        "--r-grid-range",
        nargs=2,
        type=float,
        default=[0.02, 0.16],
        metavar=("R_MIN", "R_MAX"),
        help="Диапазон радиуса R, м.",
    )
    ap.add_argument(
        "--l-grid-range",
        nargs=2,
        type=float,
        default=[0.04, 0.24],
        metavar=("L_MIN", "L_MAX"),
        help="Диапазон длины L, м.",
    )
    ap.add_argument("--n-r", type=int, default=11, help="Число шагов по R.")
    ap.add_argument("--n-l", type=int, default=11, help="Число шагов по L.")
    ap.add_argument(
        "--map-r-min",
        type=float,
        default=0.20,
        help="Базовая мин. дальность тестового луча, м (автоматически зажимается снизу к 1.05 * s).",
    )
    ap.add_argument(
        "--map-r-max", type=float, default=1.00, help="Макс. дальность тестового луча, м."
    )
    ap.add_argument("--map-n-points", type=int, default=90, help="Число точек на тестовом луче.")
    ap.add_argument("--contour-mm", type=float, default=1.0, help="Пороговая изолиния ошибки, мм.")
    return ap


def compute_calibrator_rl_map(
    model,
    *,
    checkpoint_name: str,
    ref_b0: float,
    r_values: np.ndarray,
    l_values: np.ndarray,
    map_r_min: float,
    map_r_max: float,
    map_n_points: int,
    sigma: float,
    seed: int,
    n_quad: int,
    init_window: int,
    cal_points: int = 96,
    contour_mm: float = 1.0,
) -> dict:
    """Прогнать 2D-сетку (R, L) при фиксированном B0 с единой детерминированной rich-траекторией."""
    n_l, n_r = len(l_values), len(r_values)
    ratio_mat = np.full((n_l, n_r), np.nan, dtype=np.float64)
    log10_ratio_mat = np.full((n_l, n_r), np.nan, dtype=np.float64)
    ml_rms_mm = np.full((n_l, n_r), np.nan, dtype=np.float64)
    base_rms_mm = np.full((n_l, n_r), np.nan, dtype=np.float64)

    # Единая безразмерная калибровочная траектория для всех маяков сетки
    unit_cal_pts = _make_unit_rich_trajectory(t_len=cal_points)

    # Единая реализация стандартного шума (при sigma > 0), чтобы не вносить межъячеечную рябь
    noise_rng = np.random.default_rng(seed)
    z_cal_a = noise_rng.standard_normal(unit_cal_pts.shape)
    z_cal_b = noise_rng.standard_normal(unit_cal_pts.shape)
    z_ev_a = noise_rng.standard_normal((int(map_n_points), 3))
    z_ev_b = noise_rng.standard_normal((int(map_n_points), 3))

    for iy, length in enumerate(l_values):
        for ix, radius in enumerate(r_values):
            r_m = float(radius)
            l_m = float(length)
            s_m = float(np.hypot(0.5 * l_m, r_m))

            # 1. Фаза калибровки: масштабируем единую rich-траекторию на s_m (rho >= 1.08)
            pts_cal = unit_cal_pts * s_m
            a_cal, b_cal = crossed_solenoids_ab(pts_cal, ref_b0, r_m, l_m, n_quad=n_quad)
            if sigma > 0.0:
                a_cal = a_cal + sigma * z_cal_a
                b_cal = b_cal + sigma * z_cal_b
            cal = calibrate(model, a_cal, b_cal, ref_b0, init_window=init_window)

            # 2. Рабочий режим: равномерный диагональный луч с гарантией rho >= 1.05
            r_lo = max(float(map_r_min), 1.05 * s_m)
            if r_lo >= map_r_max:
                raise ValueError(
                    f"Ячейка (R={r_m * 1e3:.1f} мм, L={l_m * 1e3:.1f} мм): 1.05*s={r_lo:.3f} м >= map_r_max={map_r_max:.3f} м"
                )
            radii = np.linspace(r_lo, float(map_r_max), int(map_n_points))
            pts_eval = radial_rays(
                1,
                radii,
                elevation_deg=DIAGONAL_ANGLE_DEG,
                azimuth_span_deg=0.0,
                azimuth_start_deg=45.0,
            )
            a_ev, b_ev = crossed_solenoids_ab(pts_eval, ref_b0, r_m, l_m, n_quad=n_quad)
            if sigma > 0.0:
                a_ev = a_ev + sigma * z_ev_a
                b_ev = b_ev + sigma * z_ev_b

            # База (диполь)
            dip = solve_position(a_ev, b_ev, ref_b0, quadrant_policy="relaxed")
            dip_ok = (
                dip.valid
                & np.all(np.isfinite(dip.points), axis=-1)
                & np.all(dip.points >= -1e-9, axis=-1)
            )
            if np.any(dip_ok):
                b_err = np.linalg.norm(dip.points[dip_ok] - pts_eval[dip_ok], axis=-1)
                base_rms_mm[iy, ix] = float(np.sqrt(np.mean(b_err**2)) * 1e3)

            # Калибратор + LM-декодер
            sol_ml = correct(a_ev, b_ev, cal, ref_b0, n_quad=n_quad)
            ml_ok = sol_ml.valid & np.all(np.isfinite(sol_ml.position), axis=-1)
            if np.any(ml_ok):
                m_err = np.linalg.norm(sol_ml.position[ml_ok] - pts_eval[ml_ok], axis=-1)
                ml_rms_mm[iy, ix] = float(np.sqrt(np.mean(m_err**2)) * 1e3)

            b_val = base_rms_mm[iy, ix]
            m_val = ml_rms_mm[iy, ix]
            if math.isfinite(b_val) and b_val > 0 and math.isfinite(m_val) and m_val > 0:
                rat = m_val / b_val
                ratio_mat[iy, ix] = rat
                log10_ratio_mat[iy, ix] = math.log10(rat)

    # Логарифм абсолютной ошибки и шкала colorbar (идентично export_catboost_diagnostics.py)
    log10_ml_mat = np.where(
        np.isfinite(ml_rms_mm),
        np.log10(np.maximum(ml_rms_mm, 1e-3)),
        np.nan,
    )
    finite_ml = ml_rms_mm[np.isfinite(ml_rms_mm)]
    finite_log10_ml = log10_ml_mat[np.isfinite(log10_ml_mat)]

    if finite_log10_ml.size:
        vmin_log10 = float(math.floor(float(np.min(finite_log10_ml))))
        vmax_log10 = float(math.ceil(float(np.max(finite_log10_ml))))
        if vmax_log10 <= vmin_log10:
            vmax_log10 = vmin_log10 + 1.0
    else:
        vmin_log10, vmax_log10 = -1.0, 1.0

    ticks = []
    lo_exp, hi_exp = int(vmin_log10), int(vmax_log10)
    for exp in range(lo_exp, hi_exp + 1):
        ticks.append({"val": float(exp), "label": _format_mm(10.0**exp)})
        if hi_exp - lo_exp == 1 and exp == lo_exp:
            mid_val = 3.0 * (10.0**exp)
            ticks.append({"val": round(math.log10(mid_val), 4), "label": _format_mm(mid_val)})
    ticks.sort(key=lambda t: t["val"])

    log10_ml_safe = np.where(
        np.isfinite(log10_ml_mat),
        np.clip(log10_ml_mat, vmin_log10, vmax_log10),
        vmax_log10,
    )
    ml_safe = np.where(np.isfinite(ml_rms_mm), ml_rms_mm, 10.0**vmax_log10)
    base_safe = np.where(np.isfinite(base_rms_mm), base_rms_mm, 0.0)
    log10_ratio_safe = np.where(
        np.isfinite(log10_ratio_mat), np.clip(log10_ratio_mat, -1.2, 1.2), 0.0
    )
    ratio_safe = np.where(np.isfinite(ratio_mat), ratio_mat, 1.0)

    finite_ratio = ratio_mat[np.isfinite(ratio_mat)]
    degraded_pct = float(100.0 * np.mean(finite_ratio > 1.0)) if finite_ratio.size else float("nan")
    above_contour_pct = (
        float(100.0 * np.mean(finite_ml > contour_mm)) if finite_ml.size else float("nan")
    )

    return {
        "placeholder": False,
        "source_model": "CrossedSolenoids",
        "note": "Детерминированная калибровка на единой безразмерной rich-траектории (rho in [1.08, 4.2]), оценка на диагональном луче с r_min = max(map_r_min, 1.05*s). В карте CatBoost использовалась модель Solenoid.",
        "checkpoint": checkpoint_name,
        "calibration_regime": "deterministic_rich",
        "min_rho_enforced": 1.05,
        "fix_b0": True,
        "ref_b0_T_m3": float(ref_b0),
        "sigma_T": float(sigma),
        "r_mm": [round(float(v * 1e3), 2) for v in r_values],
        "l_mm": [round(float(v * 1e3), 2) for v in l_values],
        "ml_rms_mm": [[round(float(x), 3) for x in row] for row in ml_safe],
        "base_rms_mm": [[round(float(x), 3) for x in row] for row in base_safe],
        "log10_ml_rms_mm": [[round(float(x), 4) for x in row] for row in log10_ml_safe],
        "log10_ratio": [[round(float(x), 4) for x in row] for row in log10_ratio_safe],
        "ratio": [[round(float(x), 3) for x in row] for row in ratio_safe],
        "colorbar": {
            "vmin_log10": vmin_log10,
            "vmax_log10": vmax_log10,
            "ticks": ticks,
        },
        "contour": {
            "mm": float(contour_mm),
            "log10_mm": round(math.log10(max(contour_mm, 1e-3)), 4),
            "label": _format_mm(contour_mm),
        },
        "summary": {
            "min_ml_rms_mm": round(float(np.min(finite_ml)), 3) if finite_ml.size else float("nan"),
            "median_ml_rms_mm": round(float(np.median(finite_ml)), 3)
            if finite_ml.size
            else float("nan"),
            "max_ml_rms_mm": round(float(np.max(finite_ml)), 3) if finite_ml.size else float("nan"),
            "contour_mm": float(contour_mm),
            "above_contour_pct": round(above_contour_pct, 1),
            "degraded_pct": round(degraded_pct, 1),
            "worst_ratio": round(float(np.max(finite_ratio)), 3)
            if finite_ratio.size
            else float("nan"),
            "best_ratio": round(float(np.min(finite_ratio)), 3)
            if finite_ratio.size
            else float("nan"),
            "n_cells": int(finite_ml.size),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t0 = time.perf_counter()

    model, _ = load_calibrator_checkpoint(args.checkpoint, device="cpu")
    r_vals = np.linspace(args.r_grid_range[0], args.r_grid_range[1], args.n_r)
    l_vals = np.linspace(args.l_grid_range[0], args.l_grid_range[1], args.n_l)

    print(
        f"Расчёт детерминированной 2D-карты калибратора ({args.n_r}×{args.n_l}) "
        f"при B0={args.ref_b0:.3e} Тл·м³, sigma={args.sigma:.1e} Тл..."
    )
    payload = compute_calibrator_rl_map(
        model,
        checkpoint_name=args.checkpoint.name,
        ref_b0=args.ref_b0,
        r_values=r_vals,
        l_values=l_vals,
        map_r_min=args.map_r_min,
        map_r_max=args.map_r_max,
        map_n_points=args.map_n_points,
        sigma=args.sigma,
        seed=args.seed,
        n_quad=args.n_quad,
        init_window=args.init_window,
        cal_points=args.cal_points,
        contour_mm=args.contour_mm,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    s = payload["summary"]
    print(
        f"Готово за {time.perf_counter() - t0:.1f} с -> {args.out}\n"
        f"  RMS калибратора: min={s['min_ml_rms_mm']} мм, med={s['median_ml_rms_mm']} мм, "
        f"max={s['max_ml_rms_mm']} мм (>{s['contour_mm']} мм в {s['above_contour_pct']}% ячеек)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
