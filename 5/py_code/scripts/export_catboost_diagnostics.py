#!/usr/bin/env python3
"""Экспорт диагностических JSON-данных для слайда S3 (провал CatBoost).

Генерирует два JSON-файла для Typst/lilaq в ``presentation/data/``:
  1. ``s03_catboost_rl_map.json`` — 2D-карта деградации в пространстве геометрии
     маяка (R, L) при фиксированной дипольной константе B0 (изолирует чистую
     геометрию ближнего поля от SNR).
  2. ``s03_catboost_range_band.json`` — профиль ошибки по дальности |r| с
     медианой (p50) и коридором p10–p90 (fill-between) для диполя, CatBoost
     на обучающем маяке и CatBoost на новом маяке (фиксированное B0).

Пример запуска из корня проекта:
    uv run scripts/export_catboost_diagnostics.py --model ml_proto/results/sigma1nT
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_proto.eval_flight import (
    DIAGONAL_ANGLE_DEG,
    LoadedModel,
    build_trajectory,
    evaluate_flight,
    load_proto_model,
    make_solenoid,
)
from ml_proto.features import DEFAULT_SOLENOID_PARAMS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Экспорт диагностических JSON для слайда S3 (CatBoost: карта (R, L) + коридоры по дальности).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--model",
        required=True,
        help="Путь к .cbm или директории с model.cbm (например, ml_proto/results/sigma1nT).",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("presentation/data"),
        help="Директория для сохранения JSON-файлов презентации.",
    )
    ap.add_argument(
        "--sigma",
        type=float,
        default=0.0,
        help="СКО гауссова шума отсчётов, Тл (0.0 — чистая геометрия без эффекта сглаживания шума).",
    )
    ap.add_argument(
        "--baseline",
        choices=["octant", "dipole"],
        default="octant",
        help="Базовая физическая оценка для сравнения ('octant' или 'dipole').",
    )
    ap.add_argument("--seed", type=int, default=42, help="Базовый seed ГСЧ.")

    # Опорный (обучающий) маяк и фиксированное B0
    ref = ap.add_argument_group("Опорный (обучающий) маяк и фиксированное B0")
    ref.add_argument(
        "--train-radius",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["radius"]),
        help="Радиус обучающего маяка, м.",
    )
    ref.add_argument(
        "--train-length",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["length"]),
        help="Длина обучающего маяка, м.",
    )
    ref.add_argument(
        "--turns", type=int, default=int(DEFAULT_SOLENOID_PARAMS["n_turns"]), help="Число витков."
    )
    ref.add_argument(
        "--current",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["current"]),
        help="Ток опорного маяка, А (задаёт B0).",
    )

    # Параметры Графика 1: 2D-карта (R, L)
    g1 = ap.add_argument_group("График 1: 2D-карта (R, L) при фиксированном B0")
    g1.add_argument(
        "--r-grid-range",
        nargs=2,
        type=float,
        default=[0.02, 0.16],
        metavar=("R_MIN", "R_MAX"),
        help="Диапазон радиуса R, м.",
    )
    g1.add_argument(
        "--l-grid-range",
        nargs=2,
        type=float,
        default=[0.04, 0.24],
        metavar=("L_MIN", "L_MAX"),
        help="Диапазон длины L, м.",
    )
    g1.add_argument("--n-r", type=int, default=11, help="Число шагов по R.")
    g1.add_argument("--n-l", type=int, default=11, help="Число шагов по L.")
    g1.add_argument(
        "--map-r-min",
        type=float,
        default=0.20,
        help="Мин. дальность тестовой траектории для карты (R, L), м.",
    )
    g1.add_argument(
        "--map-r-max",
        type=float,
        default=1.00,
        help="Макс. дальность тестовой траектории для карты (R, L), м.",
    )
    g1.add_argument(
        "--map-n-points",
        type=int,
        default=90,
        help="Число точек траектории на каждую ячейку карты (R, L).",
    )
    g1.add_argument(
        "--contour-mm",
        type=float,
        default=1.0,
        help="Пороговая изолиния абсолютной ошибки CatBoost на карте (R, L), мм.",
    )

    # Параметры Графика 2: коридоры p10–p90 по дальности
    g2 = ap.add_argument_group("График 2: профиль ошибки по дальности (fill-between)")
    g2.add_argument("--range-min", type=float, default=0.20, help="Мин. дальность профиля, м.")
    g2.add_argument("--range-max", type=float, default=2.5, help="Макс. дальность профиля, м.")
    g2.add_argument(
        "--train-r-max",
        type=float,
        default=1.5,
        help="Верхняя граница обучающей дальности (вертикальная линия), м.",
    )
    g2.add_argument("--n-range-bins", type=int, default=15, help="Число бинов дальности.")
    g2.add_argument(
        "--n-rays",
        type=int,
        default=8,
        help="Число случайных реализаций/лучей для оценки p10/p50/p90.",
    )
    g2.add_argument("--ray-points", type=int, default=160, help="Число точек на каждом луче.")
    g2.add_argument(
        "--alt-radius",
        type=float,
        default=0.12,
        help="Радиус «нового маяка» для Графика 2, м (с фиксированным B0).",
    )
    g2.add_argument(
        "--alt-length", type=float, default=0.20, help="Длина «нового маяка» для Графика 2, м."
    )
    return ap


def _format_mm(val: float) -> str:
    if val >= 10.0:
        return f"{int(round(val))} мм"
    if val >= 1.0:
        return f"{val:g} мм"
    return f"{val:.1f} мм"


def compute_rl_map(
    loaded_model: LoadedModel,
    *,
    ref_b0: float,
    train_radius: float,
    train_length: float,
    turns: int,
    r_values: np.ndarray,
    l_values: np.ndarray,
    map_r_min: float,
    map_r_max: float,
    map_n_points: int,
    sigma: float,
    seed: int,
    baseline_kind: str,
    contour_mm: float = 1.0,
) -> dict:
    """Прогнать 2D-сетку (R, L) при фиксированном B0."""
    traj = build_trajectory(
        "radial",
        n_points=map_n_points,
        r_min=map_r_min,
        r_max=map_r_max,
        azimuth_deg=45.0,
        elevation_deg=DIAGONAL_ANGLE_DEG,
    )

    n_l, n_r = len(l_values), len(r_values)
    ratio_mat = np.full((n_l, n_r), np.nan, dtype=np.float64)
    log10_ratio_mat = np.full((n_l, n_r), np.nan, dtype=np.float64)
    ml_rms_mm = np.full((n_l, n_r), np.nan, dtype=np.float64)
    base_rms_mm = np.full((n_l, n_r), np.nan, dtype=np.float64)

    for iy, length in enumerate(l_values):
        for ix, radius in enumerate(r_values):
            src = make_solenoid(
                radius=float(radius),
                length=float(length),
                n_turns=turns,
                fixed_b0=ref_b0,
            )
            res = evaluate_flight(
                loaded_model,
                src,
                traj,
                sigma=sigma,
                seed=seed + iy * 31 + ix,
                baseline_kind=baseline_kind,
            )
            b_rms = float(res.baseline_stats.rms_m)
            m_rms = float(res.ml_stats.rms_m)
            if math.isfinite(b_rms) and b_rms > 0:
                base_rms_mm[iy, ix] = b_rms * 1e3
            if math.isfinite(m_rms) and m_rms > 0:
                ml_rms_mm[iy, ix] = m_rms * 1e3
            if math.isfinite(b_rms) and b_rms > 0 and math.isfinite(m_rms) and m_rms > 0:
                rat = m_rms / b_rms
                ratio_mat[iy, ix] = rat
                log10_ratio_mat[iy, ix] = math.log10(rat)

    # Оценка точно в обучающей точке (даже если она не попала в узел сетки)
    train_src = make_solenoid(
        radius=float(train_radius),
        length=float(train_length),
        n_turns=turns,
        fixed_b0=ref_b0,
    )
    train_res = evaluate_flight(
        loaded_model,
        train_src,
        traj,
        sigma=sigma,
        seed=seed + 9999,
        baseline_kind=baseline_kind,
    )
    train_ml_mm = float(train_res.ml_stats.rms_m) * 1e3
    train_base_mm = float(train_res.baseline_stats.rms_m) * 1e3

    # Логарифм абсолютной ошибки CatBoost и границы colorbar по целым декадам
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

    # NaN-ячейки подменяем на vmax (высокая ошибка), а не на 0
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
    worst_ratio = float(np.max(finite_ratio)) if finite_ratio.size else float("nan")
    best_ratio = float(np.min(finite_ratio)) if finite_ratio.size else float("nan")

    above_contour_pct = (
        float(100.0 * np.mean(finite_ml > contour_mm)) if finite_ml.size else float("nan")
    )

    return {
        "placeholder": False,
        "fix_b0": True,
        "ref_b0_T_m3": float(ref_b0),
        "sigma_T": float(sigma),
        "baseline_kind": baseline_kind,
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
        "train_point": {
            "r_mm": round(float(train_radius * 1e3), 2),
            "l_mm": round(float(train_length * 1e3), 2),
            "ml_rms_mm": round(train_ml_mm, 3),
            "base_rms_mm": round(train_base_mm, 3),
        },
        "summary": {
            "train_ml_rms_mm": round(train_ml_mm, 2),
            "min_ml_rms_mm": round(float(np.min(finite_ml)), 2) if finite_ml.size else float("nan"),
            "median_ml_rms_mm": round(float(np.median(finite_ml)), 2)
            if finite_ml.size
            else float("nan"),
            "max_ml_rms_mm": round(float(np.max(finite_ml)), 2) if finite_ml.size else float("nan"),
            "contour_mm": float(contour_mm),
            "above_contour_pct": round(above_contour_pct, 1),
            "degraded_pct": round(degraded_pct, 1),
            "worst_ratio": round(worst_ratio, 2),
            "best_ratio": round(best_ratio, 2),
            "n_cells": int(finite_ml.size),
        },
    }


def _collect_range_errors(
    loaded_model: LoadedModel,
    source,
    *,
    range_min: float,
    range_max: float,
    n_rays: int,
    ray_points: int,
    sigma: float,
    seed: int,
    baseline_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Собрать (r_m, err_base_mm, err_ml_mm) по набору лучей в 1-м октанте."""
    rng = np.random.default_rng(seed)
    all_r, all_base, all_ml = [], [], []
    for k in range(n_rays):
        az = float(rng.uniform(20.0, 70.0))
        el = float(rng.uniform(18.0, 55.0))
        traj = build_trajectory(
            "radial",
            n_points=ray_points,
            r_min=range_min,
            r_max=range_max,
            azimuth_deg=az,
            elevation_deg=el,
        )
        res = evaluate_flight(
            loaded_model,
            source,
            traj,
            sigma=sigma,
            seed=seed + 1000 + k * 17,
            baseline_kind=baseline_kind,
        )
        ok = (
            res.valid
            & np.isfinite(res.r_true)
            & np.isfinite(res.err_baseline)
            & np.isfinite(res.err_ml)
        )
        if np.any(ok):
            all_r.append(res.r_true[ok])
            all_base.append(res.err_baseline[ok] * 1e3)
            all_ml.append(res.err_ml[ok] * 1e3)
    return np.concatenate(all_r), np.concatenate(all_base), np.concatenate(all_ml)


def _bin_percentiles(
    r: np.ndarray, err_mm: np.ndarray, edges: np.ndarray
) -> dict[str, list[float]]:
    centers, p10, p50, p90 = [], [], [], []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        m = (r >= lo) & (r <= hi if i == len(edges) - 2 else r < hi)
        if np.count_nonzero(m) < 3:
            continue
        vals = np.maximum(err_mm[m], 1e-3)
        centers.append(round(0.5 * (lo + hi), 3))
        p10.append(round(float(np.percentile(vals, 10)), 3))
        p50.append(round(float(np.percentile(vals, 50)), 3))
        p90.append(round(float(np.percentile(vals, 90)), 3))
    return {"x": centers, "p10": p10, "p50": p50, "p90": p90}


def compute_range_bands(
    loaded_model: LoadedModel,
    *,
    ref_b0: float,
    train_radius: float,
    train_length: float,
    alt_radius: float,
    alt_length: float,
    turns: int,
    range_min: float,
    range_max: float,
    train_r_max: float,
    n_bins: int,
    n_rays: int,
    ray_points: int,
    sigma: float,
    seed: int,
    baseline_kind: str,
) -> dict:
    """Посчитать коридоры p10–p90 и медианы по дальности |r|."""
    src_train = make_solenoid(
        radius=train_radius, length=train_length, n_turns=turns, fixed_b0=ref_b0
    )
    src_alt = make_solenoid(radius=alt_radius, length=alt_length, n_turns=turns, fixed_b0=ref_b0)

    r_tr, base_tr, ml_tr = _collect_range_errors(
        loaded_model,
        src_train,
        range_min=range_min,
        range_max=range_max,
        n_rays=n_rays,
        ray_points=ray_points,
        sigma=sigma,
        seed=seed + 500,
        baseline_kind=baseline_kind,
    )
    r_alt, base_alt, ml_alt = _collect_range_errors(
        loaded_model,
        src_alt,
        range_min=range_min,
        range_max=range_max,
        n_rays=n_rays,
        ray_points=ray_points,
        sigma=sigma,
        seed=seed + 900,
        baseline_kind=baseline_kind,
    )

    edges = np.linspace(range_min, range_max, n_bins + 1)
    dip_band = _bin_percentiles(r_tr, base_tr, edges)
    tr_band = _bin_percentiles(r_tr, ml_tr, edges)
    alt_band = _bin_percentiles(r_alt, ml_alt, edges)

    # Сводные отношения медиан за границей обучения и на новом маяке
    far_mask = r_tr >= train_r_max
    far_ratio = (
        float(np.median(ml_tr[far_mask]) / max(np.median(base_tr[far_mask]), 1e-6))
        if np.any(far_mask)
        else float("nan")
    )
    alt_ratio = float(np.median(ml_alt) / max(np.median(base_alt), 1e-6))

    return {
        "placeholder": False,
        "fix_b0": True,
        "ref_b0_T_m3": float(ref_b0),
        "sigma_T": float(sigma),
        "train_r_max_m": float(train_r_max),
        "alt_beacon": {
            "radius_mm": round(alt_radius * 1e3, 1),
            "length_mm": round(alt_length * 1e3, 1),
        },
        "series": [
            {"key": "dipole", "label": "Диполь (база)", **dip_band},
            {"key": "ml_on", "label": "CatBoost (свой маяк)", **tr_band},
            {
                "key": "catboost_alt",
                "label": f"CatBoost (R={int(round(alt_radius * 1e3))} мм, B₀=const)",
                **alt_band,
            },
        ],
        "summary": {
            "median_ratio_far_train_beacon": round(far_ratio, 2),
            "median_ratio_alt_beacon": round(alt_ratio, 2),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    loaded_model = load_proto_model(args.model)

    base_source = make_solenoid(
        radius=args.train_radius,
        length=args.train_length,
        n_turns=args.turns,
        current=args.current,
    )
    ref_b0 = float(base_source.dipole_constant)
    print(
        f"Опорный маяк: R={args.train_radius * 1e3:.1f} мм, L={args.train_length * 1e3:.1f} мм, B0={ref_b0:.3e} Тл·м³ (зафиксировано)"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Расчёт 2D-карты (R, L): сетка {args.n_r}×{args.n_l}...")
    r_vals = np.linspace(args.r_grid_range[0], args.r_grid_range[1], args.n_r)
    l_vals = np.linspace(args.l_grid_range[0], args.l_grid_range[1], args.n_l)
    rl_map = compute_rl_map(
        loaded_model,
        ref_b0=ref_b0,
        train_radius=args.train_radius,
        train_length=args.train_length,
        turns=args.turns,
        r_values=r_vals,
        l_values=l_vals,
        map_r_min=args.map_r_min,
        map_r_max=args.map_r_max,
        map_n_points=args.map_n_points,
        sigma=args.sigma,
        seed=args.seed,
        baseline_kind=args.baseline,
        contour_mm=args.contour_mm,
    )
    p1 = args.out_dir / "s03_catboost_rl_map.json"
    p1.write_text(json.dumps(rl_map, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  -> {p1}: RMS CatBoost от {rl_map['summary']['min_ml_rms_mm']} до "
        f"{rl_map['summary']['max_ml_rms_mm']} мм (в обуч. точке {rl_map['summary']['train_ml_rms_mm']} мм; "
        f">{rl_map['summary']['contour_mm']} мм в {rl_map['summary']['above_contour_pct']}% ячеек)"
    )

    print(
        f"[2/2] Расчёт коридоров p10–p90 по дальности [{args.range_min}, {args.range_max}] м ({args.n_rays} лучей)..."
    )
    bands = compute_range_bands(
        loaded_model,
        ref_b0=ref_b0,
        train_radius=args.train_radius,
        train_length=args.train_length,
        alt_radius=args.alt_radius,
        alt_length=args.alt_length,
        turns=args.turns,
        range_min=args.range_min,
        range_max=args.range_max,
        train_r_max=args.train_r_max,
        n_bins=args.n_range_bins,
        n_rays=args.n_rays,
        ray_points=args.ray_points,
        sigma=args.sigma,
        seed=args.seed,
        baseline_kind=args.baseline,
    )
    p2 = args.out_dir / "s03_catboost_range_band.json"
    p2.write_text(json.dumps(bands, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  -> {p2}: медиана за границей обучения {bands['summary']['median_ratio_far_train_beacon']}× диполя, "
        f"на новом маяке {bands['summary']['median_ratio_alt_beacon']}× диполя"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
