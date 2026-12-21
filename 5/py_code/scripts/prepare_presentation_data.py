#!/usr/bin/env python3
"""Подготовка плоских JSON-данных для графиков lilaq в презентации.

Строгая изоляция: НЕ импортирует ``torch`` и ``mag_nav`` — использует только
стандартную библиотеку Python (json, csv, math, random, pathlib).
Ограничение объёма: <= 2000 точек суммарно на один рисунок (детерминированное
прореживание с сохранением экстремумов, seed=20260401).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "presentation" / "data"
MAX_POINTS_PER_FIGURE = 2000

LABEL_RU = {
    "Dipole": "Диполь",
    "ML Online": "ML онлайн",
    "ML Offline": "ML офлайн",
    "Causal EKF": "Фильтр Калмана (EKF)",
    "Oracle LM": "Эталон (точные R, L)",
    "Oracle 2P": "Эталон (точные R, L)",
    "Oracle (точные R, L)": "Эталон (точные R, L)",
    "ML Calibrated": "ML-калибратор",
    "ML Online (дальняя зона [5, 15])": "ML онлайн (дальняя зона)",
    "Искажённые 1.5x (R, L)": "Искажённая геометрия 1.5×",
    "train_nll": "Обучение (NLL)",
    "val_nll": "Валидация (NLL)",
    "Гейт g_p1": "Доверие по октуполю (w₁)",
    "Гейт g_dp2": "Доверие по 5-му порядку (w₂)",
    "Уверенность conf": "Общая уверенность",
    "rich": "Богатая",
    "straight": "Прямая",
    "local_short": "Ближняя короткая",
    "far_only": "Дальняя зона",
    "near_axis": "Около оси",
    "Теория |(1 + delta)^(1/3) - 1|": "Теория |(1 + δ)^(1/3) − 1|",
}

def _tr_label(s: str) -> str:
    return LABEL_RU.get(s, s)

DEFAULT_SEED = 20260401


def _decimate_xy(
    x: list[float],
    ys: list[list[float]],
    max_pts: int,
    seed: int,
) -> tuple[list[float], list[list[float]], dict[str, Any]]:
    """Детерминированное прореживание с сохранением краёв и экстремумов."""
    n = len(x)
    if n <= max_pts or max_pts < 4:
        return x, ys, {"method": "none", "seed": seed, "n_before": n, "n_after": n}

    keep: set[int] = {0, n - 1}
    for y in ys:
        if len(y) == n and n > 0:
            keep.add(max(range(n), key=lambda i: y[i]))
            keep.add(min(range(n), key=lambda i: y[i]))

    # Равномерная сетка + детерминированный добор
    step = (n - 1) / max(max_pts - 1, 1)
    for k in range(max_pts):
        keep.add(min(n - 1, int(round(k * step))))

    if len(keep) > max_pts:
        rng = random.Random(seed)
        must = {0, n - 1}
        rest = sorted(keep - must)
        rng.shuffle(rest)
        keep = must | set(rest[: max_pts - len(must)])

    idx = sorted(keep)
    x_out = [x[i] for i in idx]
    ys_out = [[y[i] for i in idx] for y in ys]
    return x_out, ys_out, {
        "method": "uniform_with_extrema",
        "seed": seed,
        "n_before": n,
        "n_after": len(idx),
    }


def _placeholder_fig(
    figure_id: str,
    source_rel: str,
    xlabel: str,
    ylabel: str,
    *,
    xscale: str = "linear",
    yscale: str = "linear",
    series_defs: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    sdefs = series_defs or [("dipole", "Диполь"), ("ml_online", "ML онлайн")]
    x = [1.0, 2.0, 3.0]
    series = [
        {"key": k, "label": lbl, "y": [1.0, 1.0, 1.0], "y_hi": None}
        for k, lbl in sdefs
    ]
    return {
        "figure_id": figure_id,
        "source": source_rel,
        "is_placeholder": True,
        "x": x,
        "xlabel": xlabel,
        "xscale": xscale,
        "ylabel": ylabel,
        "yscale": yscale,
        "series": series,
        "decimation": {"method": "placeholder", "seed": DEFAULT_SEED, "n_before": 0, "n_after": 3},
    }


def _convert_sprint_line(
    spec_path: Path,
    figure_id: str,
    *,
    only_keys: set[str] | None = None,
    max_total_points: int = MAX_POINTS_PER_FIGURE,
) -> tuple[dict[str, Any], str]:
    if not spec_path.exists():
        return (
            _placeholder_fig(
                figure_id,
                str(spec_path.relative_to(REPO_ROOT)),
                "x",
                "y",
            ),
            "missing_source",
        )

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    raw_series = spec.get("series", [])
    if only_keys is not None:
        raw_series = [s for s in raw_series if s.get("color_group") in only_keys]

    if not raw_series:
        return (
            _placeholder_fig(figure_id, str(spec_path.relative_to(REPO_ROOT)), "x", "y"),
            "empty_series",
        )

    n_ser = max(len(raw_series), 1)
    budget_per_series = max(10, max_total_points // n_ser)

    axes = spec.get("axes", {})
    x_cfg = axes.get("x", {})
    y_cfg = axes.get("y", {})
    xlabel = f"{x_cfg.get('label', '')}" + (f", {x_cfg['unit']}" if x_cfg.get("unit") else "")
    ylabel = f"{y_cfg.get('label', '')}" + (f", {y_cfg['unit']}" if y_cfg.get("unit") else "")

    xscale = x_cfg.get("scale", "linear")
    yscale = y_cfg.get("scale", "linear")
    plot_type = spec.get("plot_type", "line")

    # Категориальные графики (например, bar_error с полем categories вместо x)
    categories = raw_series[0].get("categories")
    if not raw_series[0].get("x") and categories:
        cats = [_tr_label(str(c)) for c in categories]
        x_out = [float(i) for i in range(len(cats))]
        out_series = []
        for s in raw_series:
            sy = [float(v) if math.isfinite(float(v)) else 0.0 for v in s.get("y", [])]
            out_series.append(
                {
                    "key": s.get("color_group", "other"),
                    "label": _tr_label(s.get("name", "")),
                    "y": sy,
                    "y_hi": None,
                }
            )
        return (
            {
                "figure_id": figure_id,
                "source": str(spec_path.relative_to(REPO_ROOT)),
                "is_placeholder": False,
                "plot_type": plot_type,
                "categories": cats,
                "x": x_out,
                "xlabel": xlabel,
                "xscale": "linear",
                "ylabel": ylabel,
                "yscale": yscale,
                "series": out_series,
                "decimation": {"method": "none", "seed": DEFAULT_SEED, "n_before": len(cats), "n_after": len(cats)},
            },
            "ok",
        )

    def _clean_series(s: dict[str, Any]) -> tuple[list[float], list[float], list[float] | None]:
        sx_raw = s.get("x", [])
        sy_raw = s.get("y", [])
        hi_raw = s.get("y_p95")
        sx_c, sy_c, hi_c = [], [], ([] if hi_raw is not None else None)
        for i, (xv, yv) in enumerate(zip(sx_raw, sy_raw)):
            xf, yf = float(xv), float(yv)
            if not (math.isfinite(xf) and math.isfinite(yf)):
                continue
            if xscale == "log" and xf <= 0.0:
                continue
            if yscale == "log" and yf <= 0.0:
                yf = 1e-6
            sx_c.append(xf)
            sy_c.append(yf)
            if hi_c is not None and i < len(hi_raw):
                hf = float(hi_raw[i])
                if not math.isfinite(hf):
                    hf = yf
                if yscale == "log" and hf <= 0.0:
                    hf = 1e-6
                hi_c.append(hf)
        return sx_c, sy_c, hi_c

    cleaned = [_clean_series(s) for s in raw_series]
    x_ref = cleaned[0][0] if cleaned else []
    all_same_x = bool(x_ref) and all(len(c[0]) == len(x_ref) and c[0] == x_ref for c in cleaned)

    out_series = []
    decim_info = {"method": "none", "seed": DEFAULT_SEED, "n_before": len(x_ref), "n_after": len(x_ref)}

    if all_same_x:
        ys = [c[1] for c in cleaned]
        has_hi = [c[2] is not None for c in cleaned]
        extra = [c[2] for c in cleaned if c[2] is not None]
        x_dec, combined_dec, decim_info = _decimate_xy(x_ref, ys + extra, budget_per_series, DEFAULT_SEED)
        ys_dec = combined_dec[: len(ys)]
        hi_dec = combined_dec[len(ys) :]
        hi_iter = iter(hi_dec)
        for s, yd, h in zip(raw_series, ys_dec, has_hi):
            out_series.append(
                {
                    "key": s.get("color_group", "other"),
                    "label": _tr_label(s.get("name", "")),
                    "y": yd,
                    "y_hi": next(hi_iter) if h else None,
                }
            )
        x_out = x_dec
    else:
        x_out = x_ref
        for s, (sx, sy, hi) in zip(raw_series, cleaned):
            arrs = [sy] + ([hi] if hi is not None else [])
            sx_d, arrs_d, decim_info = _decimate_xy(sx, arrs, budget_per_series, DEFAULT_SEED)
            out_series.append(
                {
                    "key": s.get("color_group", "other"),
                    "label": _tr_label(s.get("name", "")),
                    "x": sx_d,
                    "y": arrs_d[0],
                    "y_hi": arrs_d[1] if hi is not None else None,
                }
            )

    return (
        {
            "figure_id": figure_id,
            "source": str(spec_path.relative_to(REPO_ROOT)),
            "is_placeholder": False,
            "plot_type": plot_type,
            "x": x_out,
            "xlabel": xlabel,
            "xscale": xscale,
            "ylabel": ylabel,
            "yscale": yscale,
            "series": out_series,
            "decimation": decim_info,
        },
        "ok",
    )


def _build_s04_canonical_uv() -> dict[str, Any]:
    """Точные аналитические данные для S4: плоскость (u, v) = ((R/r0)^2, (L/r0)^2).

    Берём эталонную катушку R=50 мм, L=150 мм, r0=100 мм (u=0.25, v=2.25, p1=v-3u=1.50)
    и вторую неразличимую по октуполю катушку B на той же прямой v - 3u = 1.50:
    u_B = 1.00, v_B = 4.50 (R_B = 100 мм, L_B = 212.13 мм).
    """
    r0 = 0.10
    p1 = 1.50
    u_a, v_a = 0.04, 1.62
    u_b, v_b = 1.44, 5.82

    # Наивное среднее в (R, L):
    r_a, l_a = r0 * math.sqrt(u_a), r0 * math.sqrt(v_a)
    r_b, l_b = r0 * math.sqrt(u_b), r0 * math.sqrt(v_b)
    r_naive = 0.5 * (r_a + r_b)
    l_naive = 0.5 * (l_a + l_b)
    u_naive = (r_naive / r0) ** 2
    v_naive = (l_naive / r0) ** 2

    # Среднее в квадратах (u, v):
    u_sq = 0.5 * (u_a + u_b)
    v_sq = 0.5 * (v_a + v_b)

    u_grid = [round(0.05 * i, 4) for i in range(31)]  # 0 .. 1.5
    v_level = [round(p1 + 3.0 * u, 4) for u in u_grid]
    v_magic = [round(3.0 * u, 4) for u in u_grid]  # gamma_3 = 0 (магическое L/(2R)=sqrt(3)/2)

    return {
        "figure_id": "s04_canonical_uv",
        "source": "analytical_example_from_spec_and_gate0",
        "is_placeholder": False,
        "x": u_grid,
        "xlabel": "u = (R / r0)²",
        "xscale": "linear",
        "ylabel": "v = (L / r0)²",
        "yscale": "linear",
        "series": [
            {"key": "oracle", "label": "Линия уровня v - 3u = 1.50", "y": v_level, "y_hi": None},
            {"key": "ekf", "label": "Нулевой октуполь v = 3u (γ₃ = 0)", "y": v_magic, "y_hi": None},
        ],
        "points": {
            "A": {"u": u_a, "v": v_a, "R_mm": round(r_a * 1e3, 2), "L_mm": round(l_a * 1e3, 2)},
            "B": {"u": u_b, "v": v_b, "R_mm": round(r_b * 1e3, 2), "L_mm": round(l_b * 1e3, 2)},
            "naive_rl_avg": {
                "u": round(u_naive, 4),
                "v": round(v_naive, 4),
                "p1": round(v_naive - 3.0 * u_naive, 4),
            },
            "uv_avg": {
                "u": round(u_sq, 4),
                "v": round(v_sq, 4),
                "p1": round(v_sq - 3.0 * u_sq, 4),
            },
        },
        "decimation": {"method": "none", "seed": DEFAULT_SEED, "n_before": len(u_grid), "n_after": len(u_grid)},
    }


def _find_legacy_run() -> Path | None:
    for candidate in sorted(REPO_ROOT.glob("ml_proto/*")):
        if candidate.is_dir() and (candidate / "distance_bins.csv").exists():
            return candidate
    for p in REPO_ROOT.rglob("distance_bins.csv"):
        return p.parent
    return None


def _prepare_legacy_data(out_dir: Path) -> list[dict[str, Any]]:
    run_dir = _find_legacy_run()
    entries = []
    if run_dir is None:
        for fid, xl, yl in [
            ("s03_legacy_distance_bins", "Дальность r, м", "Ошибка, мм"),
            ("s03_legacy_error_dist", "Ошибка позиции, м", "Плотность"),
        ]:
            fig = _placeholder_fig(
                fid,
                "ml_proto/<run>/distance_bins.csv",
                xl,
                yl,
                series_defs=[("dipole", "До (диполь)"), ("ml_online", "После (CatBoost)")],
            )
            (out_dir / f"{fid}.json").write_text(json.dumps(fig, ensure_ascii=False, indent=2), encoding="utf-8")
            entries.append({"figure_id": fid, "source": fig["source"], "status": "missing_source"})
        return entries

    # Если легаси CSV присутствуют — конвертируем их
    with (run_dir / "distance_bins.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    x = [0.5 * (float(r["r_left_m"]) + float(r["r_right_m"])) for r in rows]
    yb = [float(r["baseline_mean_m"]) * 1e3 for r in rows]
    yc = [float(r["corrected_mean_m"]) * 1e3 for r in rows]
    fig = {
        "figure_id": "s03_legacy_distance_bins",
        "source": str((run_dir / "distance_bins.csv").relative_to(REPO_ROOT)),
        "is_placeholder": False,
        "x": x,
        "xlabel": "Дальность r, м",
        "xscale": "linear",
        "ylabel": "Средняя ошибка, мм",
        "yscale": "linear",
        "series": [
            {"key": "dipole", "label": "До (диполь)", "y": yb, "y_hi": None},
            {"key": "ml_online", "label": "После (CatBoost)", "y": yc, "y_hi": None},
        ],
        "decimation": {"method": "none", "seed": DEFAULT_SEED, "n_before": len(x), "n_after": len(x)},
    }
    (out_dir / "s03_legacy_distance_bins.json").write_text(json.dumps(fig, ensure_ascii=False, indent=2), encoding="utf-8")
    entries.append({"figure_id": "s03_legacy_distance_bins", "source": fig["source"], "status": "ok"})
    return entries


def prepare_all(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_dir = REPO_ROOT / "reports" / "viz" / "sprint1" / "data"
    s2_dir = REPO_ROOT / "reports" / "viz" / "sprint2" / "data"

    manifest_items: list[dict[str, Any]] = []

    # Аналитический график S4 (всегда доступен)
    s04 = _build_s04_canonical_uv()
    (out_dir / "s04_canonical_uv.json").write_text(json.dumps(s04, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_items.append({"figure_id": "s04_canonical_uv", "source": s04["source"], "status": "ok"})

    # Спринт 1 и Спринт 2 маппинг
    line_jobs: list[tuple[Path, str, set[str] | None]] = [
        (s1_dir / "05_beacon_err_vs_rho.json", "s02_dipole_near_zone", {"dipole"}),
        (s1_dir / "09_fleet_err_vs_rho_noisy.json", "s07_fleet_err_vs_rho", None),
        (s1_dir / "12_fleet_err_vs_aspect.json", "s07_fleet_err_vs_aspect", None),
        (s1_dir / "14_obs_uncertainty_by_mode.json", "s06_uncertainty_by_mode", None),
        (s1_dir / "16_train_loss_curves.json", "a06_train_loss_curves", None),
        (s1_dir / "10_fleet_p1_parity.json", "a07_fleet_p1_parity", None),
        (s1_dir / "11_fleet_dp2_parity.json", "a07_fleet_dp2_parity", None),
        (s1_dir / "08_beacon_err_vs_z_angle.json", "a08_err_vs_z_angle", None),
        (s1_dir / "15_far_field_decay.json", "a10_far_field_decay", None),
        (s2_dir / "s2_01_sz_offset.json", "a04_sz_offset", None),
        (s2_dir / "s2_02_non_orthogonality.json", "a04_non_orthogonality", None),
        (s2_dir / "s2_03_coil_asymmetry_4p.json", "a04_coil_asymmetry_4p", None),
        (s2_dir / "s2_04_b0_mismatch.json", "a05_b0_mismatch", None),
        (s2_dir / "s2_05_noise_sweep.json", "a05_noise_sweep", None),
    ]

    for src_path, fig_id, keys in line_jobs:
        payload, status = _convert_sprint_line(src_path, fig_id, only_keys=keys)
        (out_dir / f"{fig_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest_items.append(
            {
                "figure_id": fig_id,
                "source": payload["source"],
                "status": status,
                "decimation": payload["decimation"],
            }
        )

    manifest_items.extend(_prepare_legacy_data(out_dir))

    manifest = {
        "schema_version": "1.0",
        "data_format_for_typst": "json",
        "max_points_per_figure": MAX_POINTS_PER_FIGURE,
        "seed": DEFAULT_SEED,
        "figures": manifest_items,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    n_ok = sum(1 for m in manifest_items if m["status"] == "ok")
    n_miss = len(manifest_items) - n_ok
    print(f"Подготовлено фигур: {len(manifest_items)} (реальные: {n_ok}, заглушки: {n_miss}) -> {out_dir}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    prepare_all(args.out_dir)


if __name__ == "__main__":
    main()
