#!/usr/bin/env python3
"""Спринт 2 — JSON-first рендерер графиков стресс-тестов (schema_version = "1.0").

Читает ИСКЛЮЧИТЕЛЬНО самодостаточные JSON-файлы из ``reports/viz/sprint2/data/<plot_id>.json``
и строит PNG-графики в ``reports/viz/sprint2/plots/<plot_id>.png``.
Не импортирует ``torch``, ``mag_nav`` и не запускает симуляции. Ровно один ``Axes`` на PNG.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REQUIRED_SPRINT2_PLOT_IDS: tuple[str, ...] = (
    "s2_01_sz_offset",
    "s2_02_non_orthogonality",
    "s2_03_coil_asymmetry_4p",
    "s2_04_b0_mismatch",
    "s2_05_noise_sweep",
)

PALETTE: dict[str, str] = {
    "dipole": "#DC2626",
    "ml_online": "#2563EB",
    "ml_online_far": "#0891B2",
    "oracle": "#059669",
    "theory": "#111827",
}
FALLBACK_COLORS: tuple[str, ...] = ("#2563EB", "#DC2626", "#059669", "#D97706", "#7C3AED")


def _check_no_nan_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Обнаружено неконечное число (NaN/Inf) в {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_nan_inf(v, f"{path}[{i}]")


def validate_sprint2_spec(spec: dict[str, Any]) -> None:
    required_top = ("schema_version", "plot_id", "title", "plot_type", "axes", "series", "annotations", "meta")
    missing = [k for k in required_top if k not in spec]
    if missing:
        raise ValueError(f"Отсутствуют обязательные поля схемы: {missing}")
    if spec["schema_version"] != "1.0":
        raise ValueError(f"Ожидалась schema_version='1.0', получено {spec['schema_version']!r}")
    if spec["plot_type"] != "line":
        raise ValueError(f"Для Спринта 2 ожидался plot_type='line', получено {spec['plot_type']!r}")
    if not isinstance(spec["series"], list) or len(spec["series"]) == 0:
        raise ValueError(f"Поле 'series' должно быть непустым списком ({spec['plot_id']})")
    _check_no_nan_inf(spec)


def _axis_label(axis_cfg: dict[str, Any]) -> str:
    lbl = str(axis_cfg.get("label", ""))
    unit = axis_cfg.get("unit")
    return f"{lbl}, {unit}" if unit else lbl


def render_sprint2_figure(spec: dict[str, Any]) -> plt.Figure:
    """Построить ``Figure`` строго с одним ``Axes`` из JSON-спецификации Спринта 2."""
    validate_sprint2_spec(spec)
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.2,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
        }
    )

    fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=160)
    axes_cfg = spec["axes"]

    for idx, s in enumerate(spec["series"]):
        cg = s.get("color_group")
        col = PALETTE[cg] if isinstance(cg, str) and cg in PALETTE else FALLBACK_COLORS[idx % len(FALLBACK_COLORS)]
        x = np.asarray(s["x"], dtype=float)
        y = np.asarray(s["y"], dtype=float)
        style = s.get("style", "solid")
        ls = "--" if style == "dashed" else "-"
        marker = None if cg == "theory" else "o"
        ms = 4.6 if marker else None
        lw = 1.8 if cg == "theory" else 2.1
        ax.plot(x, y, color=col, linestyle=ls, marker=marker, markersize=ms, linewidth=lw, label=s["name"])

        if s.get("y_p95") is not None:
            y_hi = np.asarray(s["y_p95"], dtype=float)
            y_lo = np.asarray(s["y_p05"], dtype=float) if s.get("y_p05") is not None else y
            ax.fill_between(x, y_lo, y_hi, color=col, alpha=0.14)

    ax.set_xscale(axes_cfg["x"].get("scale", "linear"))
    ax.set_yscale(axes_cfg["y"].get("scale", "linear"))
    if axes_cfg["x"].get("lim") is not None:
        ax.set_xlim(axes_cfg["x"]["lim"])
    if axes_cfg["y"].get("lim") is not None:
        ax.set_ylim(axes_cfg["y"]["lim"])

    for ann in spec.get("annotations", []):
        atype = ann.get("type")
        val = ann.get("value")
        lbl = ann.get("label")
        if atype == "vline" and val is not None:
            ax.axvline(float(val), color="#374151", linestyle="--", linewidth=1.3, alpha=0.85, label=lbl)
        elif atype == "hline" and val is not None:
            ax.axhline(float(val), color="#374151", linestyle="--", linewidth=1.3, alpha=0.85, label=lbl)

    ax.set_xlabel(_axis_label(axes_cfg["x"]))
    ax.set_ylabel(_axis_label(axes_cfg["y"]))
    ax.set_title(spec["title"], pad=10)
    ax.legend(loc="best", framealpha=0.92)
    fig.tight_layout()
    return fig


def render_json_file(json_path: Path, out_png: Path) -> Path:
    spec = json.loads(json_path.read_text(encoding="utf-8"))
    fig = render_sprint2_figure(spec)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def render_all(data_dir: Path, plots_dir: Path) -> list[Path]:
    json_files = sorted(data_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"В {data_dir} не найдено JSON-файлов для рендеринга")
    plots_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    for jf in json_files:
        out_png = plots_dir / f"{jf.stem}.png"
        render_json_file(jf, out_png)
        rendered.append(out_png)
        print(f"  [render] {jf.name} -> {out_png.name} ({out_png.stat().st_size / 1024:.1f} КБ)", flush=True)
    return rendered


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=repo_root / "reports" / "viz" / "sprint2" / "data")
    parser.add_argument("--plots-dir", type=Path, default=repo_root / "reports" / "viz" / "sprint2" / "plots")
    args = parser.parse_args()

    rendered = render_all(args.data_dir, args.plots_dir)
    print(f"\nОтрендерено графиков Спринта 2: {len(rendered)} -> {args.plots_dir.resolve()}")


if __name__ == "__main__":
    main()
