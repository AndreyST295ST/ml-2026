#!/usr/bin/env python3
"""Спринт 1 — JSON-first рендерер презентационных графиков Фазы 1.

Читает ИСКЛЮЧИТЕЛЬНО самодостаточные JSON-файлы из ``reports/viz/sprint1/data/<plot_id>.json``
и строит PNG-графики в ``reports/viz/sprint1/plots/<plot_id>.png``.

Строгие гарантии:
- не импортирует ``torch``, ``mag_nav`` и не запускает симуляции;
- на каждом PNG ровно один основной ``matplotlib.axes.Axes`` (для ``heatmap`` допускается
  стандартный ``colorbar``);
- проверяет соответствие JSON-схеме v1.0 и отсутствие ``NaN``/``Inf``.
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

REQUIRED_PLOT_IDS: tuple[str, ...] = (
    "01_traj_3d",
    "02_traj_err_vs_step",
    "03_traj_params_vs_step",
    "04_beacon_err_cdf",
    "05_beacon_err_vs_rho",
    "06_beacon_angle_map_before",
    "07_beacon_angle_map_after",
    "08_beacon_err_vs_z_angle",
    "09_fleet_err_vs_rho_noisy",
    "10_fleet_p1_parity",
    "11_fleet_dp2_parity",
    "12_fleet_err_vs_aspect",
    "13_obs_cross_zone_matrix",
    "14_obs_uncertainty_by_mode",
    "15_far_field_decay",
    "16_train_loss_curves",
)

VALID_PLOT_TYPES: frozenset[str] = frozenset(
    {"trajectory_3d", "line", "cdf", "heatmap", "scatter", "bar_error"}
)

PALETTE: dict[str, str] = {
    "true": "#111827",
    "dipole": "#DC2626",
    "ekf": "#D97706",
    "ml_online": "#2563EB",
    "ml_offline": "#0891B2",
    "oracle": "#059669",
    "miscal": "#9333EA",
    "rich": "#059669",
    "straight": "#2563EB",
    "local_short": "#D97706",
    "far_only": "#DC2626",
    "near_axis": "#7C3AED",
    "param_r": "#2563EB",
    "param_l": "#059669",
    "conf": "#D97706",
    "train": "#2563EB",
    "val": "#DC2626",
    "gate_p1": "#2563EB",
    "gate_dp2": "#059669",
}
FALLBACK_COLORS: tuple[str, ...] = (
    "#2563EB",
    "#DC2626",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#0891B2",
    "#DB2777",
)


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


def validate_plot_spec(spec: dict[str, Any]) -> None:
    """Проверить соответствие JSON-файла единой схеме v1.0."""
    required_top = ("schema_version", "plot_id", "title", "plot_type", "axes", "series", "annotations", "meta")
    missing = [k for k in required_top if k not in spec]
    if missing:
        raise ValueError(f"Отсутствуют обязательные поля схемы: {missing}")
    if spec["schema_version"] != "1.0":
        raise ValueError(f"Ожидалась schema_version='1.0', получено {spec['schema_version']!r}")
    if spec["plot_type"] not in VALID_PLOT_TYPES:
        raise ValueError(f"Неизвестный plot_type: {spec['plot_type']!r}")
    if not isinstance(spec["series"], list) or len(spec["series"]) == 0:
        raise ValueError(f"Поле 'series' должно быть непустым списком ({spec['plot_id']})")
    if spec["plot_type"] == "heatmap":
        cb = spec["axes"].get("colorbar")
        if not isinstance(cb, dict) or cb.get("vmin") is None or cb.get("vmax") is None:
            raise ValueError(f"Для heatmap обязательно задать axes.colorbar.vmin/vmax ({spec['plot_id']})")
    _check_no_nan_inf(spec)


def _axis_label(axis_cfg: dict[str, Any]) -> str:
    lbl = str(axis_cfg.get("label", ""))
    unit = axis_cfg.get("unit")
    if unit:
        return f"{lbl}, {unit}"
    return lbl


def _color_for(series: dict[str, Any], idx: int) -> str:
    cg = series.get("color_group")
    if isinstance(cg, str) and cg in PALETTE:
        return PALETTE[cg]
    return FALLBACK_COLORS[idx % len(FALLBACK_COLORS)]


def _apply_annotations(ax: plt.Axes, annotations: list[dict[str, Any]], plot_type: str) -> None:
    if plot_type == "trajectory_3d":
        return
    for ann in annotations:
        atype = ann.get("type")
        val = ann.get("value")
        lbl = ann.get("label")
        if atype == "vline" and val is not None:
            ax.axvline(float(val), color="#374151", linestyle="--", linewidth=1.3, alpha=0.85, label=lbl)
        elif atype == "hline" and val is not None:
            ax.axhline(float(val), color="#374151", linestyle="--", linewidth=1.3, alpha=0.85, label=lbl)
        elif atype == "diag":
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
            lo = min(xlim[0], ylim[0])
            hi = max(xlim[1], ylim[1])
            ax.plot([lo, hi], [lo, hi], color="#111827", linestyle="--", linewidth=1.3, alpha=0.8, label=lbl or "y = x")
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)


def render_plot_figure(spec: dict[str, Any]) -> plt.Figure:
    """Построить ``matplotlib.figure.Figure`` строго с одним основным ``Axes`` из JSON-спецификации."""
    validate_plot_spec(spec)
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

    ptype = spec["plot_type"]
    axes_cfg = spec["axes"]
    series_list = spec["series"]

    if ptype == "trajectory_3d":
        fig = plt.figure(figsize=(8.2, 6.4), dpi=160)
        ax = fig.add_subplot(111, projection="3d")
        for idx, s in enumerate(series_list):
            col = _color_for(s, idx)
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            z = np.asarray(s["z"], dtype=float)
            vmask = s.get("valid_mask")
            style = s.get("style", "solid")
            ls = "--" if style == "dashed" else "-"
            if vmask is not None:
                vm = np.asarray(vmask, dtype=bool)
                x_ok = np.where(vm, x, np.nan)
                y_ok = np.where(vm, y, np.nan)
                z_ok = np.where(vm, z, np.nan)
                ax.plot(x_ok, y_ok, z_ok, color=col, linestyle=ls, linewidth=1.8, label=s["name"])
                if np.any(~vm):
                    # Отказы диполя: показываем проекцию/точку на ближайшем валидном или истинной позиции, если переданы
                    x_bad, y_bad, z_bad = x[~vm], y[~vm], z[~vm]
                    ax.scatter(
                        x_bad, y_bad, z_bad,
                        color="#DC2626", marker="x", s=42, linewidths=1.6,
                        label=f"{s['name']} (отказ: {int(np.sum(~vm))})",
                    )
            else:
                lw = 2.4 if s.get("color_group") == "true" else 1.9
                ax.plot(x, y, z, color=col, linestyle=ls, linewidth=lw, label=s["name"])
        ax.set_xlabel(_axis_label(axes_cfg["x"]))
        ax.set_ylabel(_axis_label(axes_cfg["y"]))
        ax.set_zlabel(_axis_label(axes_cfg.get("z", {"label": "z", "unit": "мм"})))
        ax.set_title(spec["title"], pad=12)
        ax.legend(loc="best", framealpha=0.92)
        fig.tight_layout()
        return fig

    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=160)

    if ptype in ("line", "cdf"):
        for idx, s in enumerate(series_list):
            col = _color_for(s, idx)
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            style = s.get("style", "solid")
            ls = "--" if style == "dashed" else "-"
            marker = "o" if (style == "markers" or len(x) <= 20) else None
            ms = 4.5 if marker else None
            ax.plot(x, y, color=col, linestyle=ls, marker=marker, markersize=ms, linewidth=2.0, label=s["name"])
            if "y_p95" in s and s["y_p95"] is not None:
                y_hi = np.asarray(s["y_p95"], dtype=float)
                y_lo = np.asarray(s["y_p05"], dtype=float) if s.get("y_p05") is not None else y
                ax.fill_between(x, y_lo, y_hi, color=col, alpha=0.14)
        ax.set_xscale(axes_cfg["x"].get("scale", "linear"))
        ax.set_yscale(axes_cfg["y"].get("scale", "linear"))

    elif ptype == "scatter":
        for idx, s in enumerate(series_list):
            col = _color_for(s, idx)
            x = np.asarray(s["x"], dtype=float)
            y = np.asarray(s["y"], dtype=float)
            ax.scatter(x, y, color=col, s=26, alpha=0.72, edgecolors="none", label=s["name"])
        ax.set_xscale(axes_cfg["x"].get("scale", "linear"))
        ax.set_yscale(axes_cfg["y"].get("scale", "linear"))

    elif ptype == "heatmap":
        s = series_list[0]
        raw_vals = s["values"]
        arr = np.array(
            [[np.nan if v is None else float(v) for v in row] for row in raw_vals],
            dtype=np.float64,
        )
        cb_cfg = axes_cfg["colorbar"]
        vmin = float(cb_cfg["vmin"])
        vmax = float(cb_cfg["vmax"])
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad(color="#E5E7EB")

        if "x_edges" in s and "y_edges" in s:
            x_edges = np.asarray(s["x_edges"], dtype=float)
            y_edges = np.asarray(s["y_edges"], dtype=float)
            mesh = ax.pcolormesh(x_edges, y_edges, arr, vmin=vmin, vmax=vmax, cmap=cmap, shading="flat")
        else:
            x_labels = list(s["x_labels"])
            y_labels = list(s["y_labels"])
            mesh = ax.imshow(arr, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto", origin="upper")
            ax.set_xticks(np.arange(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=15, ha="right")
            ax.set_yticks(np.arange(len(y_labels)))
            ax.set_yticklabels(y_labels)
            # Подписи числовых значений в ячейках для компактной матрицы (<= 8x8)
            if arr.shape[0] <= 8 and arr.shape[1] <= 8:
                mid = 0.5 * (vmin + vmax)
                for r_i in range(arr.shape[0]):
                    for c_i in range(arr.shape[1]):
                        v = arr[r_i, c_i]
                        if np.isfinite(v):
                            txt_col = "white" if v < mid else "#111827"
                            ax.text(c_i, r_i, f"{v:.1f}", ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold")
        ax.grid(False)
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(str(cb_cfg.get("label", "")))

    elif ptype == "bar_error":
        categories = list(series_list[0]["categories"])
        n_cat = len(categories)
        n_ser = len(series_list)
        x_base = np.arange(n_cat, dtype=float)
        width = 0.78 / max(n_ser, 1)
        for idx, s in enumerate(series_list):
            col = _color_for(s, idx)
            y = np.asarray(s["y"], dtype=float)
            yerr = np.asarray(s["y_err"], dtype=float) if s.get("y_err") is not None else None
            offset = (idx - 0.5 * (n_ser - 1)) * width
            ax.bar(
                x_base + offset,
                y,
                width=width * 0.92,
                yerr=yerr,
                capsize=3.5,
                color=col,
                alpha=0.88,
                label=s["name"],
            )
        ax.set_xticks(x_base)
        ax.set_xticklabels(categories)
        ax.set_yscale(axes_cfg["y"].get("scale", "linear"))

    if axes_cfg["x"].get("lim") is not None and ptype != "heatmap":
        ax.set_xlim(axes_cfg["x"]["lim"])
    if axes_cfg["y"].get("lim") is not None and ptype != "heatmap":
        ax.set_ylim(axes_cfg["y"]["lim"])

    _apply_annotations(ax, spec.get("annotations", []), ptype)

    ax.set_xlabel(_axis_label(axes_cfg["x"]))
    ax.set_ylabel(_axis_label(axes_cfg["y"]))
    ax.set_title(spec["title"], pad=10)
    if ptype != "heatmap":
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", framealpha=0.92)
    fig.tight_layout()
    return fig


def render_json_file(json_path: Path, out_png: Path) -> Path:
    spec = json.loads(json_path.read_text(encoding="utf-8"))
    fig = render_plot_figure(spec)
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
    parser.add_argument("--data-dir", type=Path, default=repo_root / "reports" / "viz" / "sprint1" / "data")
    parser.add_argument("--plots-dir", type=Path, default=repo_root / "reports" / "viz" / "sprint1" / "plots")
    args = parser.parse_args()

    rendered = render_all(args.data_dir, args.plots_dir)
    print(f"\nОтрендерено графиков: {len(rendered)} -> {args.plots_dir.resolve()}")


if __name__ == "__main__":
    main()
