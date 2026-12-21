#!/usr/bin/env python3
"""Рендерер векторных 3D-траекторий презентации (Python/matplotlib -> SVG).

Строгая изоляция: НЕ импортирует ``torch`` и ``mag_nav`` — читает только
подготовленный файл ``reports/viz/sprint1/data/01_traj_3d.json``.
Если исходный JSON отсутствует, создаёт чистый SVG-плейсхолдер с пометкой ⟨TBD⟩.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = REPO_ROOT / "reports" / "viz" / "sprint1" / "data" / "01_traj_3d.json"
DEFAULT_OUT_DIR = REPO_ROOT / "presentation" / "images"

# Единая палитра из §5 ТЗ
PALETTE = {
    "true": ("#111827", "-", 2.4, "Истина"),
    "dipole": ("#EA580C", "-", 1.9, "Диполь"),
    "ml_online": ("#2563EB", "-", 2.1, "ML онлайн"),
    "ml_offline": ("#0891B2", "--", 1.8, "ML офлайн"),
    "ekf": ("#6B7280", "-.", 1.6, "Фильтр Калмана"),
    "oracle": ("#059669", "--", 1.6, "Оракул"),
}


def _write_placeholder_svg(out_path: Path, message: str) -> None:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="640" height="420" viewBox="0 0 640 420">
  <rect x="8" y="8" width="624" height="404" rx="10" fill="#F8FAFC" stroke="#92400E" stroke-width="2" stroke-dasharray="8 6"/>
  <text x="320" y="190" text-anchor="middle" font-family="Arial, sans-serif" font-size="22" font-weight="bold" fill="#92400E">⟨TBD: 3D-траектория⟩</text>
  <text x="320" y="225" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" fill="#475569">{message}</text>
</svg>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")


def render_3d_svg(src_json: Path, out_svg: Path, *, elev: float = 24.0, azim: float = 38.0) -> Path:
    if not src_json.exists():
        _write_placeholder_svg(out_svg, f"Ожидается {src_json.name} (запустите collect_viz_sprint1.py)")
        print(f"  [placeholder] {out_svg.name} (нет {src_json.name})")
        return out_svg

    spec = json.loads(src_json.read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(7.2, 5.4), dpi=160)
    fig.patch.set_alpha(0.0)
    ax = fig.add_subplot(111, projection="3d")
    ax.patch.set_alpha(0.0)

    for s in spec.get("series", []):
        cg = s.get("color_group", "true")
        col, ls, lw, label = PALETTE.get(cg, ("#1E3A5F", "-", 1.8, s.get("name", cg)))
        x = np.asarray(s["x"], dtype=float)
        y = np.asarray(s["y"], dtype=float)
        z = np.asarray(s["z"], dtype=float)
        if s.get("valid_mask") is not None:
            m = np.asarray(s["valid_mask"], dtype=bool)
            x, y, z = np.where(m, x, np.nan), np.where(m, y, np.nan), np.where(m, z, np.nan)
        ax.plot(x, y, z, color=col, linestyle=ls, linewidth=lw, label=label)

    ax.set_xlabel("x, мм")
    ax.set_ylabel("y, мм")
    ax.set_zlabel("z, мм")
    ax.view_init(elev=elev, azim=azim)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.tight_layout()

    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, format="svg", transparent=True)
    plt.close(fig)
    print(f"  [svg] {out_svg.name} ({out_svg.stat().st_size / 1024:.1f} КБ)")
    return out_svg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    render_3d_svg(args.src, args.out_dir / "s01_traj_3d.svg", elev=24.0, azim=38.0)
    render_3d_svg(args.src, args.out_dir / "a08_traj_3d_alt.svg", elev=14.0, azim=125.0)


if __name__ == "__main__":
    main()
