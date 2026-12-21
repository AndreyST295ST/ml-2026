"""Тесты Спринта 1 — JSON-first визуализация: схема v1.0, 1 Axes на PNG, изоляция рендерера."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from scripts.render_viz_sprint1 import (
    REQUIRED_PLOT_IDS,
    render_json_file,
    render_plot_figure,
    validate_plot_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPRINT1_DATA_DIR = REPO_ROOT / "reports" / "viz" / "sprint1" / "data"


def _base_meta() -> dict:
    return {
        "seed": 20260401,
        "split": "by_beacon",
        "sigma_nT": 1.0,
        "checkpoint": "calibrator_by_beacon.pt",
        "beacon_params": None,
        "n_trajectories": 1,
        "n_points": 5,
    }


def test_renderer_has_no_torch_or_mag_nav_imports():
    """Рендерер не должен импортировать torch, mag_nav или запускать симуляции."""
    src = (REPO_ROOT / "scripts" / "render_viz_sprint1.py").read_text(encoding="utf-8")
    assert "import torch" not in src and "from torch" not in src
    assert "import mag_nav" not in src and "from mag_nav" not in src


def test_schema_rejects_nan_and_missing_colorbar():
    """Валидатор схемы отклоняет NaN/Inf и heatmap без vmin/vmax."""
    bad_nan = {
        "schema_version": "1.0",
        "plot_id": "bad_nan",
        "title": "Bad",
        "plot_type": "line",
        "axes": {
            "x": {"label": "x", "unit": None, "scale": "linear", "lim": None},
            "y": {"label": "y", "unit": None, "scale": "linear", "lim": None},
        },
        "series": [{"name": "s", "x": [1.0, 2.0], "y": [1.0, float("nan")]}],
        "annotations": [],
        "meta": _base_meta(),
    }
    with pytest.raises(ValueError):
        validate_plot_spec(bad_nan)

    bad_hm = {
        "schema_version": "1.0",
        "plot_id": "bad_hm",
        "title": "Bad HM",
        "plot_type": "heatmap",
        "axes": {
            "x": {"label": "x", "unit": None, "scale": "linear", "lim": None},
            "y": {"label": "y", "unit": None, "scale": "linear", "lim": None},
        },
        "series": [{"name": "h", "x_labels": ["a"], "y_labels": ["b"], "values": [[1.0]], "counts": [[1]]}],
        "annotations": [],
        "meta": _base_meta(),
    }
    with pytest.raises(ValueError):
        validate_plot_spec(bad_hm)


def test_all_six_plot_types_render_single_primary_axes(tmp_path):
    """Все 6 типов графиков рендерятся строго с одним основным Axes и сохраняются в PNG."""
    specs = [
        {
            "schema_version": "1.0",
            "plot_id": "syn_3d",
            "title": "3D тест",
            "plot_type": "trajectory_3d",
            "axes": {
                "x": {"label": "x", "unit": "мм", "scale": "linear", "lim": None},
                "y": {"label": "y", "unit": "мм", "scale": "linear", "lim": None},
                "z": {"label": "z", "unit": "мм", "scale": "linear", "lim": None},
            },
            "series": [
                {"name": "True", "x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 2.5], "z": [1.0, 1.5, 2.0], "color_group": "true"},
                {"name": "Dipole", "x": [1.1, 2.0, 3.2], "y": [1.0, 2.0, 2.6], "z": [1.0, 1.5, 2.1], "valid_mask": [True, False, True], "color_group": "dipole"},
            ],
            "annotations": [],
            "meta": _base_meta(),
        },
        {
            "schema_version": "1.0",
            "plot_id": "syn_line",
            "title": "Line тест",
            "plot_type": "line",
            "axes": {
                "x": {"label": "rho", "unit": None, "scale": "log", "lim": None},
                "y": {"label": "err", "unit": "мм", "scale": "log", "lim": None},
            },
            "series": [
                {"name": "ML", "x": [1.2, 2.0, 5.0], "y": [5.0, 2.0, 0.5], "y_p95": [10.0, 4.0, 1.0], "color_group": "ml_online"},
            ],
            "annotations": [{"type": "vline", "value": 2.0, "label": "ref"}],
            "meta": _base_meta(),
        },
        {
            "schema_version": "1.0",
            "plot_id": "syn_cdf",
            "title": "CDF тест",
            "plot_type": "cdf",
            "axes": {
                "x": {"label": "err", "unit": "мм", "scale": "log", "lim": None},
                "y": {"label": "CDF", "unit": None, "scale": "linear", "lim": [0.0, 1.0]},
            },
            "series": [{"name": "ML", "x": [0.1, 1.0, 5.0], "y": [0.1, 0.5, 1.0], "color_group": "ml_online"}],
            "annotations": [{"type": "hline", "value": 0.5, "label": "p50"}],
            "meta": _base_meta(),
        },
        {
            "schema_version": "1.0",
            "plot_id": "syn_hm",
            "title": "Heatmap тест",
            "plot_type": "heatmap",
            "axes": {
                "x": {"label": "phi", "unit": "град", "scale": "linear", "lim": None},
                "y": {"label": "theta", "unit": "град", "scale": "linear", "lim": None},
                "colorbar": {"label": "err, мм", "vmin": 0.0, "vmax": 20.0},
            },
            "series": [
                {"name": "hm", "x_edges": [0.0, 45.0, 90.0], "y_edges": [0.0, 45.0, 90.0], "values": [[1.0, 5.0], [None, 12.0]], "counts": [[5, 5], [0, 5]]}
            ],
            "annotations": [],
            "meta": _base_meta(),
        },
        {
            "schema_version": "1.0",
            "plot_id": "syn_sc",
            "title": "Scatter тест",
            "plot_type": "scatter",
            "axes": {
                "x": {"label": "true", "unit": None, "scale": "linear", "lim": None},
                "y": {"label": "pred", "unit": None, "scale": "linear", "lim": None},
            },
            "series": [{"name": "rich", "x": [-0.5, 0.0, 0.5], "y": [-0.48, 0.02, 0.49], "color_group": "rich"}],
            "annotations": [{"type": "diag", "value": 0.0, "label": "y = x"}],
            "meta": _base_meta(),
        },
        {
            "schema_version": "1.0",
            "plot_id": "syn_bar",
            "title": "Bar тест",
            "plot_type": "bar_error",
            "axes": {
                "x": {"label": "mode", "unit": None, "scale": "linear", "lim": None},
                "y": {"label": "gate", "unit": None, "scale": "linear", "lim": [0.0, 1.1]},
            },
            "series": [
                {"name": "g_p1", "categories": ["rich", "far_only"], "y": [0.95, 0.1], "y_err": [0.05, 0.05], "color_group": "gate_p1"},
                {"name": "conf", "categories": ["rich", "far_only"], "y": [0.90, 0.12], "y_err": [0.04, 0.04], "color_group": "conf"},
            ],
            "annotations": [],
            "meta": _base_meta(),
        },
    ]

    for spec in specs:
        fig = render_plot_figure(spec)
        expected_axes = 2 if spec["plot_type"] == "heatmap" else 1
        assert len(fig.axes) == expected_axes, (spec["plot_id"], len(fig.axes))
        plt.close(fig)

        jp = tmp_path / f"{spec['plot_id']}.json"
        pp = tmp_path / f"{spec['plot_id']}.png"
        jp.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
        render_json_file(jp, pp)
        assert pp.exists() and pp.stat().st_size > 1000


def test_sprint1_generated_jsons_and_pngs_if_present(tmp_path):
    """Если data/ Спринта 1 сгенерированы, проверить все 16 JSON, vmin/vmax 06 vs 07 и рендер."""
    if not SPRINT1_DATA_DIR.exists() or not any(SPRINT1_DATA_DIR.glob("*.json")):
        pytest.skip("Данные Спринта 1 ещё не собраны (запустите scripts/collect_viz_sprint1.py)")

    loaded: dict[str, dict] = {}
    for pid in REQUIRED_PLOT_IDS:
        jp = SPRINT1_DATA_DIR / f"{pid}.json"
        assert jp.exists(), f"Отсутствует обязательный JSON: {jp}"
        spec = json.loads(jp.read_text(encoding="utf-8"))
        assert spec["plot_id"] == pid
        validate_plot_spec(spec)
        loaded[pid] = spec

        fig = render_plot_figure(spec)
        expected_axes = 2 if spec["plot_type"] == "heatmap" else 1
        assert len(fig.axes) == expected_axes, f"{pid}: ожидалось {expected_axes} axes, получено {len(fig.axes)}"
        plt.close(fig)

        out_png = tmp_path / f"{pid}.png"
        render_json_file(jp, out_png)
        assert out_png.exists() and out_png.stat().st_size > 1000

    # Проверка строгого совпадения vmin/vmax между 06 и 07
    cb06 = loaded["06_beacon_angle_map_before"]["axes"]["colorbar"]
    cb07 = loaded["07_beacon_angle_map_after"]["axes"]["colorbar"]
    assert cb06["vmin"] == cb07["vmin"], (cb06, cb07)
    assert cb06["vmax"] == cb07["vmax"], (cb06, cb07)
