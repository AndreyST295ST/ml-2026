"""Тесты Спринта 2 — физические возмущения, JSON-схема v1.0, изоляция рендерера и 1 Axes на PNG."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from mag_nav.ml.perturbations import (
    b0_theoretical_rel_error_pct,
    field_coil_asymmetry_4p,
    field_non_orthogonal,
    field_sz_offset,
)
from mag_nav.signal.ab_params import ab_from_source
from mag_nav.source.solenoid import CrossedSolenoids
from scripts.render_viz_sprint2 import (
    REQUIRED_SPRINT2_PLOT_IDS,
    render_json_file,
    render_sprint2_figure,
    validate_sprint2_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SPRINT2_DATA_DIR = REPO_ROOT / "reports" / "viz" / "sprint2" / "data"


def test_zero_perturbations_match_crossed_solenoids_exact():
    """При нулевом возмущении (s_z=0, delta_alpha=0, k=1.0, delta=0%) совпадение с CrossedSolenoids < 1e-12."""
    sol = CrossedSolenoids(
        origin=np.zeros(3),
        n_turns=120,
        current=1.5,
        radius=0.06,
        length=0.16,
        n_quad=48,
        quadrant_policy="off",
    )
    rng = np.random.default_rng(2026)
    pts = rng.uniform(0.25, 0.9, size=(30, 3))
    ab_ref = ab_from_source(sol, pts)

    for name, fn in (
        ("sz=0", lambda: field_sz_offset(pts, sol.b0, sol.radius, sol.length, 0.0, n_quad=48)),
        ("alpha=0", lambda: field_non_orthogonal(pts, sol.b0, sol.radius, sol.length, 0.0, n_quad=48)),
        ("k=1", lambda: field_coil_asymmetry_4p(pts, sol.b0, sol.radius, sol.length, 1.0, n_quad=48)),
    ):
        a_got, b_got = fn()
        rel_a = np.max(np.linalg.norm(a_got - ab_ref.a, axis=-1) / np.linalg.norm(ab_ref.a, axis=-1))
        rel_b = np.max(np.linalg.norm(b_got - ab_ref.b, axis=-1) / np.linalg.norm(ab_ref.b, axis=-1))
        assert rel_a < 1e-12 and rel_b < 1e-12, (name, rel_a, rel_b)

    assert float(b0_theoretical_rel_error_pct(0.0).item()) == pytest.approx(0.0, abs=1e-15)
    assert float(b0_theoretical_rel_error_pct(3.0).item()) == pytest.approx((1.03 ** (1.0 / 3.0) - 1.0) * 100.0)


def test_nonzero_perturbations_modify_expected_channels():
    """Ненулевые возмущения меняют ожидаемые каналы поля (X неизменен при delta_alpha и k_ratio)."""
    b0, R, L = 1.5e-7, 0.06, 0.16
    pts = np.array([[0.25, 0.30, 0.22], [0.40, 0.20, 0.35]], dtype=np.float64)
    a0, b0_vec = field_sz_offset(pts, b0, R, L, 0.0)

    a_sz, b_sz = field_sz_offset(pts, b0, R, L, 0.005)
    assert not np.allclose(a_sz, a0) and not np.allclose(b_sz, b0_vec)

    a_na, b_na = field_non_orthogonal(pts, b0, R, L, 2.0)
    assert np.allclose(a_na, a0, rtol=1e-14)
    assert not np.allclose(b_na, b0_vec)

    a_4p, b_4p = field_coil_asymmetry_4p(pts, b0, R, L, 0.85)
    assert np.allclose(a_4p, a0, rtol=1e-14)
    assert not np.allclose(b_4p, b0_vec)


def test_sprint2_renderer_isolation_and_single_axes(tmp_path):
    """Рендерер Спринта 2 не импортирует torch/mag_nav и строит ровно 1 Axes."""
    src = (REPO_ROOT / "scripts" / "render_viz_sprint2.py").read_text(encoding="utf-8")
    assert "import torch" not in src and "from torch" not in src
    assert "import mag_nav" not in src and "from mag_nav" not in src

    spec = {
        "schema_version": "1.0",
        "plot_id": "s2_syn_test",
        "title": "Синтетический стресс-тест",
        "plot_type": "line",
        "axes": {
            "x": {"label": "s_z", "unit": "мм", "scale": "linear", "lim": [0.0, 10.0]},
            "y": {"label": "Ошибка", "unit": "мм", "scale": "log", "lim": None},
        },
        "series": [
            {"name": "Dipole", "x": [0.0, 5.0, 10.0], "y": [100.0, 105.0, 110.0], "y_p95": [200.0, 210.0, 220.0], "valid_rate": [0.7, 0.7, 0.7], "color_group": "dipole", "style": "dashed"},
            {"name": "ML Online", "x": [0.0, 5.0, 10.0], "y": [2.0, 8.0, 15.0], "y_p95": [5.0, 18.0, 35.0], "valid_rate": [1.0, 1.0, 0.99], "color_group": "ml_online", "style": "solid"},
        ],
        "annotations": [{"type": "vline", "value": 1.0, "label": "1.0 мм"}],
        "meta": {"seed": 20260401, "split": "by_beacon", "sigma_nT": 1.0, "checkpoint": "test.pt", "beacon_params": None, "n_trajectories": 50, "n_points": 500},
    }
    validate_sprint2_spec(spec)
    fig = render_sprint2_figure(spec)
    assert len(fig.axes) == 1
    plt.close(fig)

    jp = tmp_path / "s2_syn_test.json"
    pp = tmp_path / "s2_syn_test.png"
    jp.write_text(json.dumps(spec, allow_nan=False), encoding="utf-8")
    render_json_file(jp, pp)
    assert pp.exists() and pp.stat().st_size > 1000


def test_sprint2_generated_jsons_and_pngs_if_present(tmp_path):
    """Если data/ Спринта 2 сгенерированы, проверить все 5 JSON, отсутствие NaN и рендер 1 Axes."""
    if not SPRINT2_DATA_DIR.exists() or not any(SPRINT2_DATA_DIR.glob("*.json")):
        pytest.skip("Данные Спринта 2 ещё не собраны (запустите scripts/collect_viz_sprint2.py)")

    for pid in REQUIRED_SPRINT2_PLOT_IDS:
        jp = SPRINT2_DATA_DIR / f"{pid}.json"
        assert jp.exists(), f"Отсутствует обязательный JSON Спринта 2: {jp}"
        spec = json.loads(jp.read_text(encoding="utf-8"))
        assert spec["plot_id"] == pid
        validate_sprint2_spec(spec)

        fig = render_sprint2_figure(spec)
        assert len(fig.axes) == 1, f"{pid}: ожидался ровно 1 Axes, получено {len(fig.axes)}"
        plt.close(fig)

        out_png = tmp_path / f"{pid}.png"
        render_json_file(jp, out_png)
        assert out_png.exists() and out_png.stat().st_size > 1000
