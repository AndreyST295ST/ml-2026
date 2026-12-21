"""Юнит-тесты Фазы 0 (Gate 0): конвенции мультиполей CrossedSolenoids, знак декодера и критерии валидации."""

from __future__ import annotations

import numpy as np

from mag_nav.ml.geometry import bounding_radius
from mag_nav.signal.ab_params import ab_from_dipole, ab_from_source
from mag_nav.source.solenoid import CrossedSolenoids
from scripts.gate0_multipole_ceiling import (
    decode_position_from_c,
    eval_delta_c,
    extract_asymptotic_moments,
    multipole_basis_c,
    oracle_correct_position,
    sample_first_octant_shell,
)


def test_dipole_basis_matches_ab_from_dipole():
    """Базис l=1 с M_1=B_0 совпадает с ab_from_dipole до машинной точности."""
    rng = np.random.default_rng(101)
    pts = sample_first_octant_shell(100, 0.2, 1.5, rng=rng)
    b0 = 2.3e-7
    ab = ab_from_dipole(pts, b0)
    c_ref = ab.a + 1j * ab.b
    c_got = b0 * multipole_basis_c(pts, 1)
    rel_err = np.linalg.norm(c_got - c_ref, axis=-1) / np.linalg.norm(c_ref, axis=-1)
    assert np.max(rel_err) < 1e-14


def test_synthetic_octupole_correction_reduces_position_error():
    """На синтетическом октуполе скрещённых катушек коррекция со знаком '-' уменьшает
    ошибку (1 и 2 итерации), а ошибочный знак '+' увеличивает её.
    """
    rng = np.random.default_rng(202)
    pts = sample_first_octant_shell(200, 0.35, 1.5, rng=rng)
    b0 = 1.0e-7
    s_eff = 0.10
    m3 = -0.35 * b0 * (s_eff**2)
    moments = {1: complex(b0), 3: complex(m3)}

    c_syn = b0 * multipole_basis_c(pts, 1) + m3 * multipole_basis_c(pts, 3)

    r_dip, v_dip = decode_position_from_c(c_syn, b0)
    r_1, v_1 = oracle_correct_position(c_syn, b0, moments, l_max=3, n_iter=1)
    r_2, v_2 = oracle_correct_position(c_syn, b0, moments, l_max=3, n_iter=2)

    dc_wrong = eval_delta_c(r_dip[v_dip], moments, l_max=3)
    r_plus, v_plus = decode_position_from_c(c_syn[v_dip] + dc_wrong, b0)

    mask = v_dip & v_1 & v_2
    assert mask.mean() > 0.90

    rms_dip = float(np.sqrt(np.mean(np.sum((r_dip[mask] - pts[mask]) ** 2, axis=-1))))
    rms_1 = float(np.sqrt(np.mean(np.sum((r_1[mask] - pts[mask]) ** 2, axis=-1))))
    rms_2 = float(np.sqrt(np.mean(np.sum((r_2[mask] - pts[mask]) ** 2, axis=-1))))
    rms_plus = float(
        np.sqrt(np.mean(np.sum((r_plus[v_plus] - pts[v_dip][v_plus]) ** 2, axis=-1)))
    )

    assert rms_1 < rms_dip, f"1-iter correction did not reduce error: {rms_1} >= {rms_dip}"
    assert rms_2 < rms_1, f"2-iter correction did not improve over 1-iter: {rms_2} >= {rms_1}"
    assert rms_plus > rms_dip, f"Wrong '+' sign should increase error: {rms_plus} <= {rms_dip}"


def test_centered_symmetric_crossed_solenoids_quadrupole_and_slope():
    """Для центрированного симметричного CrossedSolenoids:
    (a) |q_{2,-1}| / (B_0 * s) < 1e-12;
    (c) асимптотический log-log наклон |Delta r_dip| от r равен -1.0 ± 0.1.
    """
    sol = CrossedSolenoids(
        origin=np.zeros(3),
        n_turns=120,
        current=1.5,
        radius=0.05,
        length=0.15,
        n_quad=96,
        quadrant_policy="off",
    )
    s = bounding_radius(sol)
    moments = extract_asymptotic_moments(sol, l_fit_max=13, rho_shell=3.0)
    q2_ratio = abs(moments[2]) / (sol.dipole_constant * s)
    assert q2_ratio < 1e-12, f"|q_{{2,-1}}|/(B_0*s) = {q2_ratio:.3e}"

    direction = np.array([0.55, 0.48, 0.683447145])
    direction /= np.linalg.norm(direction)
    r_vals = np.geomspace(15.0 * s, 60.0 * s, 10)
    pts = r_vals[:, None] * direction[None, :]
    ab = ab_from_source(sol, pts)
    r_dip, valid = decode_position_from_c(ab.a + 1j * ab.b, sol.dipole_constant)
    assert valid.all()
    err = np.linalg.norm(r_dip - pts, axis=-1)
    slope = float(np.polyfit(np.log(r_vals), np.log(err), 1)[0])
    assert abs(slope + 1.0) <= 0.1, f"Asymptotic slope = {slope:.4f}"


def test_z_shifted_crossed_solenoids_activates_quadrupole_channel():
    """Смещение центра CrossedSolenoids вдоль оси Z на s_z порождает q_2 / (B_0 * s) ≈ s_z / s."""
    s_z = 0.003
    sol = CrossedSolenoids(
        origin=np.array([0.0, 0.0, s_z]),
        n_turns=120,
        current=1.0,
        radius=0.05,
        length=0.15,
        n_quad=96,
        quadrant_policy="off",
    )
    s = bounding_radius(sol)
    moments = extract_asymptotic_moments(sol, l_fit_max=11, rho_shell=4.0)
    q2_ratio = abs(moments[2]) / (sol.dipole_constant * s)
    expected = s_z / s
    assert np.isclose(q2_ratio, expected, rtol=1e-4), (q2_ratio, expected)
