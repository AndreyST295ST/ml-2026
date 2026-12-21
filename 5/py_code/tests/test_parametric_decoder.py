"""Юнит-тесты параметрической модели CrossedSolenoids и декартова LM-декодера (Gate 0.5)."""

from __future__ import annotations

import numpy as np
import pytest

from mag_nav.navigation.parametric_decoder import (
    canonical_to_rl,
    crossed_solenoids_ab,
    field_radius_eff,
    rl_to_canonical,
    solve_position_parametric,
)
from mag_nav.navigation.position import solve_position
from mag_nav.signal.ab_params import ab_from_dipole, ab_from_source
from mag_nav.source.solenoid import CrossedSolenoids


def test_crossed_solenoids_ab_matches_exact_crossed_solenoids():
    """Прямая модель crossed_solenoids_ab совпадает с CrossedSolenoids до < 1e-12."""
    sol = CrossedSolenoids(
        origin=np.zeros(3),
        n_turns=120,
        current=1.8,
        radius=0.07,
        length=0.18,
        n_quad=48,
        quadrant_policy="off",
    )
    rng = np.random.default_rng(11)
    pts = rng.uniform(0.25, 1.2, size=(40, 3))
    ab_ref = ab_from_source(sol, pts)
    a_got, b_got = crossed_solenoids_ab(pts, sol.dipole_constant, sol.radius, sol.length, n_quad=48)
    rel_a = np.linalg.norm(a_got - ab_ref.a, axis=-1) / np.linalg.norm(ab_ref.a, axis=-1)
    rel_b = np.linalg.norm(b_got - ab_ref.b, axis=-1) / np.linalg.norm(ab_ref.b, axis=-1)
    assert np.max(rel_a) < 1e-12
    assert np.max(rel_b) < 1e-12


def test_crossed_solenoids_ab_analytical_limits_and_continuity():
    """Гладкий переход во всех 3 аналитических пределах без 0/0, NaN и RuntimeWarning."""
    b0 = 2.0e-7
    pts = np.array(
        [
            [0.35, 0.25, 0.40],
            [0.0, 0.0, 0.50],  # ось Z
            [0.50, 0.0, 0.0],  # ось X (ось катушки X)
            [0.0, 0.50, 0.0],  # ось Y (ось катушки Y)
            [0.30, 0.0, 0.35],  # грань y=0
        ],
        dtype=np.float64,
    )

    # 1. Дипольный предел (R=0, L=0 и s/r < 1e-4)
    ab_dip = ab_from_dipole(pts, b0)
    a0, b0_vec = crossed_solenoids_ab(pts, b0, 0.0, 0.0)
    assert np.allclose(a0, ab_dip.a, rtol=1e-14)
    assert np.allclose(b0_vec, ab_dip.b, rtol=1e-14)

    a_tiny, b_tiny = crossed_solenoids_ab(pts, b0, 1e-6, 1e-6)
    assert np.allclose(a_tiny, ab_dip.a, rtol=1e-14)
    assert np.allclose(b_tiny, ab_dip.b, rtol=1e-14)

    # 2. Предел тонкой катушки (R=0 vs R=1.1e-4*s)
    L = 0.20
    a_line, b_line = crossed_solenoids_ab(pts, b0, 0.0, L)
    a_near_line, b_near_line = crossed_solenoids_ab(pts, b0, 2e-5, L)
    assert np.all(np.isfinite(a_line)) and np.all(np.isfinite(b_line))
    assert np.allclose(a_line, a_near_line, rtol=1e-6)
    assert np.allclose(b_line, b_near_line, rtol=1e-6)

    # 3. Предел плоского витка (L=0 vs L=2e-5), включая точки строго на осях X, Y, Z
    R = 0.12
    a_loop, b_loop = crossed_solenoids_ab(pts, b0, R, 0.0)
    a_near_loop, b_near_loop = crossed_solenoids_ab(pts, b0, R, 2e-5)
    assert np.all(np.isfinite(a_loop)) and np.all(np.isfinite(b_loop))
    assert np.allclose(a_loop, a_near_loop, rtol=1e-6)
    assert np.allclose(b_loop, b_near_loop, rtol=1e-6)


def test_canonical_bijection_roundtrip_and_boundaries():
    """Биекция (p1, delta_p2) <-> (R/r0, L/r0) и граничные случаи."""
    # Граничный случай 1: диполь
    r0, l0 = canonical_to_rl(0.0, 0.0)
    assert r0 == 0.0 and l0 == 0.0
    assert rl_to_canonical(0.0, 0.0) == (0.0, 0.0)

    # Граничный случай 2: тонкая катушка (delta_p2=0, p1>0 => R=0, L=sqrt(p1))
    r_thin, l_thin = canonical_to_rl(0.36, 0.0)
    assert r_thin == pytest.approx(0.0, abs=1e-15)
    assert l_thin == pytest.approx(0.6, rel=1e-14)

    # Граничный случай 3: плоский виток (delta_p2=0, p1<0 => L=0, R=sqrt(-p1/3))
    r_flat, l_flat = canonical_to_rl(-0.27, 0.0)
    assert l_flat == pytest.approx(0.0, abs=1e-15)
    assert r_flat == pytest.approx(0.3, rel=1e-14)

    # Roundtrip на случайных точках
    rng = np.random.default_rng(7)
    R_vals = rng.uniform(0.0, 1.5, size=100)
    L_vals = rng.uniform(0.0, 2.0, size=100)
    p1, dp2 = rl_to_canonical(R_vals, L_vals)
    assert np.all(dp2 >= 0.0)
    R_rec, L_rec = canonical_to_rl(p1, dp2)
    assert np.allclose(R_rec, R_vals, atol=1e-14, rtol=1e-13)
    assert np.allclose(L_rec, L_vals, atol=1e-14, rtol=1e-13)

    with pytest.raises(ValueError):
        canonical_to_rl(0.1, -0.05)


def test_exact_scale_covariance():
    """Масштабирование (r, R, L, B0) -> (lam*r, lam*R, lam*L, lam^3*B0) сохраняет u_corr < 1e-11."""
    b0 = 1.5e-7
    R, L = 0.08, 0.22
    pts = np.array([[0.32, 0.28, 0.35], [0.55, 0.18, 0.24], [0.22, 0.48, 0.31]], dtype=np.float64)

    a0, b0_vec = crossed_solenoids_ab(pts, b0, R, L)
    dip0 = solve_position(a0, b0_vec, b0).points
    sol0 = solve_position_parametric(a0, b0_vec, b0, R, L, max_iter=12)
    assert sol0.valid.all()
    u_corr_0 = (sol0.position - dip0) / np.linalg.norm(dip0, axis=-1, keepdims=True)

    for lam in (0.1, 10.0):
        a_s, b_s = crossed_solenoids_ab(lam * pts, (lam**3) * b0, lam * R, lam * L)
        dip_s = solve_position(a_s, b_s, (lam**3) * b0).points
        sol_s = solve_position_parametric(a_s, b_s, (lam**3) * b0, lam * R, lam * L, max_iter=12)
        assert sol_s.valid.all()
        u_corr_s = (sol_s.position - dip_s) / np.linalg.norm(dip_s, axis=-1, keepdims=True)
        assert np.max(np.abs(u_corr_s - u_corr_0)) < 1e-11


def test_exact_b0_decoupling():
    """Возмущение B0 -> (1+eps)*B0 при безразмерных (R_tilde, L_tilde) и масштабе r0(B0)
    даёт строго r_corr_pert / r_corr_true == (1+eps)**(1/3) с точностью < 1e-11.
    """
    b0_true = 1.8e-7
    R_true, L_true = 0.06, 0.18
    pts = np.array([[0.30, 0.35, 0.28], [0.42, 0.22, 0.45]], dtype=np.float64)

    a_meas, b_meas = crossed_solenoids_ab(pts, b0_true, R_true, L_true)
    # Сессионный масштаб r0 вычисляется из поля и B0; энкодер выдаёт безразмерные R_tilde, L_tilde
    r0_true = float(np.median(field_radius_eff(a_meas, b_meas, b0_true)))
    r_tilde = R_true / r0_true
    l_tilde = L_true / r0_true

    sol_true = solve_position_parametric(
        a_meas, b_meas, b0_true, r_tilde * r0_true, l_tilde * r0_true, max_iter=12
    )

    eps = 0.01
    b0_pert = (1.0 + eps) * b0_true
    r0_pert = float(np.median(field_radius_eff(a_meas, b_meas, b0_pert)))
    sol_pert = solve_position_parametric(
        a_meas, b_meas, b0_pert, r_tilde * r0_pert, l_tilde * r0_pert, max_iter=12
    )

    expected_ratio = (1.0 + eps) ** (1.0 / 3.0)
    ratios = sol_pert.position / sol_true.position
    assert np.allclose(ratios, expected_ratio, rtol=1e-11, atol=1e-11), ratios


def test_stability_on_z_axis_and_octant_faces():
    """Устойчивая сходимость LM-декодера на оси Z и гранях октанта без NaN и RuntimeWarning."""
    b0 = 1.2e-7
    R, L = 0.05, 0.14
    pts = np.array(
        [
            [0.0, 0.0, 0.30],  # строго ось Z
            [0.0, 0.0, 0.60],  # ось Z дальше
            [0.35, 0.0, 0.25],  # грань y=0
            [0.0, 0.35, 0.25],  # грань x=0
            [0.30, 0.30, 0.0],  # грань z=0 (экваториальная плоскость)
        ],
        dtype=np.float64,
    )
    a_meas, b_meas = crossed_solenoids_ab(pts, b0, R, L)
    sol = solve_position_parametric(a_meas, b_meas, b0, R, L, max_iter=12)
    assert sol.valid.all()
    assert np.all(np.isfinite(sol.position))
    errs = np.linalg.norm(sol.position - pts, axis=-1)
    assert np.max(errs) < 1e-5, errs
