"""Тесты Фазы 1: генератор траекторий, 21 безразмерный признак, каузальность, утечки, ковариантность и EKF."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mag_nav.ml.calibrator import (
    CalibratorNetConfig,
    CalibratorState,
    apply_uncertainty_gate,
    build_calibrator_net,
    calibrate,
    correct,
    load_calibrator_checkpoint,
    save_calibrator_checkpoint,
)
from mag_nav.ml.calibrator_features import (
    FEATURE_WHITELIST,
    N_FEATURES,
    compute_session_r0,
    extract_frame_features,
)
from mag_nav.ml.ekf_baseline import CVEKFConfig, run_causal_cv_ekf, tune_cv_ekf_on_val
from mag_nav.ml.trajectory_dataset import (
    TRAJECTORY_REGIMES,
    NoiseAugmentConfig,
    TrajectoryCache,
    TrajectoryCacheConfig,
    build_trajectory_cache,
    prepare_trajectory_sample,
    sample_beacons,
    split_beacons,
)
from mag_nav.navigation.parametric_decoder import crossed_solenoids_ab
from mag_nav.navigation.position import solve_position


class _DeterministicStubPredictor:
    """Детерминированный numpy-стаб set-энкодера (работает без torch)."""

    def __init__(self, prior_var: tuple[float, float] = (0.5, 0.25)) -> None:
        self.prior_var_np = np.array(prior_var, dtype=np.float64)
        rng = np.random.default_rng(77)
        self._w = rng.normal(0.0, 0.1, size=(N_FEATURES, 2))

    def predict_moments_np(
        self, features: np.ndarray
    ) -> tuple[float, float, float, float]:
        pooled = np.mean(features, axis=0)
        out = pooled @ self._w
        mu_p1 = float(np.clip(out[0], -0.4, 0.4))
        mu_dp2 = float(np.log1p(np.exp(out[1]))) * 0.1
        return mu_p1, mu_dp2, 0.01, 0.01


def test_beacon_splits_disjoint_and_extrapolation_tails():
    """Сплиты by_beacon и by_geometry_extrap не пересекаются; extrap выносит крайние L/(2R) в test."""
    beacons = sample_beacons(30, seed=42)
    s_rand = split_beacons(beacons, "by_beacon", seed=42)
    assert not (s_rand["train"] & s_rand["val"])
    assert not (s_rand["train"] & s_rand["test"])
    assert not (s_rand["val"] & s_rand["test"])

    s_ext = split_beacons(beacons, "by_geometry_extrap", seed=42)
    assert not (s_ext["train"] & s_ext["val"])
    assert not (s_ext["train"] & s_ext["test"])
    assert not (s_ext["val"] & s_ext["test"])

    by_id = {b.beacon_id: b.aspect for b in beacons}
    train_aspects = [by_id[i] for i in s_ext["train"]]
    test_aspects = [by_id[i] for i in s_ext["test"]]
    assert min(test_aspects) < min(train_aspects)
    assert max(test_aspects) > max(train_aspects)


def test_trajectory_cache_roundtrip_and_target_spread(tmp_path):
    """Кэш сохраняется/загружается без потерь, содержит все 5 режимов, цели O(1)."""
    cfg = TrajectoryCacheConfig(seed=123, n_beacons=8, n_trajectories_per_beacon=6, n_quad=32)
    cache = build_trajectory_cache(cfg)
    regimes_seen = {r.regime for r in cache.records}
    assert regimes_seen == set(TRAJECTORY_REGIMES)

    saved = cache.save(tmp_path / "cache")
    loaded = TrajectoryCache.load(saved)
    assert len(loaded.records) == len(cache.records)
    assert np.allclose(loaded.records[0].a_true, cache.records[0].a_true)
    assert np.allclose(loaded.records[0].r_true, cache.records[0].r_true)

    rng = np.random.default_rng(9)
    targets = []
    for rec in loaded.records:
        if rec.regime == "far_only":
            rhos = np.linalg.norm(rec.r_true, axis=-1) / rec.s
            assert np.all(rhos >= 5.0 - 1e-9)
        sample = prepare_trajectory_sample(rec, rng, NoiseAugmentConfig.stage2_robust())
        assert sample["features"].shape == (rec.r_true.shape[0], N_FEATURES)
        assert np.all(np.isfinite(sample["features"]))
        targets.append(sample["target"])

    t_arr = np.asarray(targets, dtype=np.float64)
    assert np.all(np.isfinite(t_arr))
    assert np.all(t_arr[:, 1] >= 0.0)
    # Разброс целей O(1) — p95 по модулю не взрывается
    assert float(np.percentile(np.abs(t_arr[:, 0]), 95)) < 10.0
    assert float(np.percentile(t_arr[:, 1], 95)) < 10.0


def test_21_features_scale_covariance_and_b0_invariance():
    """21 признак строго инвариантны к масштабу lam и к ошибке B0, без утечек."""
    assert len(FEATURE_WHITELIST) == 21
    for name in FEATURE_WHITELIST:
        assert not name.startswith(("source_", "true_"))
        assert name not in ("src_s", "dip_r", "r_true")

    b0 = 2.0e-7
    R, L = 0.07, 0.18
    rng = np.random.default_rng(5)
    pts = rng.uniform(0.25, 0.9, size=(24, 3))
    a, b = crossed_solenoids_ab(pts, b0, R, L)
    r0 = compute_session_r0(a, b, b0)
    f0 = extract_frame_features(a, b, b0, r0)
    assert f0.shape == (24, 21)

    # Масштабная ковариантность (lam in {0.1, 10.0})
    for lam in (0.1, 10.0):
        b0_s = (lam**3) * b0
        a_s, b_s = crossed_solenoids_ab(lam * pts, b0_s, lam * R, lam * L)
        r0_s = compute_session_r0(a_s, b_s, b0_s)
        f_s = extract_frame_features(a_s, b_s, b0_s, r0_s)
        assert np.max(np.abs(f_s - f0)) < 1e-11

    # Инвариантность к возмущению B0 (±1%)
    b0_pert = b0 * 1.01
    r0_pert = compute_session_r0(a, b, b0_pert)
    f_pert = extract_frame_features(a, b, b0_pert, r0_pert)
    assert np.max(np.abs(f_pert - f0)) < 1e-11


def test_uncertainty_gate_collapses_high_variance_to_exact_dipole():
    """При высокой дисперсии гейт сжимает (p1, dp2) к (0, 0) -> точный диполь."""
    p1_e, dp2_e, r_hat, l_hat, g1, g2, conf = apply_uncertainty_gate(
        mu_p1=0.3, mu_dp2=0.2, var_p1=2.0, var_dp2=2.0, prior_var=(0.5, 0.25), r0=0.4
    )
    assert p1_e == 0.0 and dp2_e == 0.0
    assert r_hat == 0.0 and l_hat == 0.0
    assert g1 == 0.0 and g2 == 0.0 and conf == 0.0


def test_calibrator_state_strict_causality_and_frozen_r0():
    """CalibratorState строго каузален: изменение будущих кадров не влияет на прошлое, r0 замораживается."""
    b0 = 1.5e-7
    R, L = 0.06, 0.16
    rng = np.random.default_rng(19)
    pts = rng.uniform(0.25, 0.8, size=(30, 3))
    a, b = crossed_solenoids_ab(pts, b0, R, L)

    # Изменяем кадры после t=18
    a_mod, b_mod = a.copy(), b.copy()
    a_mod[19:] *= 5.0
    b_mod[19:] *= 5.0

    stub = _DeterministicStubPredictor()
    st1 = CalibratorState(stub, b0, init_window=16)
    st2 = CalibratorState(stub, b0, init_window=16)

    r0_at_16 = None
    for t in range(30):
        c1 = st1.update(a[t], b[t])
        c2 = st2.update(a_mod[t], b_mod[t])
        if t <= 18:
            assert c1.p1 == c2.p1 and c1.dp2 == c2.dp2 and c1.r0 == c2.r0
        if t == 15:
            r0_at_16 = st1.r0
            assert r0_at_16 is not None
        if t > 15:
            assert st1.r0 == r0_at_16

    st1.reset()
    assert st1.n_frames == 0 and st1.r0 is None


def test_end_to_end_pipeline_scale_covariance_and_b0_stub():
    """Сквозная масштабная ковариантность и B0-развязка (Encoder + LM) со стабом."""
    b0 = 1.5e-7
    R, L = 0.06, 0.16
    rng = np.random.default_rng(31)
    pts = rng.uniform(0.28, 0.85, size=(20, 3))
    a0, b0_vec = crossed_solenoids_ab(pts, b0, R, L)

    stub = _DeterministicStubPredictor()
    dip0 = solve_position(a0, b0_vec, b0).points
    cal0 = calibrate(stub, a0, b0_vec, b0)
    sol0 = correct(a0, b0_vec, cal0, b0, max_iter=10)
    u0 = (sol0.position - dip0) / np.linalg.norm(dip0, axis=-1, keepdims=True)

    for lam in (0.1, 10.0):
        b0_s = (lam**3) * b0
        a_s, b_s = crossed_solenoids_ab(lam * pts, b0_s, lam * R, lam * L)
        dip_s = solve_position(a_s, b_s, b0_s).points
        cal_s = calibrate(stub, a_s, b_s, b0_s)
        sol_s = correct(a_s, b_s, cal_s, b0_s, max_iter=10)
        us = (sol_s.position - dip_s) / np.linalg.norm(dip_s, axis=-1, keepdims=True)
        assert np.max(np.abs(us - u0)) < 1e-10

    # Возмущение B0 на +1%: отношение масштабов строго (1.01)^(1/3)
    b0_p = b0 * 1.01
    cal_p = calibrate(stub, a0, b0_vec, b0_p)
    sol_p = correct(a0, b0_vec, cal_p, b0_p, max_iter=10)
    assert np.allclose(sol_p.position / sol0.position, 1.01 ** (1.0 / 3.0), rtol=1e-10)


def test_causal_cv_ekf_is_strictly_causal_and_tunable():
    """CV-EKF строго каузален и настраивается на val-наборе."""
    t = np.linspace(0.0, 1.0, 25)
    r_true = np.column_stack([0.3 + 0.2 * t, 0.4 - 0.1 * t, 0.25 + 0.15 * t])
    rng = np.random.default_rng(4)
    r_obs = r_true + rng.normal(0.0, 0.01, size=r_true.shape)
    valid = np.ones(len(t), dtype=bool)
    valid[10] = False

    r_obs_fut = r_obs.copy()
    r_obs_fut[15:] += 5.0

    cfg = CVEKFConfig(q_accel=1e-4, r_meas=1e-4)
    est1 = run_causal_cv_ekf(r_obs, valid, cfg)
    est2 = run_causal_cv_ekf(r_obs_fut, valid, cfg)
    assert np.allclose(est1[:15], est2[:15])

    tuned = tune_cv_ekf_on_val([(r_obs, valid, r_true)], q_grid=(1e-5, 1e-4), r_grid=(1e-5, 1e-4))
    assert tuned.q_accel > 0 and tuned.r_meas > 0


def test_torch_calibrator_net_roundtrip_and_scale_covariance(tmp_path):
    """Проверка PyTorch ParametricCalibratorNet (запускается при установленном torch)."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    model = build_calibrator_net(CalibratorNetConfig())
    model.set_normalization(np.zeros(N_FEATURES), np.ones(N_FEATURES), np.array([0.5, 0.25]))

    ckpt = save_calibrator_checkpoint(model, tmp_path / "cal.pt")
    loaded, _ = load_calibrator_checkpoint(ckpt)

    b0 = 1.5e-7
    R, L = 0.06, 0.16
    rng = np.random.default_rng(42)
    pts = rng.uniform(0.28, 0.85, size=(20, 3))
    a0, b0_vec = crossed_solenoids_ab(pts, b0, R, L)

    cal0 = calibrate(loaded, a0, b0_vec, b0)
    sol0 = correct(a0, b0_vec, cal0, b0, max_iter=10)
    dip0 = solve_position(a0, b0_vec, b0).points
    u0 = (sol0.position - dip0) / np.linalg.norm(dip0, axis=-1, keepdims=True)

    for lam in (0.1, 10.0):
        b0_s = (lam**3) * b0
        a_s, b_s = crossed_solenoids_ab(lam * pts, b0_s, lam * R, lam * L)
        cal_s = calibrate(loaded, a_s, b_s, b0_s)
        sol_s = correct(a_s, b_s, cal_s, b0_s, max_iter=10)
        dip_s = solve_position(a_s, b_s, b0_s).points
        us = (sol_s.position - dip_s) / np.linalg.norm(dip_s, axis=-1, keepdims=True)
        assert np.max(np.abs(us - u0)) < 1e-5


def test_no_torch_in_physics_and_navigation_modules():
    """Запрещено импортировать torch в convention, source, signal, navigation, sim."""
    root = Path(__file__).resolve().parents[1] / "mag_nav"
    for sub in ("convention.py", "source", "signal", "navigation", "sim"):
        target = root / sub
        files = [target] if target.is_file() else list(target.rglob("*.py"))
        for pyf in files:
            txt = pyf.read_text(encoding="utf-8")
            assert "import torch" not in txt and "from torch" not in txt, f"torch найден в {pyf}"
