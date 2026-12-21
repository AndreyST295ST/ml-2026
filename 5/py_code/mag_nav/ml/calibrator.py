"""Нейросетевой set-энкодер калибратора CrossedSolenoids (2P) и каузальный API.

Реализация Задачи 3 Фазы 1:
- ``ParametricCalibratorNet``: компактный DeepSets/PointNet set-энкодер
  (``21 -> 64 -> 64`` + маскированный weighted-mean & max pooling ``-> 128 -> 64 -> 4``),
  выдающий ``(mu_p1, softplus(raw_dp2), log_var_p1, log_var_dp2)``;
- гетероскедастический гейт по неопределённости с сохранённым нулевым приором ``Sigma_0``;
- строгий контракт API:
  * offline ``calibrate(model, a_seq, b_seq, b0)``;
  * каузальный online ``CalibratorState(model, b0, init_window=16)`` с ``.update(a_t, b_t)`` и ``.reset()``;
  * ``correct(a_t, b_t, cal, b0)`` с трёхуровневой защитой «не вреди».
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..convention import EPS, as_points
from ..navigation.parametric_decoder import (
    ParametricSolution,
    canonical_to_rl,
    field_radius_eff,
    solve_position_parametric,
)
from ..navigation.position import solve_position
from .calibrator_features import (
    FEATURE_WHITELIST,
    N_FEATURES,
    compute_session_r0,
    extract_frame_features,
)

__all__ = [
    "CalibratorNetConfig",
    "CalibrationResult",
    "CalibratorPredictor",
    "apply_uncertainty_gate",
    "calibrate",
    "CalibratorState",
    "correct",
    "build_calibrator_net",
    "save_calibrator_checkpoint",
    "load_calibrator_checkpoint",
]

LOG_VAR_MIN: float = -10.0
LOG_VAR_MAX: float = 4.0
MAX_S_BAR_EFF: float = 0.95


@dataclass(frozen=True)
class CalibratorNetConfig:
    """Конфигурация архитектуры компактного set-энкодера."""

    input_dim: int = N_FEATURES
    hidden_dim: int = 64
    head_dim: int = 64
    log_var_min: float = LOG_VAR_MIN
    log_var_max: float = LOG_VAR_MAX

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationResult:
    """Выход калибратора (offline или online) с оценкой неопределённости и гейтингом."""

    p1: float
    dp2: float
    std_p1: float
    std_dp2: float
    r0: float
    R_hat: float
    L_hat: float
    conf: float
    p1_raw: float = 0.0
    dp2_raw: float = 0.0
    gate_p1: float = 1.0
    gate_dp2: float = 1.0
    n_frames: int = 0


class CalibratorPredictor(Protocol):
    """Интерфейс модели калибратора (реализуется PyTorch-моделью или numpy-стабом в тестах)."""

    prior_var_np: NDArray[np.float64]

    def predict_moments_np(
        self, features: NDArray[np.float64]
    ) -> tuple[float, float, float, float]:
        """По матрице признаков ``(T, 21)`` вернуть ``(mu_p1, mu_dp2, var_p1, var_dp2)``."""


def apply_uncertainty_gate(
    mu_p1: float,
    mu_dp2: float,
    var_p1: float,
    var_dp2: float,
    prior_var: tuple[float, float] | NDArray[np.float64],
    r0: float,
    *,
    max_s_tilde: float = MAX_S_BAR_EFF,
) -> tuple[float, float, float, float, float, float, float]:
    """Применить гетероскедастический гейт по неопределённости и ограничение геометрии.

    Использует гладкий гейт ``g_i = clip((var_0 - var_hat) / (var_0 + var_hat), 0, 1)``,
    который:
    - при ``var_hat << var_0`` даёт ``g_i -> 1`` (нет смещения на богатых траекториях);
    - при ``var_hat >= var_0`` строго обнуляет ``g_i = 0`` -> ``(p1_eff, dp2_eff) = (0, 0)``
      (точный точечный диполь на дальних / бедных траекториях).

    Returns
    -------
    (p1_eff, dp2_eff, R_hat, L_hat, gate_p1, gate_dp2, conf)
    """
    vp1 = max(float(prior_var[0]), 1e-8)
    vp2 = max(float(prior_var[1]), 1e-8)
    vh1 = max(float(var_p1), 1e-12)
    vh2 = max(float(var_dp2), 1e-12)

    g1 = float(np.clip((vp1 - vh1) / (vp1 + vh1), 0.0, 1.0))
    g2 = float(np.clip((vp2 - vh2) / (vp2 + vh2), 0.0, 1.0))

    p1_eff = g1 * float(mu_p1)
    dp2_eff = g2 * max(float(mu_dp2), 0.0)

    r_tilde, l_tilde = canonical_to_rl(p1_eff, dp2_eff)
    s_tilde = float(np.hypot(0.5 * l_tilde, r_tilde))
    if s_tilde > max_s_tilde and s_tilde > EPS:
        scale = max_s_tilde / s_tilde
        r_tilde *= scale
        l_tilde *= scale

    r_hat = float(r_tilde * r0)
    l_hat = float(l_tilde * r0)
    conf = float(0.5 * (g1 + g2))
    return p1_eff, dp2_eff, r_hat, l_hat, g1, g2, conf


def calibrate(
    model: CalibratorPredictor,
    a_seq: ArrayLike,
    b_seq: ArrayLike,
    b0: float,
    *,
    init_window: int = 16,
    r0_override: float | None = None,
) -> CalibrationResult:
    """Offline-калибровка по полной последовательности кадров ``(T, 3)``."""
    a_2d = as_points(a_seq).reshape(-1, 3)
    b_2d = as_points(b_seq).reshape(-1, 3)
    if a_2d.shape != b_2d.shape or a_2d.shape[0] == 0:
        raise ValueError("Ожидались непустые согласованные массивы a_seq и b_seq формы (T, 3)")

    r0 = (
        float(r0_override)
        if r0_override is not None
        else compute_session_r0(a_2d, b_2d, float(b0), init_window=init_window)
    )
    feats = extract_frame_features(a_2d, b_2d, float(b0), r0)
    mu_p1, mu_dp2, var_p1, var_dp2 = model.predict_moments_np(feats)

    p1_eff, dp2_eff, r_hat, l_hat, g1, g2, conf = apply_uncertainty_gate(
        mu_p1, mu_dp2, var_p1, var_dp2, model.prior_var_np, r0
    )
    return CalibrationResult(
        p1=p1_eff,
        dp2=dp2_eff,
        std_p1=float(np.sqrt(max(var_p1, 0.0))),
        std_dp2=float(np.sqrt(max(var_dp2, 0.0))),
        r0=r0,
        R_hat=r_hat,
        L_hat=l_hat,
        conf=conf,
        p1_raw=float(mu_p1),
        dp2_raw=float(mu_dp2),
        gate_p1=g1,
        gate_dp2=g2,
        n_frames=int(a_2d.shape[0]),
    )


class CalibratorState:
    """Строго каузальное состояние калибратора для online-режима.

    * На каждом шаге ``.update(a_t, b_t)`` использует **только** кадры ``0..t``.
    * Замораживает сессионный масштаб ``r0`` после накопления ``init_window`` кадров
      и не меняет его до вызова ``.reset()``.
    """

    def __init__(
        self,
        model: CalibratorPredictor,
        b0: float,
        *,
        init_window: int = 16,
        r_floor: float = 1e-3,
    ) -> None:
        if not (b0 > 0.0):
            raise ValueError(f"b0 должен быть > 0, получено {b0}")
        if init_window < 1:
            raise ValueError("init_window должен быть >= 1")
        self.model = model
        self.b0 = float(b0)
        self.init_window = int(init_window)
        self.r_floor = float(r_floor)
        self._a_hist: list[NDArray[np.float64]] = []
        self._b_hist: list[NDArray[np.float64]] = []
        self._feat_hist: list[NDArray[np.float64]] = []
        self._r_eff_init: list[float] = []
        self._frozen_r0: float | None = None
        self._last_result: CalibrationResult | None = None

    @property
    def r0(self) -> float | None:
        return self._frozen_r0

    @property
    def n_frames(self) -> int:
        return len(self._a_hist)

    def reset(self) -> None:
        """Полный сброс состояния при смене маяка."""
        self._a_hist.clear()
        self._b_hist.clear()
        self._feat_hist.clear()
        self._r_eff_init.clear()
        self._frozen_r0 = None
        self._last_result = None

    def update(self, a_t: ArrayLike, b_t: ArrayLike) -> CalibrationResult:
        """Добавить один кадр ``(a_t, b_t)`` и вернуть каузальную оценку калибровки."""
        a_vec = as_points(a_t).reshape(3)
        b_vec = as_points(b_t).reshape(3)
        self._a_hist.append(a_vec.copy())
        self._b_hist.append(b_vec.copy())

        if self._frozen_r0 is None:
            r_eff_t = float(field_radius_eff(a_vec, b_vec, self.b0).item())
            if np.isfinite(r_eff_t):
                self._r_eff_init.append(r_eff_t)
            cur_r0 = (
                max(float(np.median(self._r_eff_init)), self.r_floor)
                if self._r_eff_init
                else self.r_floor
            )
            a_seq = np.asarray(self._a_hist, dtype=np.float64)
            b_seq = np.asarray(self._b_hist, dtype=np.float64)
            feats = extract_frame_features(a_seq, b_seq, self.b0, cur_r0)
            if len(self._a_hist) >= self.init_window:
                self._frozen_r0 = cur_r0
                self._feat_hist = [feats[i] for i in range(feats.shape[0])]
        else:
            cur_r0 = self._frozen_r0
            feat_t = extract_frame_features(a_vec, b_vec, self.b0, cur_r0)
            self._feat_hist.append(feat_t)
            feats = np.asarray(self._feat_hist, dtype=np.float64)

        mu_p1, mu_dp2, var_p1, var_dp2 = self.model.predict_moments_np(feats)
        p1_eff, dp2_eff, r_hat, l_hat, g1, g2, conf = apply_uncertainty_gate(
            mu_p1, mu_dp2, var_p1, var_dp2, self.model.prior_var_np, cur_r0
        )
        res = CalibrationResult(
            p1=p1_eff,
            dp2=dp2_eff,
            std_p1=float(np.sqrt(max(var_p1, 0.0))),
            std_dp2=float(np.sqrt(max(var_dp2, 0.0))),
            r0=cur_r0,
            R_hat=r_hat,
            L_hat=l_hat,
            conf=conf,
            p1_raw=float(mu_p1),
            dp2_raw=float(mu_dp2),
            gate_p1=g1,
            gate_dp2=g2,
            n_frames=int(len(self._a_hist)),
        )
        self._last_result = res
        return res


def correct(
    a_t: ArrayLike,
    b_t: ArrayLike,
    cal: CalibrationResult,
    b0: float,
    *,
    r_init: ArrayLike | None = None,
    max_iter: int = 8,
    n_quad: int = 48,
    max_rel_corr: float = 5.0,
) -> ParametricSolution:
    """Вычислить скорректированную позицию с трёхуровневой защитой «не вреди».

    Уровень 1: гейт по неопределённости уже применён в ``cal.R_hat, cal.L_hat``.
    Уровень 2: локальное ограничение геометрии ``s_bar_eff <= 0.95`` на текущем кадре.
    Уровень 3: независимый предохранитель по 6D невязке (``res_final < res_dipole``)
               и кап относительной поправки ``||u_corr|| <= max_rel_corr``.
    """
    a_arr = as_points(a_t)
    b_arr = as_points(b_t)
    single = a_arr.ndim == 1
    a_2d = a_arr.reshape(-1, 3)
    b_2d = b_arr.reshape(-1, 3)

    # Уровень 2: ограничение s_bar_eff <= 0.95 на основе опорного радиуса кадра
    r_eff = field_radius_eff(a_2d, b_2d, float(b0))
    dip_sol = solve_position(a_2d, b_2d, float(b0), quadrant_policy="relaxed")
    dip_ok = dip_sol.valid & np.all(dip_sol.points >= -1e-9, axis=-1)
    r_ref = np.where(dip_ok & (dip_sol.r > 0.0), dip_sol.r, r_eff)

    s_hat = float(np.hypot(0.5 * cal.L_hat, cal.R_hat))
    if single:
        r_ref_scalar = float(r_ref[0])
        r_use, l_use = cal.R_hat, cal.L_hat
        if s_hat > MAX_S_BAR_EFF * r_ref_scalar and s_hat > EPS:
            sc = (MAX_S_BAR_EFF * r_ref_scalar) / s_hat
            r_use *= sc
            l_use *= sc
        return solve_position_parametric(
            a_arr,
            b_arr,
            float(b0),
            r_use,
            l_use,
            r_init=r_init,
            max_iter=max_iter,
            n_quad=n_quad,
            apply_safeguard=True,
            max_rel_corr=max_rel_corr,
        )

    # Батч кадров с покадровым уровнем 2 (если хотя бы один кадр превышает s_bar > 0.95)
    min_ref = float(np.min(r_ref)) if r_ref.size else 1.0
    if s_hat <= MAX_S_BAR_EFF * min_ref:
        return solve_position_parametric(
            a_2d,
            b_2d,
            float(b0),
            cal.R_hat,
            cal.L_hat,
            r_init=r_init,
            max_iter=max_iter,
            n_quad=n_quad,
            apply_safeguard=True,
            max_rel_corr=max_rel_corr,
        )

    # Если часть кадров слишком близка к s_hat, ограничиваем покадрово
    n = a_2d.shape[0]
    r_init_2d = None if r_init is None else as_points(r_init).reshape(-1, 3)
    sols = []
    for i in range(n):
        r_use, l_use = cal.R_hat, cal.L_hat
        ri = float(r_ref[i])
        if s_hat > MAX_S_BAR_EFF * ri and s_hat > EPS:
            sc = (MAX_S_BAR_EFF * ri) / s_hat
            r_use *= sc
            l_use *= sc
        sols.append(
            solve_position_parametric(
                a_2d[i],
                b_2d[i],
                float(b0),
                r_use,
                l_use,
                r_init=None if r_init_2d is None else r_init_2d[i],
                max_iter=max_iter,
                n_quad=n_quad,
                apply_safeguard=True,
                max_rel_corr=max_rel_corr,
            )
        )
    return ParametricSolution(
        position=np.stack([s.position for s in sols], axis=0),
        converged=np.array([bool(s.converged) for s in sols], dtype=np.bool_),
        n_iters=np.array([int(s.n_iters) for s in sols], dtype=np.int32),
        res_dipole=np.array([float(s.res_dipole) for s in sols], dtype=np.float64),
        res_final=np.array([float(s.res_final) for s in sols], dtype=np.float64),
        valid=np.array([bool(s.valid) for s in sols], dtype=np.bool_),
        used_fallback=np.array([bool(s.used_fallback) for s in sols], dtype=np.bool_),
        restarted=np.array([bool(s.restarted) for s in sols], dtype=np.bool_),
    )


# --------------------------------------------------------------------------- #
# PyTorch Set-Encoder (ленивый импорт torch — физика не зависит от torch)
# --------------------------------------------------------------------------- #
def build_calibrator_net(config: CalibratorNetConfig | None = None):
    """Создать экземпляр ``ParametricCalibratorNet`` (требует установленный ``torch``)."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "Для создания ParametricCalibratorNet требуется PyTorch (`uv pip install torch`)."
        ) from exc

    cfg = config or CalibratorNetConfig()

    class ParametricCalibratorNet(nn.Module):
        """Компактный DeepSets / PointNet set-энкодер для оценки (p1, delta_p2) + дисперсии."""

        def __init__(self, net_cfg: CalibratorNetConfig) -> None:
            super().__init__()
            self.config = net_cfg
            h = int(net_cfg.hidden_dim)
            self.frame_mlp = nn.Sequential(
                nn.Linear(int(net_cfg.input_dim), h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Linear(h, h),
                nn.LayerNorm(h),
                nn.GELU(),
            )
            self.attn_score = nn.Sequential(
                nn.Linear(h, h // 2),
                nn.GELU(),
                nn.Linear(h // 2, 1),
            )
            self.head = nn.Sequential(
                nn.Linear(2 * h, int(net_cfg.head_dim)),
                nn.GELU(),
                nn.Linear(int(net_cfg.head_dim), 4),
            )
            self.register_buffer("feature_mean", torch.zeros(int(net_cfg.input_dim), dtype=torch.float32))
            self.register_buffer("feature_std", torch.ones(int(net_cfg.input_dim), dtype=torch.float32))
            self.register_buffer("prior_var", torch.ones(2, dtype=torch.float32))

        @property
        def prior_var_np(self) -> NDArray[np.float64]:
            return self.prior_var.detach().cpu().numpy().astype(np.float64)

        def set_normalization(
            self,
            mean: NDArray[np.float64],
            std: NDArray[np.float64],
            prior_var: NDArray[np.float64],
        ) -> None:
            std_safe = np.where(std > 1e-6, std, 1.0)
            self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
            self.feature_std.copy_(torch.as_tensor(std_safe, dtype=torch.float32))
            self.prior_var.copy_(torch.as_tensor(np.maximum(prior_var, 1e-6), dtype=torch.float32))

        def forward(
            self, x: "torch.Tensor", mask: "torch.Tensor | None" = None
        ) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            """``x``: ``(B, T, 21)``, ``mask``: ``(B, T)`` bool (True = валидный кадр)."""
            x_norm = (x - self.feature_mean) / self.feature_std
            h = self.frame_mlp(x_norm)  # (B, T, H)

            logits = self.attn_score(h).squeeze(-1)  # (B, T)
            if mask is not None:
                logits = logits.masked_fill(~mask, -1e9)
            weights = torch.softmax(logits, dim=1)  # (B, T)
            pooled_mean = torch.sum(h * weights.unsqueeze(-1), dim=1)  # (B, H)

            if mask is not None:
                h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e9)
                pooled_max = torch.max(h_masked, dim=1).values
            else:
                pooled_max = torch.max(h, dim=1).values

            pooled = torch.cat([pooled_mean, pooled_max], dim=-1)  # (B, 2H)
            raw = self.head(pooled)  # (B, 4)

            mu_p1 = raw[:, 0]
            mu_dp2 = F.softplus(raw[:, 1])
            log_var_p1 = torch.clamp(raw[:, 2], self.config.log_var_min, self.config.log_var_max)
            log_var_dp2 = torch.clamp(raw[:, 3], self.config.log_var_min, self.config.log_var_max)
            return mu_p1, mu_dp2, log_var_p1, log_var_dp2

        def predict_moments_np(
            self, features: NDArray[np.float64]
        ) -> tuple[float, float, float, float]:
            self.eval()
            device = self.feature_mean.device
            x = torch.as_tensor(features, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                mu_p1, mu_dp2, lv_p1, lv_dp2 = self.forward(x)
            return (
                float(mu_p1.item()),
                float(mu_dp2.item()),
                float(torch.exp(lv_p1).item()),
                float(torch.exp(lv_dp2).item()),
            )

    return ParametricCalibratorNet(cfg)


def save_calibrator_checkpoint(
    model: Any,
    path: str | Path,
    *,
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Сохранить чекпоинт калибратора с ``Sigma_0``, ``FEATURE_WHITELIST`` и конфигом."""
    import torch

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "state_dict": state_cpu,
        "config": model.config.to_dict(),
        "feature_whitelist": list(FEATURE_WHITELIST),
        "prior_var": model.prior_var_np.tolist(),
        "extra_meta": extra_meta or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_calibrator_checkpoint(path: str | Path, *, device: str = "cpu") -> tuple[Any, dict[str, Any]]:
    """Загрузить чекпоинт калибратора и проверить совпадение ``FEATURE_WHITELIST``."""
    import torch

    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    saved_wl = tuple(ckpt.get("feature_whitelist", ()))
    if saved_wl != FEATURE_WHITELIST:
        raise ValueError(
            f"Несовместимый FEATURE_WHITELIST в чекпоинте: {saved_wl} != {FEATURE_WHITELIST}"
        )
    cfg = CalibratorNetConfig(**ckpt["config"])
    model = build_calibrator_net(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, dict(ckpt.get("extra_meta", {}))
