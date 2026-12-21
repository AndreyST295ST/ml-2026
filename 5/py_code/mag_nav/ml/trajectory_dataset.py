"""Генератор безразмерных траекторий CrossedSolenoids (2P), кэш бесшумных полей и онлайн-аугментация.

Реализация Задачи 1 Фазы 1:
- сэмплирование маяков по безразмерным группам ``L/(2R)`` и ``s``, масштабирование ``B0``;
- честные сплиты ``by_beacon`` и ``by_geometry_extrap`` (крайние ``L/(2R)`` в hold-out тест);
- 5 режимов траекторий (``rich``, ``straight``, ``local_short``, ``far_only``, ``near_axis``);
- кэширование бесшумных ``(a_true, b_true, r_true)`` в ``.npz`` + ``.json``;
- единая онлайн-аугментация (гауссов шум ``0..5 нТл``, масштаб/смещение, возмущение ``B0`` ±1%);
- замороженный масштаб ``r0`` и канонические целевые метки ``(p1_true, delta_p2_true)``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from ..navigation.parametric_decoder import crossed_solenoids_ab, rl_to_canonical
from .calibrator_features import compute_session_r0, extract_frame_features

__all__ = [
    "TRAJECTORY_REGIMES",
    "BeaconSpec",
    "TrajectoryRecord",
    "NoiseAugmentConfig",
    "TrajectoryCacheConfig",
    "TrajectoryCache",
    "sample_beacons",
    "split_beacons",
    "generate_trajectory_points",
    "augment_trajectory",
    "prepare_trajectory_sample",
    "build_trajectory_cache",
]

TRAJECTORY_REGIMES: tuple[str, ...] = (
    "rich",
    "straight",
    "local_short",
    "far_only",
    "near_axis",
)
RegimeType = Literal["rich", "straight", "local_short", "far_only", "near_axis"]
SplitType = Literal["by_beacon", "by_geometry_extrap"]


@dataclass(frozen=True)
class BeaconSpec:
    """Параметры одного симметричного маяка CrossedSolenoids (2P)."""

    beacon_id: int
    radius: float
    length: float
    s: float
    aspect: float  # L / (2R)
    b0: float


@dataclass(frozen=True)
class TrajectoryRecord:
    """Одна бесшумная траектория в кэше."""

    traj_id: int
    beacon_id: int
    regime: str
    radius: float
    length: float
    s: float
    aspect: float
    b0_true: float
    r_true: NDArray[np.float64]  # (T, 3)
    a_true: NDArray[np.float64]  # (T, 3)
    b_true: NDArray[np.float64]  # (T, 3)


@dataclass(frozen=True)
class NoiseAugmentConfig:
    """Единая шумовая модель для онлайн-аугментации (train и eval)."""

    sigma_min_nT: float = 0.0
    sigma_max_nT: float = 5.0
    fixed_sigma_nT: float | None = None
    rel_scale_std: float = 0.001
    dc_bias_max_nT: float = 0.2
    b0_rel_max: float = 0.01  # ±1% бюджет возмущения паспортной константы B0
    fixed_b0_rel: float | None = None
    eval_clean_augment: bool = False  # True -> отключить scale/bias для чистого eval

    @classmethod
    def stage1_warmup(cls) -> "NoiseAugmentConfig":
        return cls(
            sigma_min_nT=0.0,
            sigma_max_nT=0.5,
            rel_scale_std=0.0,
            dc_bias_max_nT=0.0,
            b0_rel_max=0.0,
        )

    @classmethod
    def stage2_robust(cls) -> "NoiseAugmentConfig":
        return cls(
            sigma_min_nT=0.0,
            sigma_max_nT=5.0,
            rel_scale_std=0.001,
            dc_bias_max_nT=0.2,
            b0_rel_max=0.01,
        )

    @classmethod
    def eval_noiseless(cls, b0_rel: float = 0.0) -> "NoiseAugmentConfig":
        return cls(
            fixed_sigma_nT=0.0,
            rel_scale_std=0.0,
            dc_bias_max_nT=0.0,
            fixed_b0_rel=b0_rel,
            eval_clean_augment=True,
        )

    @classmethod
    def eval_noisy_1nT(cls, b0_rel: float = 0.0) -> "NoiseAugmentConfig":
        return cls(
            fixed_sigma_nT=1.0,
            rel_scale_std=0.0,
            dc_bias_max_nT=0.0,
            fixed_b0_rel=b0_rel,
            eval_clean_augment=True,
        )


@dataclass(frozen=True)
class TrajectoryCacheConfig:
    """Конфигурация генерации кэша траекторий."""

    seed: int = 20260401
    n_beacons: int = 64
    n_trajectories_per_beacon: int = 20
    aspect_min: float = 0.25
    aspect_max: float = 3.0
    s_min: float = 0.05
    s_max: float = 0.50
    n_quad: int = 48
    # Доли 5 режимов траекторий (в сумме 1.0)
    regime_probs: tuple[float, float, float, float, float] = (0.35, 0.25, 0.15, 0.15, 0.10)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["regime_probs"] = list(self.regime_probs)
        return d


def sample_beacons(
    n_beacons: int,
    *,
    seed: int = 20260401,
    aspect_min: float = 0.25,
    aspect_max: float = 3.0,
    s_min: float = 0.05,
    s_max: float = 0.50,
) -> list[BeaconSpec]:
    """Сэмплировать маяки CrossedSolenoids (2P) по безразмерным группам ``(L/(2R), s)``
    с масштабированием ``B0`` в физичный диапазон датчика.
    """
    rng = np.random.default_rng(seed)
    log_a = rng.uniform(np.log(aspect_min), np.log(aspect_max), size=n_beacons)
    log_s = rng.uniform(np.log(s_min), np.log(s_max), size=n_beacons)
    aspects = np.exp(log_a)
    s_vals = np.exp(log_s)
    b0_jitter = rng.uniform(0.5, 2.0, size=n_beacons)

    beacons: list[BeaconSpec] = []
    for i in range(n_beacons):
        a = float(aspects[i])
        s = float(s_vals[i])
        radius = s / float(np.sqrt(1.0 + a * a))
        length = 2.0 * a * radius
        # Масштабируем B0 так, чтобы при rho=5 поле было ~3-10 мкТл, при rho=15 — ~100-350 нТл
        b0 = float(3.0e-4 * (s**3) * b0_jitter[i])
        beacons.append(
            BeaconSpec(
                beacon_id=i,
                radius=radius,
                length=length,
                s=s,
                aspect=a,
                b0=b0,
            )
        )
    return beacons


def split_beacons(
    beacons: list[BeaconSpec],
    split_mode: SplitType,
    *,
    seed: int = 20260401,
) -> dict[str, set[int]]:
    """Разбить маяки на строго непересекающиеся множества ``train / val / test``."""
    n = len(beacons)
    if n < 6:
        raise ValueError(f"Для разбиения нужно минимум 6 маяков, получено {n}")
    rng = np.random.default_rng(seed + 17)

    if split_mode == "by_beacon":
        ids = np.array([b.beacon_id for b in beacons], dtype=int)
        perm = rng.permutation(ids)
        n_test = max(1, int(round(0.15 * n)))
        n_val = max(1, int(round(0.15 * n)))
        test_ids = set(perm[:n_test].tolist())
        val_ids = set(perm[n_test : n_test + n_val].tolist())
        train_ids = set(perm[n_test + n_val :].tolist())
    elif split_mode == "by_geometry_extrap":
        # Крайние значения L/(2R) (самые плоские и самые вытянутые) выносятся в hold-out тест
        ordered = sorted(beacons, key=lambda b: b.aspect)
        n_tail = max(1, int(round(0.10 * n)))
        test_list = ordered[:n_tail] + ordered[-n_tail:]
        middle = ordered[n_tail : n - n_tail]
        mid_ids = np.array([b.beacon_id for b in middle], dtype=int)
        perm = rng.permutation(mid_ids)
        n_val = max(1, int(round(0.18 * len(middle))))
        val_ids = set(perm[:n_val].tolist())
        train_ids = set(perm[n_val:].tolist())
        test_ids = {b.beacon_id for b in test_list}
    else:
        raise ValueError(f"Неизвестный split_mode: {split_mode}")

    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _sample_unit_octant(rng: np.random.Generator, n: int, min_cos: float = 0.08) -> NDArray[np.float64]:
    out = np.empty((n, 3), dtype=np.float64)
    filled = 0
    while filled < n:
        u = np.abs(rng.standard_normal((max((n - filled) * 2, 16), 3)))
        u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-30)
        ok = np.all(u >= min_cos, axis=-1)
        u = u[ok]
        take = min(len(u), n - filled)
        if take > 0:
            out[filled : filled + take] = u[:take]
            filled += take
    return out


def _push_outside_sphere(pts: NDArray[np.float64], min_r: float) -> NDArray[np.float64]:
    p = np.maximum(pts, 1e-4 * min_r)
    r = np.linalg.norm(p, axis=-1, keepdims=True)
    scale = np.where(r < min_r, min_r / np.maximum(r, 1e-30), 1.0)
    return p * scale


def generate_trajectory_points(
    beacon: BeaconSpec,
    regime: RegimeType,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Сгенерировать 3D-траекторию ``(T, 3)`` в 1-м октанте для заданного режима."""
    s = beacon.s
    if regime == "rich":
        t_len = int(rng.integers(32, 129))
        # Лог-равномерное покрытие rho in [1.05, 5.0] с плавным изменением углов
        n_wp = 4
        rhos = np.exp(rng.uniform(np.log(1.06), np.log(5.0), size=n_wp))
        # Гарантируем хотя бы одну ближнюю точку [1.06, 2.0] и одну среднюю [2.2, 5.0]
        rhos[0] = float(np.exp(rng.uniform(np.log(1.06), np.log(1.8))))
        rhos[-1] = float(np.exp(rng.uniform(np.log(2.2), np.log(5.0))))
        if rng.random() < 0.5:
            rhos = rhos[::-1]
        dirs = _sample_unit_octant(rng, n_wp, min_cos=0.08)
        wps = (rhos * s)[:, None] * dirs
        t_wp = np.linspace(0.0, 1.0, n_wp)
        t_eval = np.linspace(0.0, 1.0, t_len)
        pts = np.column_stack([np.interp(t_eval, t_wp, wps[:, ax]) for ax in range(3)])
        return _push_outside_sphere(pts, 1.05 * s)

    if regime == "straight":
        t_len = int(rng.integers(24, 97))
        rhos = np.exp(rng.uniform(np.log(1.15), np.log(6.0), size=2))
        dirs = _sample_unit_octant(rng, 2, min_cos=0.08)
        p0, p1 = rhos[0] * s * dirs[0], rhos[1] * s * dirs[1]
        alpha = np.linspace(0.0, 1.0, t_len)[:, None]
        pts = (1.0 - alpha) * p0[None, :] + alpha * p1[None, :]
        return _push_outside_sphere(pts, 1.05 * s)

    if regime == "local_short":
        t_len = int(rng.integers(8, 25))
        rho0 = float(np.exp(rng.uniform(np.log(1.15), np.log(5.0))))
        d0 = _sample_unit_octant(rng, 1, min_cos=0.10)[0]
        p0 = rho0 * s * d0
        step_dir = rng.standard_normal(3)
        step_dir /= max(float(np.linalg.norm(step_dir)), 1e-12)
        span = float(rng.uniform(0.15, 0.45)) * s
        alpha = np.linspace(-0.5, 0.5, t_len)[:, None]
        pts = p0[None, :] + alpha * span * step_dir[None, :]
        return _push_outside_sphere(pts, 1.05 * s)

    if regime == "far_only":
        t_len = int(rng.integers(16, 65))
        rhos = np.exp(rng.uniform(np.log(5.0), np.log(15.0), size=2))
        dirs = _sample_unit_octant(rng, 2, min_cos=0.08)
        p0, p1 = rhos[0] * s * dirs[0], rhos[1] * s * dirs[1]
        alpha = np.linspace(0.0, 1.0, t_len)[:, None]
        pts = (1.0 - alpha) * p0[None, :] + alpha * p1[None, :]
        return _push_outside_sphere(pts, 5.0 * s)

    if regime == "near_axis":
        t_len = int(rng.integers(16, 65))
        rhos = np.exp(rng.uniform(np.log(1.5), np.log(8.0), size=2))
        mode = int(rng.integers(0, 3))
        dirs = np.zeros((2, 3), dtype=np.float64)
        for k in range(2):
            if mode == 0:
                # Вблизи оси Z
                u = rng.uniform(0.01, 0.12, size=2)
                w = np.sqrt(max(1.0 - float(np.sum(u * u)), 0.01))
                dirs[k] = [u[0], u[1], w]
            elif mode == 1:
                # Вблизи грани z=0
                w = float(rng.uniform(0.01, 0.10))
                ang = float(rng.uniform(0.15, 0.5 * np.pi - 0.15))
                xy = np.sqrt(1.0 - w * w)
                dirs[k] = [xy * np.cos(ang), xy * np.sin(ang), w]
            else:
                # Вблизи грани x=0 или y=0
                small = float(rng.uniform(0.01, 0.10))
                ang = float(rng.uniform(0.15, 0.5 * np.pi - 0.15))
                rem = np.sqrt(1.0 - small * small)
                if rng.random() < 0.5:
                    dirs[k] = [small, rem * np.cos(ang), rem * np.sin(ang)]
                else:
                    dirs[k] = [rem * np.cos(ang), small, rem * np.sin(ang)]
        p0, p1 = rhos[0] * s * dirs[0], rhos[1] * s * dirs[1]
        alpha = np.linspace(0.0, 1.0, t_len)[:, None]
        pts = (1.0 - alpha) * p0[None, :] + alpha * p1[None, :]
        return _push_outside_sphere(pts, 1.05 * s)

    raise ValueError(f"Неизвестный режим траектории: {regime}")


def augment_trajectory(
    a_true: NDArray[np.float64],
    b_true: NDArray[np.float64],
    b0_true: float,
    rng: np.random.Generator,
    noise_cfg: NoiseAugmentConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float, float]:
    """Применить онлайн-аугментацию шума датчика и возмущения паспортной ``B0``.

    Returns
    -------
    (a_meas, b_meas, b0_used, sigma_T)
    """
    if noise_cfg.fixed_sigma_nT is not None:
        sigma_nT = float(noise_cfg.fixed_sigma_nT)
    else:
        sigma_nT = float(rng.uniform(noise_cfg.sigma_min_nT, noise_cfg.sigma_max_nT))
    sigma_T = sigma_nT * 1e-9

    a_m = a_true.copy()
    b_m = b_true.copy()

    if not noise_cfg.eval_clean_augment:
        if noise_cfg.rel_scale_std > 0.0:
            scale = 1.0 + float(rng.normal(0.0, noise_cfg.rel_scale_std))
            a_m *= scale
            b_m *= scale
        if noise_cfg.dc_bias_max_nT > 0.0:
            bias_a = rng.uniform(-noise_cfg.dc_bias_max_nT, noise_cfg.dc_bias_max_nT, size=3) * 1e-9
            bias_b = rng.uniform(-noise_cfg.dc_bias_max_nT, noise_cfg.dc_bias_max_nT, size=3) * 1e-9
            a_m += bias_a[None, :]
            b_m += bias_b[None, :]

    if sigma_T > 0.0:
        a_m += rng.normal(0.0, sigma_T, size=a_m.shape)
        b_m += rng.normal(0.0, sigma_T, size=b_m.shape)

    if noise_cfg.fixed_b0_rel is not None:
        delta_b0 = float(noise_cfg.fixed_b0_rel)
    elif noise_cfg.b0_rel_max > 0.0:
        delta_b0 = float(rng.uniform(-noise_cfg.b0_rel_max, noise_cfg.b0_rel_max))
    else:
        delta_b0 = 0.0
    b0_used = float(b0_true) * (1.0 + delta_b0)
    return a_m, b_m, b0_used, sigma_T


def prepare_trajectory_sample(
    record: TrajectoryRecord,
    rng: np.random.Generator,
    noise_cfg: NoiseAugmentConfig,
    *,
    init_window: int = 16,
) -> dict[str, Any]:
    """Подготовить один обучающий/оценочный сэмпл: признаки (T, 21), r0, цель (p1, delta_p2)."""
    a_m, b_m, b0_used, sigma_T = augment_trajectory(
        record.a_true, record.b_true, record.b0_true, rng, noise_cfg
    )
    r0 = compute_session_r0(a_m, b_m, b0_used, init_window=init_window)
    features = extract_frame_features(a_m, b_m, b0_used, r0)

    # При возмущении B0_used = alpha^3 * B0_true, r0_used = alpha * r0_true.
    # Истинный безразмерный масштаб для B0_true равен R / r0_true = (R * alpha) / r0_used.
    alpha = (b0_used / record.b0_true) ** (1.0 / 3.0)
    r_norm_true = (record.radius * alpha) / r0
    l_norm_true = (record.length * alpha) / r0
    p1_true, dp2_true = rl_to_canonical(r_norm_true, l_norm_true)

    return {
        "features": features,  # (T, 21)
        "target": np.array([p1_true, dp2_true], dtype=np.float64),  # (2,)
        "r0": r0,
        "b0_used": b0_used,
        "sigma_T": sigma_T,
        "a_meas": a_m,
        "b_meas": b_m,
        "record": record,
    }


class TrajectoryCache:
    """Кэш бесшумных траекторий с сохранением/загрузкой в ``.npz`` + ``.json``."""

    def __init__(
        self,
        config: TrajectoryCacheConfig,
        beacons: list[BeaconSpec],
        records: list[TrajectoryRecord],
    ) -> None:
        self.config = config
        self.beacons = beacons
        self.records = records

    def save(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "config": self.config.to_dict(),
            "beacons": [asdict(b) for b in self.beacons],
            "records_meta": [
                {
                    "traj_id": r.traj_id,
                    "beacon_id": r.beacon_id,
                    "regime": r.regime,
                    "radius": r.radius,
                    "length": r.length,
                    "s": r.s,
                    "aspect": r.aspect,
                    "b0_true": r.b0_true,
                    "length_T": int(r.r_true.shape[0]),
                }
                for r in self.records
            ],
        }
        (out_dir / "cache_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        arrays: dict[str, NDArray[np.float64]] = {}
        for r in self.records:
            arrays[f"r_{r.traj_id}"] = r.r_true
            arrays[f"a_{r.traj_id}"] = r.a_true
            arrays[f"b_{r.traj_id}"] = r.b_true
        np.savez_compressed(out_dir / "cache_fields.npz", **arrays)
        return out_dir

    @classmethod
    def load(cls, directory: str | Path) -> "TrajectoryCache":
        in_dir = Path(directory)
        meta = json.loads((in_dir / "cache_meta.json").read_text(encoding="utf-8"))
        cfg_d = dict(meta["config"])
        cfg_d["regime_probs"] = tuple(cfg_d["regime_probs"])
        config = TrajectoryCacheConfig(**cfg_d)
        beacons = [BeaconSpec(**b) for b in meta["beacons"]]
        npz = np.load(in_dir / "cache_fields.npz")
        records: list[TrajectoryRecord] = []
        for rm in meta["records_meta"]:
            tid = int(rm["traj_id"])
            records.append(
                TrajectoryRecord(
                    traj_id=tid,
                    beacon_id=int(rm["beacon_id"]),
                    regime=str(rm["regime"]),
                    radius=float(rm["radius"]),
                    length=float(rm["length"]),
                    s=float(rm["s"]),
                    aspect=float(rm["aspect"]),
                    b0_true=float(rm["b0_true"]),
                    r_true=np.asarray(npz[f"r_{tid}"], dtype=np.float64),
                    a_true=np.asarray(npz[f"a_{tid}"], dtype=np.float64),
                    b_true=np.asarray(npz[f"b_{tid}"], dtype=np.float64),
                )
            )
        return cls(config=config, beacons=beacons, records=records)

    def subset(
        self,
        beacon_ids: set[int],
        *,
        regimes: set[str] | None = None,
    ) -> list[TrajectoryRecord]:
        return [
            r
            for r in self.records
            if r.beacon_id in beacon_ids and (regimes is None or r.regime in regimes)
        ]


def build_trajectory_cache(config: TrajectoryCacheConfig) -> TrajectoryCache:
    """Сгенерировать и предвычислить кэш бесшумных полей ``CrossedSolenoids``."""
    beacons = sample_beacons(
        config.n_beacons,
        seed=config.seed,
        aspect_min=config.aspect_min,
        aspect_max=config.aspect_max,
        s_min=config.s_min,
        s_max=config.s_max,
    )
    rng = np.random.default_rng(config.seed + 101)
    probs = np.asarray(config.regime_probs, dtype=np.float64)
    probs = probs / probs.sum()

    records: list[TrajectoryRecord] = []
    traj_id = 0
    for beacon in beacons:
        # Гарантируем, что у каждого маяка представлены все 5 режимов при n_trajectories >= 5
        if config.n_trajectories_per_beacon >= len(TRAJECTORY_REGIMES):
            chosen: list[str] = list(TRAJECTORY_REGIMES)
            extra = config.n_trajectories_per_beacon - len(TRAJECTORY_REGIMES)
            if extra > 0:
                chosen.extend(
                    rng.choice(TRAJECTORY_REGIMES, size=extra, p=probs).tolist()
                )
            rng.shuffle(chosen)
        else:
            chosen = rng.choice(
                TRAJECTORY_REGIMES, size=config.n_trajectories_per_beacon, p=probs
            ).tolist()

        for regime in chosen:
            pts = generate_trajectory_points(beacon, regime, rng)  # type: ignore[arg-type]
            a_true, b_true = crossed_solenoids_ab(
                pts, beacon.b0, beacon.radius, beacon.length, n_quad=config.n_quad
            )
            records.append(
                TrajectoryRecord(
                    traj_id=traj_id,
                    beacon_id=beacon.beacon_id,
                    regime=regime,
                    radius=beacon.radius,
                    length=beacon.length,
                    s=beacon.s,
                    aspect=beacon.aspect,
                    b0_true=beacon.b0,
                    r_true=pts,
                    a_true=a_true,
                    b_true=b_true,
                )
            )
            traj_id += 1
    return TrajectoryCache(config=config, beacons=beacons, records=records)
