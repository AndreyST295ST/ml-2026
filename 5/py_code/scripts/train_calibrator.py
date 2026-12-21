#!/usr/bin/env python3
"""Фаза 1 (Задача 4): обучение set-энкодера калибратора CrossedSolenoids с 2-стадийным Curriculum.

Функция потерь: гетероскедастический Gaussian NLL по канонической паре (p1, delta_p2)
с ограничением log_var in [-10, 4] (без backprop через LM-декодер).

Стадия 1 (прогрев): rich-траектории с низким шумом -> точная геометрия.
Стадия 2 (робастность): все 5 режимов траекторий + шум 0..5 нТл + масштаб/смещение + B0 ±1%
                        + случайная обрезка префиксов для каузального online-режима.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mag_nav.ml.calibrator import (
    CalibratorNetConfig,
    build_calibrator_net,
    save_calibrator_checkpoint,
)
from mag_nav.ml.calibrator_features import N_FEATURES
from mag_nav.ml.trajectory_dataset import (
    NoiseAugmentConfig,
    SplitType,
    TrajectoryCache,
    TrajectoryCacheConfig,
    TrajectoryRecord,
    build_trajectory_cache,
    prepare_trajectory_sample,
    split_beacons,
)


@dataclass(frozen=True)
class TrainCalibratorConfig:
    """Иммутабельная конфигурация обучения калибратора Фазы 1."""

    seed: int = 20260401
    n_beacons: int = 80
    n_trajectories_per_beacon: int = 20
    stage1_epochs: int = 35
    stage2_epochs: int = 65
    batch_size: int = 32
    lr_stage1: float = 2e-3
    lr_stage2: float = 8e-4
    weight_decay: float = 1e-4
    patience: int = 18
    init_window: int = 16
    hidden_dim: int = 64
    head_dim: int = 64
    causal_prefix_prob: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _collate_padded(samples: list[dict[str, Any]]):
    import torch

    max_t = max(s["features"].shape[0] for s in samples)
    bsz = len(samples)
    x = np.zeros((bsz, max_t, N_FEATURES), dtype=np.float32)
    mask = np.zeros((bsz, max_t), dtype=bool)
    y = np.zeros((bsz, 2), dtype=np.float32)
    for i, s in enumerate(samples):
        t_len = s["features"].shape[0]
        x[i, :t_len] = s["features"].astype(np.float32)
        mask[i, :t_len] = True
        y[i] = s["target"].astype(np.float32)
    return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(y)


def _gaussian_nll_loss(mu_p1, mu_dp2, lv_p1, lv_dp2, y):
    import torch

    err1 = (mu_p1 - y[:, 0]) ** 2
    err2 = (mu_dp2 - y[:, 1]) ** 2
    nll1 = 0.5 * (err1 * torch.exp(-lv_p1) + lv_p1)
    nll2 = 0.5 * (err2 * torch.exp(-lv_dp2) + lv_dp2)
    return torch.mean(nll1 + nll2)


def _compute_train_stats(
    train_records: list[TrajectoryRecord],
    seed: int,
    init_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Оценить feature_mean, feature_std и prior_var Sigma_0 строго по train-сплиту."""
    rng = np.random.default_rng(seed + 555)
    noise_cfg = NoiseAugmentConfig.stage2_robust()
    all_feats = []
    all_targets = []
    for rec in train_records:
        s = prepare_trajectory_sample(rec, rng, noise_cfg, init_window=init_window)
        all_feats.append(s["features"])
        all_targets.append(s["target"])
    f_cat = np.concatenate(all_feats, axis=0)
    t_arr = np.asarray(all_targets, dtype=np.float64)
    feat_mean = np.mean(f_cat, axis=0)
    feat_std = np.std(f_cat, axis=0)
    # Нулевой приор N(0, Sigma_0): второй момент E[y^2] вокруг нуля
    prior_var = np.mean(t_arr**2, axis=0)
    return feat_mean, feat_std, np.maximum(prior_var, 1e-4)


def _sample_epoch_batches(
    records: list[TrajectoryRecord],
    rng: np.random.Generator,
    noise_cfg: NoiseAugmentConfig,
    *,
    batch_size: int,
    init_window: int,
    causal_prefix_prob: float,
    shuffle: bool,
) -> list[list[dict[str, Any]]]:
    order = rng.permutation(len(records)) if shuffle else np.arange(len(records))
    samples = []
    for idx in order:
        rec = records[int(idx)]
        s = prepare_trajectory_sample(rec, rng, noise_cfg, init_window=init_window)
        if causal_prefix_prob > 0.0 and s["features"].shape[0] > 10 and rng.random() < causal_prefix_prob:
            t_cut = int(rng.integers(8, s["features"].shape[0]))
            s["features"] = s["features"][:t_cut]
        samples.append(s)
    return [samples[i : i + batch_size] for i in range(0, len(samples), batch_size)]


def train_single_split(
    cache: TrajectoryCache,
    split_mode: SplitType,
    cfg: TrainCalibratorConfig,
    out_dir: Path,
    *,
    device: str = "cpu",
) -> Path:
    import torch

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed + (1000 if split_mode == "by_geometry_extrap" else 0))

    splits = split_beacons(cache.beacons, split_mode, seed=cfg.seed)
    train_all = cache.subset(splits["train"])
    train_rich = cache.subset(splits["train"], regimes={"rich"})
    val_all = cache.subset(splits["val"])
    if not train_rich:
        train_rich = train_all

    feat_mean, feat_std, prior_var = _compute_train_stats(
        train_all, seed=cfg.seed, init_window=cfg.init_window
    )
    net_cfg = CalibratorNetConfig(hidden_dim=cfg.hidden_dim, head_dim=cfg.head_dim)
    model = build_calibrator_net(net_cfg).to(device)
    model.set_normalization(feat_mean, feat_std, prior_var)

    # Фиксированный val-набор для стабильного early stopping
    val_rng = np.random.default_rng(cfg.seed + 999)
    val_samples = [
        prepare_trajectory_sample(r, val_rng, NoiseAugmentConfig.stage2_robust(), init_window=cfg.init_window)
        for r in val_all
    ]
    val_batches = [
        val_samples[i : i + cfg.batch_size] for i in range(0, len(val_samples), cfg.batch_size)
    ]

    def eval_val_nll() -> tuple[float, float, float]:
        model.eval()
        total_loss = 0.0
        total_n = 0
        err_p1_sq = 0.0
        err_dp2_sq = 0.0
        with torch.no_grad():
            for batch in val_batches:
                xb, mb, yb = _collate_padded(batch)
                xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
                m1, m2, lv1, lv2 = model(xb, mb)
                loss = _gaussian_nll_loss(m1, m2, lv1, lv2, yb)
                bsz = xb.shape[0]
                total_loss += float(loss.item()) * bsz
                err_p1_sq += float(torch.sum((m1 - yb[:, 0]) ** 2).item())
                err_dp2_sq += float(torch.sum((m2 - yb[:, 1]) ** 2).item())
                total_n += bsz
        return (
            total_loss / max(total_n, 1),
            float(np.sqrt(err_p1_sq / max(total_n, 1))),
            float(np.sqrt(err_dp2_sq / max(total_n, 1))),
        )

    history: list[dict[str, float]] = []
    t0 = time.perf_counter()

    # --- Стадия 1: прогрев на rich-траекториях с низким шумом ---
    print(f"\n[{split_mode}] Стадия 1 (прогрев): {cfg.stage1_epochs} эпох, rich-траекторий={len(train_rich)}")
    opt1 = torch.optim.AdamW(model.parameters(), lr=cfg.lr_stage1, weight_decay=cfg.weight_decay)
    for ep in range(1, cfg.stage1_epochs + 1):
        model.train()
        batches = _sample_epoch_batches(
            train_rich,
            rng,
            NoiseAugmentConfig.stage1_warmup(),
            batch_size=cfg.batch_size,
            init_window=cfg.init_window,
            causal_prefix_prob=0.0,
            shuffle=True,
        )
        tr_loss = 0.0
        tr_n = 0
        for batch in batches:
            xb, mb, yb = _collate_padded(batch)
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt1.zero_grad(set_to_none=True)
            m1, m2, lv1, lv2 = model(xb, mb)
            loss = _gaussian_nll_loss(m1, m2, lv1, lv2, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt1.step()
            tr_loss += float(loss.item()) * xb.shape[0]
            tr_n += xb.shape[0]
        tr_loss /= max(tr_n, 1)
        val_nll, val_r1, val_r2 = eval_val_nll()
        history.append(
            {"stage": 1.0, "epoch": float(ep), "train_nll": tr_loss, "val_nll": val_nll, "val_rmse_p1": val_r1, "val_rmse_dp2": val_r2}
        )
        if ep == 1 or ep % 10 == 0 or ep == cfg.stage1_epochs:
            print(f"  S1 ep {ep:3d}/{cfg.stage1_epochs}: train_nll={tr_loss:+.4f}  val_nll={val_nll:+.4f}  rmse(p1)={val_r1:.4f}  rmse(dp2)={val_r2:.4f}")

    # --- Стадия 2: полная смесь 5 режимов + полный шум + B0 ±1% + каузальные префиксы ---
    print(f"[{split_mode}] Стадия 2 (робастность): до {cfg.stage2_epochs} эпох, train={len(train_all)}, val={len(val_all)}")
    opt2 = torch.optim.AdamW(model.parameters(), lr=cfg.lr_stage2, weight_decay=cfg.weight_decay)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(cfg.stage2_epochs, 1), eta_min=1e-5)

    best_val = float("inf")
    best_state = None
    wait = 0
    best_epoch = 0

    for ep in range(1, cfg.stage2_epochs + 1):
        model.train()
        batches = _sample_epoch_batches(
            train_all,
            rng,
            NoiseAugmentConfig.stage2_robust(),
            batch_size=cfg.batch_size,
            init_window=cfg.init_window,
            causal_prefix_prob=cfg.causal_prefix_prob,
            shuffle=True,
        )
        tr_loss = 0.0
        tr_n = 0
        for batch in batches:
            xb, mb, yb = _collate_padded(batch)
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt2.zero_grad(set_to_none=True)
            m1, m2, lv1, lv2 = model(xb, mb)
            loss = _gaussian_nll_loss(m1, m2, lv1, lv2, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            tr_loss += float(loss.item()) * xb.shape[0]
            tr_n += xb.shape[0]
        sched2.step()
        tr_loss /= max(tr_n, 1)
        val_nll, val_r1, val_r2 = eval_val_nll()
        history.append(
            {"stage": 2.0, "epoch": float(ep), "train_nll": tr_loss, "val_nll": val_nll, "val_rmse_p1": val_r1, "val_rmse_dp2": val_r2}
        )
        if val_nll < best_val - 1e-4:
            best_val = val_nll
            best_epoch = ep
            wait = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if ep == 1 or ep % 10 == 0 or wait >= cfg.patience or ep == cfg.stage2_epochs:
            print(f"  S2 ep {ep:3d}/{cfg.stage2_epochs}: train_nll={tr_loss:+.4f}  val_nll={val_nll:+.4f}  rmse(p1)={val_r1:.4f}  rmse(dp2)={val_r2:.4f}  best={best_val:+.4f}")
        if wait >= cfg.patience:
            print(f"  Early stopping на эпохе {ep} (лучшая эпоха S2={best_epoch})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    elapsed = time.perf_counter() - t0
    ckpt_path = out_dir / f"calibrator_{split_mode}.pt"
    save_calibrator_checkpoint(
        model,
        ckpt_path,
        extra_meta={
            "split_mode": split_mode,
            "train_config": cfg.to_dict(),
            "prior_var": prior_var.tolist(),
            "best_stage2_epoch": best_epoch,
            "best_val_nll": best_val,
            "elapsed_seconds": elapsed,
            "n_train_beacons": len(splits["train"]),
            "n_val_beacons": len(splits["val"]),
            "n_test_beacons": len(splits["test"]),
        },
    )
    (out_dir / f"history_{split_mode}.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[{split_mode}] Чекпоинт сохранён: {ckpt_path} ({elapsed:.1f} с, Sigma_0={prior_var.round(4).tolist()})")
    return ckpt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-mode", choices=("by_beacon", "by_geometry_extrap", "both"), default="both")
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--n-beacons", type=int, default=80)
    parser.add_argument("--trajs-per-beacon", type=int, default=20)
    parser.add_argument("--stage1-epochs", type=int, default=35)
    parser.add_argument("--stage2-epochs", type=int, default=65)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "cache")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "artifacts_phase1" / "models")
    parser.add_argument("--rebuild-cache", action="store_true")
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch не установлен. Установите CPU-версию (`uv pip install torch` или `uv sync --extra ml`) и повторите запуск."
        ) from exc

    cfg = TrainCalibratorConfig(
        seed=args.seed,
        n_beacons=args.n_beacons,
        n_trajectories_per_beacon=args.trajs_per_beacon,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
    )

    if (args.cache_dir / "cache_meta.json").exists() and not args.rebuild_cache:
        print(f"Загрузка кэша бесшумных траекторий из {args.cache_dir}...")
        cache = TrajectoryCache.load(args.cache_dir)
    else:
        print(
            f"Генерация кэша бесшумных полей: n_beacons={cfg.n_beacons}, "
            f"trajs_per_beacon={cfg.n_trajectories_per_beacon}..."
        )
        t0 = time.perf_counter()
        cache_cfg = TrajectoryCacheConfig(
            seed=cfg.seed,
            n_beacons=cfg.n_beacons,
            n_trajectories_per_beacon=cfg.n_trajectories_per_beacon,
        )
        cache = build_trajectory_cache(cache_cfg)
        cache.save(args.cache_dir)
        print(f"Кэш сохранён в {args.cache_dir} ({len(cache.records)} траекторий за {time.perf_counter()-t0:.1f} с)")

    splits_to_run: list[SplitType] = (
        ["by_beacon", "by_geometry_extrap"] if args.split_mode == "both" else [args.split_mode]  # type: ignore[list-item]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for sm in splits_to_run:
        train_single_split(cache, sm, cfg, args.out_dir, device=args.device)


if __name__ == "__main__":
    main()
