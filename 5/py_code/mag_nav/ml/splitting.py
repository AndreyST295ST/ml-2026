"""Group-based Train/Val/Test splits without trajectory or beacon leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import MLConfig


def _group_shuffle_split(
    groups: np.ndarray,
    test_size: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Детерминированное разбиение индексов по непересекающимся группам."""
    unique_groups = np.unique(groups)
    n_groups = unique_groups.size
    if n_groups < 2:
        raise ValueError(f"Для разбиения нужно минимум 2 группы, получено {n_groups}")
    n_test = max(1, int(np.ceil(test_size * n_groups)))
    if n_test >= n_groups:
        n_test = n_groups - 1
    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(unique_groups)
    test_groups = set(perm[:n_test].tolist())
    test_mask = np.isin(groups, list(test_groups))
    train_idx = np.flatnonzero(~test_mask)
    test_idx = np.flatnonzero(test_mask)
    return train_idx, test_idx


def split_dataset(
    aligned_rows: pd.DataFrame,
    split_mode: str = "by_trajectory",
    random_seed: int = 42,
) -> dict[str, np.ndarray]:
    """Вернуть индексы строк Train/Val/Test с непересекающимися группами."""
    if split_mode not in ("by_trajectory", "by_beacon"):
        raise ValueError("split_mode должен быть 'by_trajectory' или 'by_beacon'")
    group_col = "trajectory_id" if split_mode == "by_trajectory" else "beacon_id"
    if group_col not in aligned_rows:
        raise ValueError(f"Нет столбца для группового разбиения: {group_col}")
    groups = aligned_rows[group_col].astype(str).to_numpy()
    unique_groups = np.unique(groups)
    if unique_groups.size < 3:
        raise ValueError(
            f"Для split_mode={split_mode!r} нужно минимум 3 группы {group_col}, "
            f"найдено {unique_groups.size}. Для by_beacon увеличьте n_beacons."
        )
    train_val_idx, test_idx = _group_shuffle_split(
        groups, test_size=0.15, random_seed=random_seed
    )
    # Validation — 15% всей выборки: 0.15 / 0.85 оставшейся доли.
    val_fraction_remaining = 0.15 / 0.85
    local_train, local_val = _group_shuffle_split(
        groups[train_val_idx],
        test_size=val_fraction_remaining,
        random_seed=random_seed + 1,
    )
    train_idx = train_val_idx[local_train]
    val_idx = train_val_idx[local_val]
    output = {"train": train_idx, "val": val_idx, "test": test_idx}

    group_sets = {name: set(groups[idx]) for name, idx in output.items()}
    if group_sets["train"] & group_sets["val"]:
        raise RuntimeError("Утечка групп: пересечение Train и Val")
    if group_sets["train"] & group_sets["test"]:
        raise RuntimeError("Утечка групп: пересечение Train и Test")
    if group_sets["val"] & group_sets["test"]:
        raise RuntimeError("Утечка групп: пересечение Val и Test")
    return output


def split_summary(
    aligned_rows: pd.DataFrame,
    split_indices: dict[str, np.ndarray],
    split_mode: str,
) -> pd.DataFrame:
    """CSV-совместимая сводка размеров выборок и списков групп."""
    group_col = "trajectory_id" if split_mode == "by_trajectory" else "beacon_id"
    rows = []
    for name, idx in split_indices.items():
        part = aligned_rows.iloc[idx]
        rows.append({
            "split": name,
            "n_samples": len(part),
            "n_trajectories": part["trajectory_id"].nunique(),
            "n_beacons": part["beacon_id"].nunique(),
            "group_column": group_col,
            "group_ids": ";".join(sorted(part[group_col].astype(str).unique())),
        })
    return pd.DataFrame(rows)


def split_dataset_from_config(
    aligned_rows: pd.DataFrame, config: MLConfig
) -> dict[str, np.ndarray]:
    return split_dataset(aligned_rows, config.split_mode, config.random_seed)
