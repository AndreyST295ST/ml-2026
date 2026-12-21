"""Чистые функции визуализации (``matplotlib``) для результатов ``ml_proto``.

Все функции построения принимают структуры из :mod:`ml_proto.eval_flight` и
возвращают объекты :class:`matplotlib.figure.Figure` (без неявного вызова
``plt.show()``), что позволяет использовать их как в интерактивных скриптах,
так и в headless-режиме (``Agg``) и автотестах.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .eval_flight import FlightEvalResult, SweepResult

AxisLimits3D = tuple[tuple[float, float], tuple[float, float], tuple[float, float]]

# Нижний порог для отображения нулевых/околонулевых ошибок на логарифмической оси
# (применяется исключительно при рендеринге, не изменяя численные метрики).
_LOG_FLOOR: Final[float] = 1e-12


def compute_equal_3d_limits(*arrays: NDArray[np.float64]) -> AxisLimits3D:
    """Вычислить одинаковые кубические пределы осей ``(x, y, z)`` для 3D-графиков."""
    valid_blocks = []
    for arr in arrays:
        a = np.asarray(arr, dtype=np.float64).reshape(-1, 3)
        ok = np.all(np.isfinite(a), axis=1)
        if np.any(ok):
            valid_blocks.append(a[ok])
    if not valid_blocks:
        return ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))

    stacked = np.vstack(valid_blocks)
    low = stacked.min(axis=0)
    high = stacked.max(axis=0)
    center = 0.5 * (low + high)
    half_span = max(float(np.max(high - low)) * 0.55, 1e-2)
    return (
        (float(center[0] - half_span), float(center[0] + half_span)),
        (float(center[1] - half_span), float(center[1] + half_span)),
        (float(center[2] - half_span), float(center[2] + half_span)),
    )


def plot_trajectory_3d(
    result: FlightEvalResult,
    *,
    mode: Literal["baseline", "ml"],
    limits: AxisLimits3D | None = None,
    title: str | None = None,
) -> Figure:
    """3D-график истинной и оценённой траектории с положением маяка."""
    origin = np.asarray(result.source.origin, dtype=np.float64).reshape(3)
    true_abs = result.true_positions + origin

    if mode == "baseline":
        est_abs = result.baseline_positions + origin
        est_color = "#d62728"
        base_lbl = "Диполь + октант" if result.baseline_kind == "octant" else "Диполь (без ML)"
        est_label = f"Оценка без ML ({base_lbl})"
        default_title = f"1. Траектория без ML-корректора (RMS={result.baseline_stats.rms_m:.3e} м)"
    elif mode == "ml":
        est_abs = result.ml_positions + origin
        est_color = "#2ca02c"
        est_label = "Оценка с ML (CatBoost)"
        default_title = f"2. Траектория с ML-корректором (RMS={result.ml_stats.rms_m:.3e} м)"
    else:
        raise ValueError(f"mode должен быть 'baseline' или 'ml', получено {mode!r}")

    if limits is None:
        limits = compute_equal_3d_limits(
            true_abs,
            result.baseline_positions + origin,
            result.ml_positions + origin,
            origin.reshape(1, 3),
        )

    fig = plt.figure(figsize=(8.0, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(
        true_abs[:, 0],
        true_abs[:, 1],
        true_abs[:, 2],
        color="black",
        linewidth=2.2,
        label="Истинная траектория",
    )
    ax.plot(
        est_abs[:, 0],
        est_abs[:, 1],
        est_abs[:, 2],
        color=est_color,
        linewidth=1.7,
        alpha=0.9,
        label=est_label,
    )
    ax.scatter(
        [origin[0]],
        [origin[1]],
        [origin[2]],
        color="#1f77b4",
        s=140,
        marker="*",
        label="Маяк (Solenoid)",
        zorder=10,
    )
    ax.set_xlim(limits[0])
    ax.set_ylim(limits[1])
    ax.set_zlim(limits[2])
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x, м")
    ax.set_ylabel("y, м")
    ax.set_zlabel("z, м")
    ax.set_title(title or default_title)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def _clip_for_log(
    y: NDArray[np.float64],
    mask: NDArray[np.bool_] | None = None,
    *,
    floor: float = _LOG_FLOOR,
) -> NDArray[np.float64]:
    """Подготовить массив для логарифмической оси без искажения исходных данных."""
    arr = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(arr) if mask is None else (mask & np.isfinite(arr))
    return np.where(ok, np.maximum(arr, floor), np.nan)


def plot_abs_error_vs_range(result: FlightEvalResult) -> Figure:
    """График абсолютной ошибки ``||Δp||_2`` (м) от расстояния ``|r|`` (``logy``)."""
    order = np.argsort(result.r_true)
    r = result.r_true[order]
    valid = result.valid[order]

    e_base = _clip_for_log(result.err_baseline[order], valid)
    e_ml = _clip_for_log(result.err_ml[order], valid)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    base_label = (
        "Без ML (диполь + октант)" if result.baseline_kind == "octant" else "Без ML (диполь)"
    )
    ax.plot(r, e_base, color="#d62728", linewidth=1.8, alpha=0.85, label=base_label)
    ax.plot(r, e_ml, color="#2ca02c", linewidth=1.8, alpha=0.95, label="С ML (CatBoost)")
    if result.baseline_kind == "octant":
        e_dip = _clip_for_log(result.err_dipole[order], valid)
        if np.any(np.isfinite(e_dip)) and not np.allclose(
            np.nan_to_num(e_dip), np.nan_to_num(e_base), rtol=1e-6, atol=1e-12
        ):
            ax.plot(
                r,
                e_dip,
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.2,
                alpha=0.65,
                label="Без ML (сырой диполь)",
            )

    if np.any(np.isfinite(e_base)) or np.any(np.isfinite(e_ml)):
        ax.set_yscale("log")
    ax.set_xlabel("Расстояние до маяка |r|, м")
    ax.set_ylabel("Абсолютная ошибка ||Δp||₂, м")
    gain_str = f"{result.improvement_rms:.2f}x" if np.isfinite(result.improvement_rms) else "inf"
    ax.set_title(
        f"3. Абсолютная ошибка vs дальность (σ = {result.sigma:.1e} Тл, "
        f"выигрыш RMS: {gain_str})"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def plot_rel_error_vs_range(result: FlightEvalResult) -> Figure:
    """График относительной ошибки ``||Δp||_2 / |r|`` от ``|r|`` (``logy``)."""
    order = np.argsort(result.r_true)
    r = result.r_true[order]
    valid = result.valid[order]

    e_base = _clip_for_log(result.rel_err_baseline[order], valid)
    e_ml = _clip_for_log(result.rel_err_ml[order], valid)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    base_label = (
        "Без ML (диполь + октант)" if result.baseline_kind == "octant" else "Без ML (диполь)"
    )
    ax.plot(r, e_base, color="#d62728", linewidth=1.8, alpha=0.85, label=base_label)
    ax.plot(r, e_ml, color="#2ca02c", linewidth=1.8, alpha=0.95, label="С ML (CatBoost)")
    if result.baseline_kind == "octant":
        e_dip = _clip_for_log(result.rel_err_dipole[order], valid)
        if np.any(np.isfinite(e_dip)) and not np.allclose(
            np.nan_to_num(e_dip), np.nan_to_num(e_base), rtol=1e-6, atol=1e-12
        ):
            ax.plot(
                r,
                e_dip,
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.2,
                alpha=0.65,
                label="Без ML (сырой диполь)",
            )

    if np.any(np.isfinite(e_base)) or np.any(np.isfinite(e_ml)):
        ax.set_yscale("log")
    ax.set_xlabel("Расстояние до маяка |r|, м")
    ax.set_ylabel("Относительная ошибка ||Δp||₂ / |r|")
    ax.set_title(f"4. Относительная ошибка vs дальность (σ = {result.sigma:.1e} Тл)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    return fig


def create_flight_figures(result: FlightEvalResult) -> dict[str, Figure]:
    """Создать полный набор из 4 графиков оценки одного полёта."""
    origin = np.asarray(result.source.origin, dtype=np.float64).reshape(3)
    limits = compute_equal_3d_limits(
        result.true_positions + origin,
        result.baseline_positions + origin,
        result.ml_positions + origin,
        origin.reshape(1, 3),
    )
    return {
        "trajectory_3d_no_ml": plot_trajectory_3d(result, mode="baseline", limits=limits),
        "trajectory_3d_ml": plot_trajectory_3d(result, mode="ml", limits=limits),
        "abs_error_vs_range": plot_abs_error_vs_range(result),
        "rel_error_vs_range": plot_rel_error_vs_range(result),
    }


def _should_use_logy(values: Sequence[NDArray[np.float64]]) -> bool:
    finite_pos = []
    for arr in values:
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a) & (a > 0.0)]
        if a.size:
            finite_pos.append(a)
    if not finite_pos:
        return False
    all_v = np.concatenate(finite_pos)
    hi = float(all_v.max())
    lo = max(float(all_v.min()), _LOG_FLOOR)
    return bool(hi / lo >= 3.0)


def plot_sweep_metrics(sweep: SweepResult) -> Figure:
    """График зависимости $L_2$ (RMS), $L_\\infty$ (max) и квантилей p50–p95 от параметра."""
    x = sweep.param_values
    l2_base = np.array([p.flight.baseline_stats.rms_m for p in sweep.points], dtype=np.float64)
    l2_ml = np.array([p.flight.ml_stats.rms_m for p in sweep.points], dtype=np.float64)
    linf_base = np.array([p.flight.baseline_stats.max_m for p in sweep.points], dtype=np.float64)
    linf_ml = np.array([p.flight.ml_stats.max_m for p in sweep.points], dtype=np.float64)
    p50_base = np.array([p.flight.baseline_stats.median_m for p in sweep.points], dtype=np.float64)
    p95_base = np.array([p.flight.baseline_stats.p95_m for p in sweep.points], dtype=np.float64)
    p50_ml = np.array([p.flight.ml_stats.median_m for p in sweep.points], dtype=np.float64)
    p95_ml = np.array([p.flight.ml_stats.p95_m for p in sweep.points], dtype=np.float64)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    xlabel = f"{sweep.param_label}, {sweep.param_unit}" if sweep.param_unit else sweep.param_label
    base_lbl = "Без ML (+октант)" if sweep.baseline_kind == "octant" else "Без ML (диполь)"

    # Панель 1: L2 (RMS)
    ax0 = axes[0]
    use_logy_0 = _should_use_logy([l2_base, l2_ml])
    y0_b = _clip_for_log(l2_base) if use_logy_0 else l2_base
    y0_m = _clip_for_log(l2_ml) if use_logy_0 else l2_ml
    ax0.plot(x, y0_b, "o-", color="#d62728", linewidth=1.8, label=base_lbl)
    ax0.plot(x, y0_m, "s-", color="#2ca02c", linewidth=1.8, label="С ML (CatBoost)")
    if use_logy_0:
        ax0.set_yscale("log")
    ax0.set_xlabel(xlabel)
    ax0.set_ylabel("RMS (L₂) ошибки ||Δp||₂, м")
    ax0.set_title("Ошибка L₂ (RMS)")
    ax0.grid(True, which="both", alpha=0.3)
    ax0.legend(loc="best")

    # Панель 2: L_inf (Max)
    ax1 = axes[1]
    use_logy_1 = _should_use_logy([linf_base, linf_ml])
    y1_b = _clip_for_log(linf_base) if use_logy_1 else linf_base
    y1_m = _clip_for_log(linf_ml) if use_logy_1 else linf_ml
    ax1.plot(x, y1_b, "o-", color="#d62728", linewidth=1.8, label=base_lbl)
    ax1.plot(x, y1_m, "s-", color="#2ca02c", linewidth=1.8, label="С ML (CatBoost)")
    if use_logy_1:
        ax1.set_yscale("log")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel("Max (L∞) ошибки ||Δp||₂, м")
    ax1.set_title("Ошибка L∞ (Max)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="best")

    # Панель 3: квантили p50–p95
    ax2 = axes[2]
    use_logy_2 = _should_use_logy([p50_base, p95_base, p50_ml, p95_ml])
    q50_b = _clip_for_log(p50_base) if use_logy_2 else p50_base
    q95_b = _clip_for_log(p95_base) if use_logy_2 else p95_base
    q50_m = _clip_for_log(p50_ml) if use_logy_2 else p50_ml
    q95_m = _clip_for_log(p95_ml) if use_logy_2 else p95_ml
    ax2.plot(x, q50_b, "o--", color="#d62728", linewidth=1.5, label=f"{base_lbl} p50")
    ax2.fill_between(x, q50_b, q95_b, color="#d62728", alpha=0.18, label=f"{base_lbl} p50–p95")
    ax2.plot(x, q50_m, "s-", color="#2ca02c", linewidth=1.5, label="CatBoost p50")
    ax2.fill_between(x, q50_m, q95_m, color="#2ca02c", alpha=0.22, label="CatBoost p50–p95")
    if use_logy_2:
        ax2.set_yscale("log")
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel("Квантили ошибки ||Δp||₂, м")
    ax2.set_title("Распределение ошибок (p50–p95)")
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="best", fontsize=8.5)

    suptitle = f"Параметрический свип: {sweep.param_label} ({sweep.model_mode}-beacon)"
    if sweep.sweep_name == "radius" and sweep.fix_b0 is not None:
        if sweep.fix_b0 and sweep.ref_b0 is not None:
            suptitle += f"  |  B₀ = {sweep.ref_b0:.3e} Тл·м³ (фикс.)"
        else:
            suptitle += "  |  фикс. N, I (перем. B₀)"
    elif sweep.sweep_name == "direction":
        for ax in axes:
            ax.invert_xaxis()
        suptitle += "  [от диагонали к стенке →]"
    fig.suptitle(suptitle, fontsize=12.0)
    fig.tight_layout()
    return fig


def save_figures(
    figures: dict[str, Figure],
    out_dir: str | Path,
    *,
    dpi: int = 150,
    close: bool = False,
) -> dict[str, Path]:
    """Сохранить словарь фигур ``{name: fig}`` в ``out_dir/<name>.png``."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}
    for name, fig in figures.items():
        fname = name if name.endswith(".png") else f"{name}.png"
        path = target / fname
        fig.savefig(path, dpi=dpi)
        saved[name] = path
        if close:
            plt.close(fig)
    return saved
