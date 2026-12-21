"""Вычислительный модуль оценки ML-корректора ближнего поля (``ml_proto``).

Отвечает за:
- загрузку сохранённых моделей CatBoost (single-beacon 18 признаков и
  multi-beacon 23 признака);
- генерацию стандартных траекторий и конфигураций соленоида;
- прогон сценария ``mag_nav.sim.Scenario`` и сравнение оценок без ML
  (сырой диполь и диполь + отражение в 1-й октант) и с ML-корректором;
- расчёт поточечных и агрегированных метрик ($L_2$/RMS, медиана, p95,
  $L_\\infty$/max, относительная ошибка, разбивка по диапазонам $|r|$);
- параметрические 1D-свипы (радиус с поддержкой фиксированного $B_0$,
  длина соленоида, направление в 1-м октанте);
- форматирование сводных таблиц для консоли и сериализацию в JSON.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from mag_nav import GaussianNoise, Scenario, SensorConfig, Solenoid
from mag_nav.sim.trajectory import PlaneName, arc, helix, line

from .features import (
    DEFAULT_SOLENOID_PARAMS,
    FEATURE_NAMES,
    MULTI_FEATURE_NAMES,
    N_MULTI_FEATURES,
    N_SINGLE_FEATURES,
    apply_ml_correction,
    apply_octant_reflection,
    build_features,
)

DEFAULT_R_BINS: tuple[float, ...] = (0.15, 0.25, 0.4, 0.6, 0.9, 1.5)
DIAGONAL_ANGLE_DEG: float = float(np.degrees(np.arcsin(1.0 / np.sqrt(3.0))))  # ~35.264°

BaselineKind = Literal["octant", "dipole"]
ModelMode = Literal["single", "multi"]
WallName = Literal["xy", "xz", "yz"]


class PredictorProtocol(Protocol):
    """Минимальный интерфейс предиктора (CatBoostRegressor или совместимый)."""

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]: ...


@dataclass(frozen=True)
class LoadedModel:
    """Загруженная модель ``ml_proto`` с метаданными признаков."""

    model: PredictorProtocol
    mode: ModelMode
    n_features: int
    feature_names: tuple[str, ...]
    path: Path | None = None
    report: dict[str, Any] | None = None

    @property
    def is_multi_beacon(self) -> bool:
        return self.mode == "multi"


@dataclass(frozen=True)
class ErrorStats:
    """Агрегированные метрики ошибки по траектории."""

    n_valid: int
    n_total: int
    rms_m: float
    mean_m: float
    median_m: float
    p95_m: float
    max_m: float
    rms_rel: float
    median_rel: float
    p95_rel: float
    max_rel: float


@dataclass(frozen=True)
class RangeBinMetrics:
    """Метрики ошибки в одном диапазоне дальности ``[r_min, r_max]``."""

    r_min: float
    r_max: float
    n: int
    dipole_rms_m: float
    octant_rms_m: float
    ml_rms_m: float
    dipole_max_m: float
    octant_max_m: float
    ml_max_m: float
    improvement_vs_dipole: float
    improvement_vs_octant: float


@dataclass(frozen=True)
class FlightEvalResult:
    """Полный результат оценки одного полёта (без ML vs с ML)."""

    source: Solenoid
    model_mode: ModelMode
    model_path: str | None
    sigma: float
    seed: int
    baseline_kind: BaselineKind
    true_positions: NDArray[np.float64]
    dipole_positions: NDArray[np.float64]
    octant_positions: NDArray[np.float64]
    ml_positions: NDArray[np.float64]
    valid: NDArray[np.bool_]
    r_true: NDArray[np.float64]
    delta_dipole: NDArray[np.float64]
    delta_octant: NDArray[np.float64]
    delta_ml: NDArray[np.float64]
    err_dipole: NDArray[np.float64]
    err_octant: NDArray[np.float64]
    err_ml: NDArray[np.float64]
    rel_err_dipole: NDArray[np.float64]
    rel_err_octant: NDArray[np.float64]
    rel_err_ml: NDArray[np.float64]
    dipole_stats: ErrorStats
    octant_stats: ErrorStats
    ml_stats: ErrorStats
    range_bins: tuple[RangeBinMetrics, ...]

    @property
    def baseline_positions(self) -> NDArray[np.float64]:
        return self.octant_positions if self.baseline_kind == "octant" else self.dipole_positions

    @property
    def err_baseline(self) -> NDArray[np.float64]:
        return self.err_octant if self.baseline_kind == "octant" else self.err_dipole

    @property
    def rel_err_baseline(self) -> NDArray[np.float64]:
        return self.rel_err_octant if self.baseline_kind == "octant" else self.rel_err_dipole

    @property
    def baseline_stats(self) -> ErrorStats:
        return self.octant_stats if self.baseline_kind == "octant" else self.dipole_stats

    @property
    def improvement_rms(self) -> float:
        return _safe_ratio(self.baseline_stats.rms_m, self.ml_stats.rms_m)

    @property
    def improvement_max(self) -> float:
        return _safe_ratio(self.baseline_stats.max_m, self.ml_stats.max_m)

    def to_summary_dict(self) -> dict[str, Any]:
        """Сводка результатов, готовая для сериализации в JSON."""
        return {
            "model_path": self.model_path,
            "model_mode": self.model_mode,
            "baseline_kind": self.baseline_kind,
            "sigma_T": float(self.sigma),
            "seed": int(self.seed),
            "beacon": {
                "radius_m": float(self.source.radius),
                "length_m": float(self.source.length),
                "n_turns": int(self.source.n_turns),
                "current_A": float(self.source.current),
                "b0_T_m3": float(self.source.dipole_constant),
                "origin_m": [float(v) for v in self.source.origin],
            },
            "r_min_m": float(np.nanmin(self.r_true)) if self.r_true.size else float("nan"),
            "r_max_m": float(np.nanmax(self.r_true)) if self.r_true.size else float("nan"),
            "metrics": {
                "dipole": asdict(self.dipole_stats),
                "octant": asdict(self.octant_stats),
                "ml": asdict(self.ml_stats),
                "improvement_rms_vs_baseline": self.improvement_rms,
                "improvement_max_vs_baseline": self.improvement_max,
                "improvement_rms_vs_dipole": _safe_ratio(
                    self.dipole_stats.rms_m, self.ml_stats.rms_m
                ),
            },
            "range_bins": [asdict(b) for b in self.range_bins],
        }


@dataclass(frozen=True)
class SweepPointResult:
    """Одна точка параметрического 1D-свипа."""

    param_value: float
    label: str
    flight: FlightEvalResult


@dataclass(frozen=True)
class SweepResult:
    """Результат параметрического 1D-свипа."""

    sweep_name: str
    param_label: str
    param_unit: str
    model_mode: ModelMode
    baseline_kind: BaselineKind
    points: tuple[SweepPointResult, ...]
    warning: str | None = None
    fix_b0: bool | None = None
    ref_b0: float | None = None

    @property
    def param_values(self) -> NDArray[np.float64]:
        return np.array([p.param_value for p in self.points], dtype=np.float64)

    def to_summary_dict(self) -> dict[str, Any]:
        rows = []
        for p in self.points:
            b = p.flight.baseline_stats
            m = p.flight.ml_stats
            d = p.flight.dipole_stats
            rows.append(
                {
                    "param_value": float(p.param_value),
                    "label": p.label,
                    "b0_T_m3": float(p.flight.source.dipole_constant),
                    "current_A": float(p.flight.source.current),
                    "n_valid": int(m.n_valid),
                    "n_total": int(m.n_total),
                    "dipole_rms_m": d.rms_m,
                    "dipole_max_m": d.max_m,
                    "baseline_rms_m": b.rms_m,
                    "baseline_median_m": b.median_m,
                    "baseline_p95_m": b.p95_m,
                    "baseline_max_m": b.max_m,
                    "ml_rms_m": m.rms_m,
                    "ml_median_m": m.median_m,
                    "ml_p95_m": m.p95_m,
                    "ml_max_m": m.max_m,
                    "gain_rms": _safe_ratio(b.rms_m, m.rms_m),
                    "gain_max": _safe_ratio(b.max_m, m.max_m),
                }
            )
        out: dict[str, Any] = {
            "sweep_name": self.sweep_name,
            "param_label": self.param_label,
            "param_unit": self.param_unit,
            "model_mode": self.model_mode,
            "baseline_kind": self.baseline_kind,
            "warning": self.warning,
            "points": rows,
        }
        if self.fix_b0 is not None:
            out["fix_b0"] = bool(self.fix_b0)
        if self.ref_b0 is not None:
            out["ref_b0_T_m3"] = float(self.ref_b0)
        return out


# --------------------------------------------------------------------------- #
# Загрузка модели
# --------------------------------------------------------------------------- #
def resolve_model_path(model_path: str | Path) -> Path:
    """Разрешить путь к файлу ``.cbm`` или директории с моделью."""
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(f"Модель не найдена: {p}")
    if p.is_file():
        return p
    if p.is_dir():
        for candidate in ("model.cbm", "model_multi.cbm"):
            c = p / candidate
            if c.is_file():
                return c
        cbm_files = sorted(p.glob("*.cbm"))
        if len(cbm_files) == 1:
            return cbm_files[0]
        if len(cbm_files) > 1:
            names = ", ".join(f.name for f in cbm_files)
            raise ValueError(
                f"В директории {p} найдено несколько файлов .cbm ({names}). "
                "Укажите путь к конкретному файлу через --model."
            )
        raise FileNotFoundError(
            f"В директории {p} не найден файл модели (ожидался model.cbm или model_multi.cbm)."
        )
    raise FileNotFoundError(f"Некорректный путь к модели: {p}")


def _detect_n_features(model: Any, report: dict[str, Any] | None = None) -> int:
    n_in = getattr(model, "n_features_in_", None)
    if isinstance(n_in, (int, np.integer)) and int(n_in) > 0:
        return int(n_in)

    fnames = getattr(model, "feature_names_", None)
    if fnames is not None and len(fnames) > 0:
        return int(len(fnames))

    get_fi = getattr(model, "get_feature_importance", None)
    if callable(get_fi):
        try:
            fi = get_fi()
            if fi is not None and len(fi) > 0:
                return int(len(fi))
        except Exception:
            pass

    if report and isinstance(report.get("feature_importance"), dict):
        n_rep = len(report["feature_importance"])
        if n_rep > 0:
            return n_rep

    raise ValueError(
        "Не удалось определить число признаков модели. "
        "Убедитесь, что загружена обученная модель CatBoost из ml_proto."
    )


def wrap_predictor(
    predictor: PredictorProtocol,
    *,
    n_features: int | None = None,
    path: Path | None = None,
    report: dict[str, Any] | None = None,
) -> LoadedModel:
    """Обернуть готовый предиктор в :class:`LoadedModel` с проверкой числа признаков."""
    nf = int(n_features) if n_features is not None else _detect_n_features(predictor, report)
    if nf == N_SINGLE_FEATURES:
        mode: ModelMode = "single"
        names = tuple(FEATURE_NAMES)
    elif nf == N_MULTI_FEATURES:
        mode = "multi"
        names = tuple(MULTI_FEATURE_NAMES)
    else:
        raise ValueError(
            f"Неподдерживаемое число признаков модели: {nf}. "
            f"Ожидалось {N_SINGLE_FEATURES} (single-beacon) или {N_MULTI_FEATURES} (multi-beacon)."
        )
    return LoadedModel(
        model=predictor,
        mode=mode,
        n_features=nf,
        feature_names=names,
        path=path,
        report=report,
    )


def load_proto_model(model_path: str | Path) -> LoadedModel:
    """Загрузить модель CatBoost (``.cbm`` или директория с ``model.cbm``)."""
    resolved = resolve_model_path(model_path)
    try:
        from catboost import CatBoostRegressor
    except ImportError as exc:
        raise ImportError(
            "Для загрузки .cbm модели требуется пакет 'catboost'. "
            "Установите зависимости ML (например, через 'uv sync --extra ml')."
        ) from exc

    model = CatBoostRegressor()
    model.load_model(str(resolved))

    report: dict[str, Any] | None = None
    report_path = resolved.parent / "report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report = None

    return wrap_predictor(model, path=resolved, report=report)


# --------------------------------------------------------------------------- #
# Конструкторы маяка, датчика и траекторий
# --------------------------------------------------------------------------- #
def make_solenoid(
    *,
    radius: float = float(DEFAULT_SOLENOID_PARAMS["radius"]),
    length: float = float(DEFAULT_SOLENOID_PARAMS["length"]),
    n_turns: int = int(DEFAULT_SOLENOID_PARAMS["n_turns"]),
    current: float = float(DEFAULT_SOLENOID_PARAMS["current"]),
    origin: ArrayLike = (0.0, 0.0, 0.0),
    n_quad: int = int(DEFAULT_SOLENOID_PARAMS["n_quad"]),
    fixed_b0: float | None = None,
) -> Solenoid:
    """Создать неточечный маяк ``Solenoid`` с дефолтами из ``ml_proto/make_dataset.py``.

    Если передан ``fixed_b0``, маяк создаётся через :meth:`Solenoid.from_b0`
    (ток подбирается автоматически для сохранения заданного ``B0``).
    """
    orig = np.asarray(origin, dtype=np.float64).reshape(3)
    if fixed_b0 is not None:
        return Solenoid.from_b0(
            b0=float(fixed_b0),
            radius=float(radius),
            length=float(length),
            n_turns=int(n_turns),
            origin=orig,
            n_quad=int(n_quad),
        )
    return Solenoid(
        origin=orig,
        n_turns=int(n_turns),
        current=float(current),
        radius=float(radius),
        length=float(length),
        n_quad=int(n_quad),
    )


def make_sensor(
    sigma: float = 1e-9,
    *,
    samples_per_period: int = 64,
    n_periods: int = 4,
) -> tuple[SensorConfig | None, Literal["samples", "none"]]:
    """Сформировать конфигурацию датчика, совпадающую с ``ml_proto/make_dataset.py``."""
    if sigma < 0:
        raise ValueError(f"sigma должна быть >= 0, получено {sigma}")
    if sigma > 0:
        sensor = SensorConfig(
            samples_per_period=int(samples_per_period),
            n_periods=int(n_periods),
            noise=GaussianNoise(sigma=float(sigma)),
            demod_method="lstsq",
            with_dc=True,
        )
        return sensor, "samples"
    return None, "none"


def direction_vector_first_octant(
    angle_to_wall_deg: float,
    *,
    wall: WallName = "xy",
) -> NDArray[np.float64]:
    """Единичный вектор направления в 1-м октанте по углу к выбранной стенке.

    При ``angle_to_wall_deg == arcsin(1/sqrt(3)) ≈ 35.264°`` даёт точную
    диагональ октанта ``(1, 1, 1) / sqrt(3)``. При уменьшении угла вектор
    приближается к выбранной координатной плоскости (``xy``: ``z -> 0``,
    ``xz``: ``y -> 0``, ``yz``: ``x -> 0``).
    """
    if not (0.0 < angle_to_wall_deg < 90.0):
        raise ValueError(f"angle_to_wall_deg должен быть в (0, 90), получено {angle_to_wall_deg}")
    s = math.sin(math.radians(angle_to_wall_deg))
    c_half = math.sqrt(max(0.0, 1.0 - s * s) / 2.0)
    if wall == "xy":
        vec = np.array([c_half, c_half, s], dtype=np.float64)
    elif wall == "xz":
        vec = np.array([c_half, s, c_half], dtype=np.float64)
    elif wall == "yz":
        vec = np.array([s, c_half, c_half], dtype=np.float64)
    else:
        raise ValueError(f"Неизвестная стенка октанта: {wall!r} (ожидалось 'xy', 'xz' или 'yz')")
    return vec / np.linalg.norm(vec)


def build_trajectory(
    kind: Literal["line", "arc", "helix", "radial"] = "line",
    *,
    n_points: int = 150,
    start: ArrayLike = (1.0, 0.8, 0.6),
    end: ArrayLike = (0.18, 0.14, 0.12),
    center: ArrayLike = (0.0, 0.0, 0.0),
    arc_radius: float = 0.6,
    start_angle_deg: float = 15.0,
    end_angle_deg: float = 75.0,
    plane: PlaneName = "xy",
    fixed_offset: float = 0.3,
    axis_dir: ArrayLike = (0.0, 0.0, 1.0),
    helix_radius: float = 0.15,
    pitch: float = 0.4,
    helix_turns: float = 1.5,
    r_min: float = 0.15,
    r_max: float = 1.5,
    azimuth_deg: float = 45.0,
    elevation_deg: float = DIAGONAL_ANGLE_DEG,
    origin: ArrayLike = (0.0, 0.0, 0.0),
) -> NDArray[np.float64]:
    """Построить 3D-траекторию одного из поддерживаемых типов."""
    o = np.asarray(origin, dtype=np.float64).reshape(3)
    if kind == "line":
        pts = line(start, end, n_points)
    elif kind == "arc":
        pts = arc(
            center=center,
            radius=arc_radius,
            start_angle=math.radians(start_angle_deg),
            end_angle=math.radians(end_angle_deg),
            n=n_points,
            plane=plane,
            fixed_offset=fixed_offset,
        )
    elif kind == "helix":
        pts = helix(
            start=start,
            axis_dir=axis_dir,
            radius=helix_radius,
            pitch=pitch,
            n_turns=helix_turns,
            n=n_points,
        )
    elif kind == "radial":
        el = math.radians(elevation_deg)
        az = math.radians(azimuth_deg)
        d = np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=np.float64,
        )
        pts = line(d * float(r_max), d * float(r_min), n_points)
    else:
        raise ValueError(f"Неизвестный тип траектории: {kind!r}")
    return pts + o


# --------------------------------------------------------------------------- #
# Расчёт метрик и оценка полёта
# --------------------------------------------------------------------------- #
def _safe_ratio(num: float, den: float) -> float:
    if not (math.isfinite(num) and math.isfinite(den)):
        return float("nan")
    if den <= 0.0:
        return float("inf") if num > 0.0 else 1.0
    return float(num / den)


def _rms(values: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.mean(values**2))) if values.size else float("nan")


def compute_error_stats(
    err_abs: NDArray[np.float64],
    err_rel: NDArray[np.float64],
    mask: NDArray[np.bool_],
) -> ErrorStats:
    """Посчитать агрегированные метрики ($L_2$, медиана, p95, $L_\\infty$, отн.)."""
    n_total = int(err_abs.size)
    ok = mask & np.isfinite(err_abs) & np.isfinite(err_rel)
    e = err_abs[ok]
    er = err_rel[ok]
    n_valid = int(e.size)
    if n_valid == 0:
        nan = float("nan")
        return ErrorStats(
            n_valid=0,
            n_total=n_total,
            rms_m=nan,
            mean_m=nan,
            median_m=nan,
            p95_m=nan,
            max_m=nan,
            rms_rel=nan,
            median_rel=nan,
            p95_rel=nan,
            max_rel=nan,
        )
    return ErrorStats(
        n_valid=n_valid,
        n_total=n_total,
        rms_m=_rms(e),
        mean_m=float(np.mean(e)),
        median_m=float(np.median(e)),
        p95_m=float(np.percentile(e, 95)),
        max_m=float(np.max(e)),
        rms_rel=_rms(er),
        median_rel=float(np.median(er)),
        p95_rel=float(np.percentile(er, 95)),
        max_rel=float(np.max(er)),
    )


def compute_range_bins(
    r_true: NDArray[np.float64],
    err_dipole: NDArray[np.float64],
    err_octant: NDArray[np.float64],
    err_ml: NDArray[np.float64],
    valid: NDArray[np.bool_],
    *,
    r_bins: Sequence[float] | None = None,
) -> tuple[RangeBinMetrics, ...]:
    """Разбивка метрик по диапазонам дальности ``|r|``."""
    ok = valid & np.isfinite(r_true) & np.isfinite(err_dipole) & np.isfinite(err_octant) & np.isfinite(err_ml)
    if not np.any(ok):
        return ()

    rv = r_true[ok]
    ed = err_dipole[ok]
    eo = err_octant[ok]
    em = err_ml[ok]

    if r_bins is not None:
        edges = np.asarray(r_bins, dtype=np.float64)
    else:
        default_edges = np.asarray(DEFAULT_R_BINS, dtype=np.float64)
        in_default = (rv >= default_edges[0]) & (rv <= default_edges[-1])
        counts = np.histogram(rv[in_default], bins=default_edges)[0]
        if in_default.mean() >= 0.8 and int(np.count_nonzero(counts)) >= 2:
            edges = default_edges
        else:
            lo, hi = float(rv.min()), float(rv.max())
            if hi - lo < 1e-9:
                edges = np.array([lo, hi + 1e-6], dtype=np.float64)
            else:
                edges = np.linspace(lo, hi, 6, dtype=np.float64)

    out: list[RangeBinMetrics] = []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == len(edges) - 2:
            m = (rv >= lo) & (rv <= hi)
        else:
            m = (rv >= lo) & (rv < hi)
        n_bin = int(np.count_nonzero(m))
        if n_bin == 0:
            continue
        d_rms = _rms(ed[m])
        o_rms = _rms(eo[m])
        m_rms = _rms(em[m])
        out.append(
            RangeBinMetrics(
                r_min=lo,
                r_max=hi,
                n=n_bin,
                dipole_rms_m=d_rms,
                octant_rms_m=o_rms,
                ml_rms_m=m_rms,
                dipole_max_m=float(np.max(ed[m])),
                octant_max_m=float(np.max(eo[m])),
                ml_max_m=float(np.max(em[m])),
                improvement_vs_dipole=_safe_ratio(d_rms, m_rms),
                improvement_vs_octant=_safe_ratio(o_rms, m_rms),
            )
        )
    return tuple(out)


def evaluate_flight(
    loaded_model: LoadedModel,
    source: Solenoid,
    trajectory: ArrayLike,
    *,
    sigma: float = 1e-9,
    seed: int = 42,
    baseline_kind: BaselineKind = "octant",
    r_bins: Sequence[float] | None = None,
    samples_per_period: int = 64,
    n_periods: int = 4,
) -> FlightEvalResult:
    """Прогнать симуляцию одного полёта и оценить ошибку без ML и с ML."""
    pts = np.asarray(trajectory, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 1:
        raise ValueError(f"trajectory должна иметь форму (n, 3), получено {pts.shape}")

    sensor, inject_mode = make_sensor(
        sigma, samples_per_period=samples_per_period, n_periods=n_periods
    )
    sim_res = Scenario(
        source=source,
        trajectory=pts,
        sensor=sensor,
        inject_at=inject_mode,
        seed=int(seed),
    ).run()

    X, p_dip, valid = build_features(
        sim_res.a_meas,
        sim_res.b_meas,
        source,
        multi_beacon=loaded_model.is_multi_beacon,
    )

    p_true = sim_res.true_positions
    p_oct = apply_octant_reflection(p_dip)
    p_ml = np.full_like(p_dip, np.nan, dtype=np.float64)
    if np.any(valid):
        raw_pred = np.asarray(loaded_model.model.predict(X[valid]), dtype=np.float64)
        if raw_pred.ndim == 1:
            raw_pred = raw_pred.reshape(-1, 3)
        if raw_pred.shape != (int(np.count_nonzero(valid)), 3):
            raise ValueError(
                f"Модель вернула предсказания формы {raw_pred.shape}, "
                f"ожидалось ({int(np.count_nonzero(valid))}, 3)."
            )
        p_ml[valid] = apply_ml_correction(p_dip[valid], raw_pred)

    r_true = np.linalg.norm(p_true, axis=1)
    delta_dip = p_dip - p_true
    delta_oct = p_oct - p_true
    delta_ml = p_ml - p_true

    err_dip = np.linalg.norm(delta_dip, axis=1)
    err_oct = np.linalg.norm(delta_oct, axis=1)
    err_ml = np.linalg.norm(delta_ml, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rel_dip = err_dip / r_true
        rel_oct = err_oct / r_true
        rel_ml = err_ml / r_true

    dip_stats = compute_error_stats(err_dip, rel_dip, valid)
    oct_stats = compute_error_stats(err_oct, rel_oct, valid)
    ml_stats = compute_error_stats(err_ml, rel_ml, valid)
    bins = compute_range_bins(r_true, err_dip, err_oct, err_ml, valid, r_bins=r_bins)

    return FlightEvalResult(
        source=source,
        model_mode=loaded_model.mode,
        model_path=str(loaded_model.path) if loaded_model.path is not None else None,
        sigma=float(sigma),
        seed=int(seed),
        baseline_kind=baseline_kind,
        true_positions=p_true,
        dipole_positions=p_dip,
        octant_positions=p_oct,
        ml_positions=p_ml,
        valid=valid,
        r_true=r_true,
        delta_dipole=delta_dip,
        delta_octant=delta_oct,
        delta_ml=delta_ml,
        err_dipole=err_dip,
        err_octant=err_oct,
        err_ml=err_ml,
        rel_err_dipole=rel_dip,
        rel_err_octant=rel_oct,
        rel_err_ml=rel_ml,
        dipole_stats=dip_stats,
        octant_stats=oct_stats,
        ml_stats=ml_stats,
        range_bins=bins,
    )


# --------------------------------------------------------------------------- #
# Параметрические 1D-свипы
# --------------------------------------------------------------------------- #
def run_radius_sweep(
    loaded_model: LoadedModel,
    radii: Sequence[float],
    trajectory: ArrayLike,
    *,
    base_radius: float = float(DEFAULT_SOLENOID_PARAMS["radius"]),
    length: float = float(DEFAULT_SOLENOID_PARAMS["length"]),
    n_turns: int = int(DEFAULT_SOLENOID_PARAMS["n_turns"]),
    current: float = float(DEFAULT_SOLENOID_PARAMS["current"]),
    fix_b0: bool = True,
    sigma: float = 1e-9,
    seed: int = 42,
    baseline_kind: BaselineKind = "octant",
) -> SweepResult:
    """1D-свип по радиусу соленоида при фиксированных остальных параметрах.

    При ``fix_b0=True`` опорная константа ``B0`` вычисляется по базовым
    параметрам ``(base_radius, length, n_turns, current)`` и удерживается
    постоянной через :meth:`Solenoid.from_b0`, чтобы изолировать геометрию
    ближнего поля от изменения SNR.
    """
    warning: str | None = None
    if not loaded_model.is_multi_beacon:
        warning = (
            "Внимание: передана single-beacon модель (18 признаков). "
            "Свип по радиусу маяка выполняется как тест чувствительности/обобщения."
        )
    ref_b0: float | None = None
    if fix_b0:
        ref_b0 = float(
            make_solenoid(
                radius=base_radius,
                length=length,
                n_turns=n_turns,
                current=current,
            ).dipole_constant
        )

    points: list[SweepPointResult] = []
    for idx, r_val in enumerate(radii):
        src = make_solenoid(
            radius=float(r_val),
            length=length,
            n_turns=n_turns,
            current=current,
            fixed_b0=ref_b0,
        )
        fl = evaluate_flight(
            loaded_model,
            src,
            trajectory,
            sigma=sigma,
            seed=seed + idx,
            baseline_kind=baseline_kind,
        )
        points.append(
            SweepPointResult(param_value=float(r_val), label=f"R={float(r_val):.4f} м", flight=fl)
        )
    return SweepResult(
        sweep_name="radius",
        param_label="Радиус соленоида R",
        param_unit="м",
        model_mode=loaded_model.mode,
        baseline_kind=baseline_kind,
        points=tuple(points),
        warning=warning,
        fix_b0=bool(fix_b0),
        ref_b0=ref_b0,
    )


def run_length_sweep(
    loaded_model: LoadedModel,
    lengths: Sequence[float],
    trajectory: ArrayLike,
    *,
    radius: float = float(DEFAULT_SOLENOID_PARAMS["radius"]),
    n_turns: int = int(DEFAULT_SOLENOID_PARAMS["n_turns"]),
    current: float = float(DEFAULT_SOLENOID_PARAMS["current"]),
    sigma: float = 1e-9,
    seed: int = 42,
    baseline_kind: BaselineKind = "octant",
) -> SweepResult:
    """1D-свип по длине соленоида при фиксированных остальных параметрах."""
    warning: str | None = None
    if not loaded_model.is_multi_beacon:
        warning = (
            "Внимание: передана single-beacon модель (18 признаков). "
            "Свип по длине маяка выполняется как тест чувствительности/обобщения."
        )
    points: list[SweepPointResult] = []
    for idx, l_val in enumerate(lengths):
        src = make_solenoid(radius=radius, length=float(l_val), n_turns=n_turns, current=current)
        fl = evaluate_flight(
            loaded_model,
            src,
            trajectory,
            sigma=sigma,
            seed=seed + idx,
            baseline_kind=baseline_kind,
        )
        points.append(
            SweepPointResult(param_value=float(l_val), label=f"L={float(l_val):.4f} м", flight=fl)
        )
    return SweepResult(
        sweep_name="length",
        param_label="Длина соленоида L",
        param_unit="м",
        model_mode=loaded_model.mode,
        baseline_kind=baseline_kind,
        points=tuple(points),
        warning=warning,
    )


def run_direction_sweep(
    loaded_model: LoadedModel,
    angles_deg: Sequence[float],
    source: Solenoid,
    *,
    wall: WallName = "xy",
    r_min: float = 0.18,
    r_max: float = 1.4,
    n_points: int = 120,
    sigma: float = 1e-9,
    seed: int = 42,
    baseline_kind: BaselineKind = "octant",
) -> SweepResult:
    """1D-свип по направлению луча в 1-м октанте: от диагонали к стенке ``wall``."""
    points: list[SweepPointResult] = []
    origin = np.asarray(source.origin, dtype=np.float64).reshape(3)
    for idx, ang in enumerate(angles_deg):
        d = direction_vector_first_octant(float(ang), wall=wall)
        traj = line(d * float(r_max), d * float(r_min), int(n_points)) + origin
        fl = evaluate_flight(
            loaded_model,
            source,
            traj,
            sigma=sigma,
            seed=seed + idx,
            baseline_kind=baseline_kind,
        )
        points.append(
            SweepPointResult(
                param_value=float(ang),
                label=f"α={float(ang):.1f}° ({wall})",
                flight=fl,
            )
        )
    return SweepResult(
        sweep_name="direction",
        param_label=f"Угол к плоскости {wall.upper()}",
        param_unit="°",
        model_mode=loaded_model.mode,
        baseline_kind=baseline_kind,
        points=tuple(points),
        warning=None,
    )


# --------------------------------------------------------------------------- #
# Консольное форматирование
# --------------------------------------------------------------------------- #
def _fmt_sci(val: float) -> str:
    if not math.isfinite(val):
        return "   n/a   "
    return f"{val:.3e}"


def _fmt_gain(val: float) -> str:
    if math.isnan(val):
        return "   n/a"
    if math.isinf(val):
        return "   inf"
    return f"{val:6.2f}x"


def _ascii_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def _sep(ch: str = "─", mid: str = "┼") -> str:
        return mid.join(ch * (w + 2) for w in widths)

    def _fmt_row(cells: Sequence[str]) -> str:
        parts = [
            cells[i].ljust(widths[i]) if i == 0 else cells[i].rjust(widths[i])
            for i in range(len(cells))
        ]
        return "│ " + " │ ".join(parts) + " │"

    lines = [_sep(), _fmt_row(headers), _sep()]
    for row in rows:
        lines.append(_fmt_row(row))
    lines.append(_sep())
    return "\n".join(lines)


def format_flight_summary(result: FlightEvalResult) -> str:
    """Сформировать консольную сводку метрик одного полёта и разбивку по ``|r|``."""
    d, o, m = result.dipole_stats, result.octant_stats, result.ml_stats
    b = result.baseline_stats
    base_tag = "+октант" if result.baseline_kind == "octant" else "диполь"

    r_lo = float(np.nanmin(result.r_true)) if result.r_true.size else float("nan")
    r_hi = float(np.nanmax(result.r_true)) if result.r_true.size else float("nan")

    lines = [
        "═" * 78,
        "  ОЦЕНКА ПОЛЁТА — ML-КОРРЕКТОР БЛИЖНЕГО ПОЛЯ (ml_proto)",
        "═" * 78,
        f"  Модель   : {result.model_path or '<in-memory>'} ({result.model_mode}-beacon)",
        f"  Соленоид : R={result.source.radius:.4g} м, L={result.source.length:.4g} м, "
        f"N={result.source.n_turns}, I={result.source.current:.4g} А, "
        f"B0={result.source.dipole_constant:.3e} Тл·м³",
        f"  Симуляция: точек={m.n_valid}/{m.n_total} валидных, |r|∈[{r_lo:.3f}, {r_hi:.3f}] м, "
        f"sigma={result.sigma:.1e} Тл, seed={result.seed}",
        "",
    ]

    summary_rows = [
        [
            "RMS (L2), м",
            _fmt_sci(d.rms_m),
            _fmt_sci(o.rms_m),
            _fmt_sci(m.rms_m),
            _fmt_gain(_safe_ratio(b.rms_m, m.rms_m)),
        ],
        [
            "Медиана, м",
            _fmt_sci(d.median_m),
            _fmt_sci(o.median_m),
            _fmt_sci(m.median_m),
            _fmt_gain(_safe_ratio(b.median_m, m.median_m)),
        ],
        [
            "p95, м",
            _fmt_sci(d.p95_m),
            _fmt_sci(o.p95_m),
            _fmt_sci(m.p95_m),
            _fmt_gain(_safe_ratio(b.p95_m, m.p95_m)),
        ],
        [
            "Max (L∞), м",
            _fmt_sci(d.max_m),
            _fmt_sci(o.max_m),
            _fmt_sci(m.max_m),
            _fmt_gain(_safe_ratio(b.max_m, m.max_m)),
        ],
        [
            "RMS отн. (Δp/r)",
            _fmt_sci(d.rms_rel),
            _fmt_sci(o.rms_rel),
            _fmt_sci(m.rms_rel),
            _fmt_gain(_safe_ratio(b.rms_rel, m.rms_rel)),
        ],
        [
            "Медиана отн.",
            _fmt_sci(d.median_rel),
            _fmt_sci(o.median_rel),
            _fmt_sci(m.median_rel),
            _fmt_gain(_safe_ratio(b.median_rel, m.median_rel)),
        ],
        [
            "Max отн.",
            _fmt_sci(d.max_rel),
            _fmt_sci(o.max_rel),
            _fmt_sci(m.max_rel),
            _fmt_gain(_safe_ratio(b.max_rel, m.max_rel)),
        ],
    ]
    lines.append(
        _ascii_table(
            ["Метрика", "Диполь", "+Октант", "CatBoost", f"Выигрыш ({base_tag})"],
            summary_rows,
        )
    )

    if result.range_bins:
        lines.append("")
        lines.append("  Разбивка по дальности |r|:")
        bin_rows = [
            [
                f"[{rb.r_min:.2f}, {rb.r_max:.2f}]",
                str(rb.n),
                _fmt_sci(rb.dipole_rms_m),
                _fmt_sci(rb.octant_rms_m),
                _fmt_sci(rb.ml_rms_m),
                _fmt_gain(
                    rb.improvement_vs_octant
                    if result.baseline_kind == "octant"
                    else rb.improvement_vs_dipole
                ),
            ]
            for rb in result.range_bins
        ]
        lines.append(
            _ascii_table(
                ["|r|, м", "n", "Диполь RMS", "+Октант RMS", "CatBoost RMS", "Выигрыш"],
                bin_rows,
            )
        )

    lines.append("═" * 78)
    return "\n".join(lines)


def format_sweep_table(sweep: SweepResult) -> str:
    """Сформировать компактную консольную таблицу по всем точкам свипа."""
    base_name = "+октант" if sweep.baseline_kind == "octant" else "диполь"
    show_b0 = sweep.sweep_name == "radius"
    header_suffix = ""
    if show_b0 and sweep.fix_b0 is not None:
        if sweep.fix_b0 and sweep.ref_b0 is not None:
            header_suffix = f" | B0=фикс. ({sweep.ref_b0:.3e} Тл·м³)"
        else:
            header_suffix = " | B0=перем. (фикс. N, I)"

    line_len = 100 if show_b0 else 88
    lines = [
        "═" * line_len,
        f"  СВИП: {sweep.param_label} ({sweep.sweep_name}) | модель: {sweep.model_mode}-beacon | "
        f"база: {base_name}{header_suffix}",
        "═" * line_len,
    ]
    if sweep.warning:
        lines.append(f"  {sweep.warning}")
        lines.append("")

    headers = [sweep.param_label]
    if show_b0:
        headers.append("B0, Тл·м³")
    headers.extend(["valid", "L2 без ML", "L2 с ML", "Выигр. L2", "L∞ без ML", "L∞ с ML", "Выигр. L∞"])

    rows = []
    for p in sweep.points:
        b = p.flight.baseline_stats
        m = p.flight.ml_stats
        row = [f"{p.param_value:.4g} {sweep.param_unit}".strip()]
        if show_b0:
            row.append(_fmt_sci(float(p.flight.source.dipole_constant)))
        row.extend(
            [
                f"{m.n_valid}/{m.n_total}",
                _fmt_sci(b.rms_m),
                _fmt_sci(m.rms_m),
                _fmt_gain(_safe_ratio(b.rms_m, m.rms_m)),
                _fmt_sci(b.max_m),
                _fmt_sci(m.max_m),
                _fmt_gain(_safe_ratio(b.max_m, m.max_m)),
            ]
        )
        rows.append(row)

    lines.append(_ascii_table(headers, rows))
    lines.append("═" * line_len)
    return "\n".join(lines)
