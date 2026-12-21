#!/usr/bin/env python3
"""Параметрический 1D-анализ по маякам и направлениям траекторий для ``ml_proto``.

Пример запуска:
    uv run scripts/sweep_proto.py --model ml_proto/results/sigma1nT --sweep all --out-dir out/sweep
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_proto.eval_flight import (
    DIAGONAL_ANGLE_DEG,
    SweepResult,
    build_trajectory,
    format_sweep_table,
    load_proto_model,
    make_solenoid,
    run_direction_sweep,
    run_length_sweep,
    run_radius_sweep,
)
from ml_proto.features import DEFAULT_SOLENOID_PARAMS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Параметрические 1D-свипы по радиусу, длине маяка и направлению траектории (ml_proto).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--model",
        required=True,
        help="Путь к файлу модели .cbm или директории с model.cbm / model_multi.cbm.",
    )
    ap.add_argument(
        "--sweep",
        choices=["radius", "length", "direction", "all"],
        default="all",
        help="Режим параметрического свипа.",
    )
    ap.add_argument(
        "--n-steps",
        type=int,
        default=7,
        help="Число точек в каждом 1D-свипе.",
    )

    beacon = ap.add_argument_group("Базовые параметры маяка (фиксированы вне активного свипа)")
    beacon.add_argument(
        "--radius",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["radius"]),
        help="Базовый радиус соленоида, м (также задаёт опорное B0 при --fix-b0).",
    )
    beacon.add_argument(
        "--length",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["length"]),
        help="Базовая длина соленоида, м.",
    )
    beacon.add_argument(
        "--turns",
        type=int,
        default=int(DEFAULT_SOLENOID_PARAMS["n_turns"]),
        help="Число витков соленоида.",
    )
    beacon.add_argument(
        "--current",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["current"]),
        help="Ток в катушке, А.",
    )
    beacon.add_argument(
        "--fix-b0",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Фиксировать дипольную константу B0 в свипе по радиусу через Solenoid.from_b0 "
            "(изолирует геометрию ближнего поля от роста SNR). Для переменного B0 укажите --no-fix-b0."
        ),
    )

    ranges = ap.add_argument_group("Диапазоны варьирования параметров")
    ranges.add_argument(
        "--radius-range",
        nargs=2,
        type=float,
        default=[0.02, 0.08],
        metavar=("R_MIN", "R_MAX"),
        help="Диапазон радиуса соленоида для --sweep radius, м.",
    )
    ranges.add_argument(
        "--length-range",
        nargs=2,
        type=float,
        default=[0.04, 0.16],
        metavar=("L_MIN", "L_MAX"),
        help="Диапазон длины соленоида для --sweep length, м.",
    )
    ranges.add_argument(
        "--angle-range",
        nargs=2,
        type=float,
        default=[DIAGONAL_ANGLE_DEG, 5.0],
        metavar=("ANG_START", "ANG_END"),
        help="Диапазон угла к стенке октанта (от диагонали ~35.26° к стенке), град.",
    )
    ranges.add_argument(
        "--wall",
        choices=["xy", "xz", "yz"],
        default="xy",
        help="Целевая координатная плоскость для --sweep direction.",
    )

    traj = ap.add_argument_group("Траектория и симуляция")
    traj.add_argument("--n-points", type=int, default=120, help="Число точек на траектории.")
    traj.add_argument(
        "--r-min",
        type=float,
        default=0.18,
        help="Минимальная дальность луча (для direction-свипа), м.",
    )
    traj.add_argument(
        "--r-max",
        type=float,
        default=1.4,
        help="Максимальная дальность луча (для direction-свипа), м.",
    )
    traj.add_argument(
        "--start",
        nargs=3,
        type=float,
        default=[1.0, 0.8, 0.6],
        metavar=("X", "Y", "Z"),
        help="Начало траектории для radius/length свипов, м.",
    )
    traj.add_argument(
        "--end",
        nargs=3,
        type=float,
        default=[0.18, 0.14, 0.12],
        metavar=("X", "Y", "Z"),
        help="Конец траектории для radius/length свипов, м.",
    )
    traj.add_argument(
        "--sigma",
        type=float,
        default=1e-9,
        help="СКО гауссова шума отсчётов, Тл (по умолчанию 1e-9; 0.0 — без шума).",
    )
    traj.add_argument("--seed", type=int, default=42, help="Базовый seed ГСЧ.")
    traj.add_argument(
        "--baseline",
        choices=["octant", "dipole"],
        default="octant",
        help="Базовая оценка без ML: 'octant' или 'dipole'.",
    )

    out = ap.add_argument_group("Вывод")
    out.add_argument("--out-dir", type=Path, default=None, help="Директория для сохранения PNG.")
    out.add_argument("--show", action="store_true", help="Показать окна matplotlib.")
    out.add_argument("--no-plots", action="store_true", help="Не строить графики.")
    out.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Путь для сохранения сводки свипов в формате JSON.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.n_steps < 2:
        print("Ошибка: --n-steps должен быть >= 2.", file=sys.stderr)
        return 2

    if not args.show:
        matplotlib.use("Agg", force=False)

    try:
        loaded_model = load_proto_model(args.model)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Ошибка загрузки модели: {exc}", file=sys.stderr)
        return 1

    modes = ["radius", "length", "direction"] if args.sweep == "all" else [args.sweep]
    fixed_traj = build_trajectory(
        "line",
        n_points=args.n_points,
        start=args.start,
        end=args.end,
    )
    base_source = make_solenoid(
        radius=args.radius,
        length=args.length,
        n_turns=args.turns,
        current=args.current,
    )

    sweeps: list[SweepResult] = []
    for mode in modes:
        if mode == "radius":
            vals = np.linspace(args.radius_range[0], args.radius_range[1], args.n_steps)
            sw = run_radius_sweep(
                loaded_model,
                vals,
                fixed_traj,
                base_radius=args.radius,
                length=args.length,
                n_turns=args.turns,
                current=args.current,
                fix_b0=args.fix_b0,
                sigma=args.sigma,
                seed=args.seed,
                baseline_kind=args.baseline,
            )
        elif mode == "length":
            vals = np.linspace(args.length_range[0], args.length_range[1], args.n_steps)
            sw = run_length_sweep(
                loaded_model,
                vals,
                fixed_traj,
                radius=args.radius,
                n_turns=args.turns,
                current=args.current,
                sigma=args.sigma,
                seed=args.seed + 100,
                baseline_kind=args.baseline,
            )
        elif mode == "direction":
            vals = np.linspace(args.angle_range[0], args.angle_range[1], args.n_steps)
            sw = run_direction_sweep(
                loaded_model,
                vals,
                base_source,
                wall=args.wall,
                r_min=args.r_min,
                r_max=args.r_max,
                n_points=args.n_points,
                sigma=args.sigma,
                seed=args.seed + 200,
                baseline_kind=args.baseline,
            )
        else:  # pragma: no cover
            raise ValueError(f"Неизвестный режим свипа: {mode}")

        sweeps.append(sw)
        print(format_sweep_table(sw))
        print()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_path": str(loaded_model.path) if loaded_model.path else None,
            "model_mode": loaded_model.mode,
            "sigma_T": float(args.sigma),
            "fix_b0": bool(args.fix_b0),
            "ref_b0_T_m3": float(base_source.dipole_constant),
            "sweeps": {sw.sweep_name: sw.to_summary_dict() for sw in sweeps},
        }
        args.json_out.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"JSON-отчёт сохранён: {args.json_out}")

    if not args.no_plots and (args.out_dir is not None or args.show):
        import matplotlib.pyplot as plt

        from ml_proto.plot_flight import plot_sweep_metrics, save_figures

        figures = {f"sweep_{sw.sweep_name}": plot_sweep_metrics(sw) for sw in sweeps}
        if args.out_dir is not None:
            saved = save_figures(figures, args.out_dir, close=not args.show)
            print("Сохранены графики свипов:")
            for path in saved.values():
                print(f"  - {path}")
        if args.show:
            plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
