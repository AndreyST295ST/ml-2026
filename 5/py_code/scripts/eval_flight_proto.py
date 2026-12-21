#!/usr/bin/env python3
"""Оценка и визуализация одного полёта для ML-корректора из ``ml_proto``.

Пример запуска:
    uv run scripts/eval_flight_proto.py --model ml_proto/results/sigma1nT --out-dir out/flight
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_proto.eval_flight import (
    DIAGONAL_ANGLE_DEG,
    build_trajectory,
    evaluate_flight,
    format_flight_summary,
    load_proto_model,
    make_solenoid,
)
from ml_proto.features import DEFAULT_SOLENOID_PARAMS


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Оценка и визуализация одного полёта с ML-корректором ml_proto (CatBoost).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--model",
        required=True,
        help="Путь к файлу модели .cbm или директории с model.cbm / model_multi.cbm.",
    )

    beacon = ap.add_argument_group("Параметры маяка (Solenoid)")
    beacon.add_argument(
        "--radius",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["radius"]),
        help="Радиус соленоида, м.",
    )
    beacon.add_argument(
        "--length",
        type=float,
        default=float(DEFAULT_SOLENOID_PARAMS["length"]),
        help="Длина соленоида, м.",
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

    traj = ap.add_argument_group("Параметры траектории")
    traj.add_argument(
        "--trajectory",
        choices=["line", "arc", "helix", "radial"],
        default="line",
        help="Тип траектории.",
    )
    traj.add_argument("--n-points", type=int, default=150, help="Число точек траектории.")
    traj.add_argument(
        "--start",
        nargs=3,
        type=float,
        default=[1.0, 0.8, 0.6],
        metavar=("X", "Y", "Z"),
        help="Начальная точка (для line и helix), м.",
    )
    traj.add_argument(
        "--end",
        nargs=3,
        type=float,
        default=[0.18, 0.14, 0.12],
        metavar=("X", "Y", "Z"),
        help="Конечная точка (для line), м.",
    )
    traj.add_argument(
        "--center",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 0.0],
        metavar=("X", "Y", "Z"),
        help="Центр дуги (для arc), м.",
    )
    traj.add_argument("--arc-radius", type=float, default=0.6, help="Радиус дуги (для arc), м.")
    traj.add_argument(
        "--start-angle", type=float, default=15.0, help="Начальный угол дуги (для arc), град."
    )
    traj.add_argument(
        "--end-angle", type=float, default=75.0, help="Конечный угол дуги (для arc), град."
    )
    traj.add_argument(
        "--plane",
        choices=["xy", "xz", "yz"],
        default="xy",
        help="Координатная плоскость дуги (для arc).",
    )
    traj.add_argument(
        "--fixed-offset",
        type=float,
        default=0.3,
        help="Смещение по третьей координате (для arc), м.",
    )
    traj.add_argument(
        "--axis-dir",
        nargs=3,
        type=float,
        default=[0.0, 0.0, 1.0],
        metavar=("AX", "AY", "AZ"),
        help="Направление оси винта (для helix).",
    )
    traj.add_argument(
        "--helix-radius", type=float, default=0.15, help="Радиус винта (для helix), м."
    )
    traj.add_argument("--pitch", type=float, default=0.4, help="Шаг винта (для helix), м.")
    traj.add_argument(
        "--helix-turns", type=float, default=1.5, help="Число витков траектории (для helix)."
    )
    traj.add_argument("--r-min", type=float, default=0.15, help="Мин. дальность (для radial), м.")
    traj.add_argument("--r-max", type=float, default=1.5, help="Макс. дальность (для radial), м.")
    traj.add_argument(
        "--azimuth", type=float, default=45.0, help="Азимут луча (для radial), град."
    )
    traj.add_argument(
        "--elevation",
        type=float,
        default=DIAGONAL_ANGLE_DEG,
        help="Угол места луча (для radial), град.",
    )

    sim = ap.add_argument_group("Симуляция и базовая линия")
    sim.add_argument(
        "--sigma",
        type=float,
        default=1e-9,
        help="СКО гауссова шума отсчётов, Тл (по умолчанию 1e-9; 0.0 — без шума).",
    )
    sim.add_argument("--seed", type=int, default=42, help="Seed генератора случайных чисел.")
    sim.add_argument(
        "--baseline",
        choices=["octant", "dipole"],
        default="octant",
        help="Базовая оценка без ML: 'octant' (диполь + отражение в 1-й октант) или 'dipole'.",
    )

    out = ap.add_argument_group("Вывод")
    out.add_argument("--out-dir", type=Path, default=None, help="Директория для сохранения PNG.")
    out.add_argument("--show", action="store_true", help="Показать окна matplotlib.")
    out.add_argument(
        "--no-plots",
        action="store_true",
        help="Не строить графики (вывести только консольную сводку и JSON при --json-out).",
    )
    out.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Путь для сохранения сводных метрик в формате JSON.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if not args.show:
        matplotlib.use("Agg", force=False)

    try:
        loaded_model = load_proto_model(args.model)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"Ошибка загрузки модели: {exc}", file=sys.stderr)
        return 1

    source = make_solenoid(
        radius=args.radius,
        length=args.length,
        n_turns=args.turns,
        current=args.current,
    )
    trajectory = build_trajectory(
        args.trajectory,
        n_points=args.n_points,
        start=args.start,
        end=args.end,
        center=args.center,
        arc_radius=args.arc_radius,
        start_angle_deg=args.start_angle,
        end_angle_deg=args.end_angle,
        plane=args.plane,
        fixed_offset=args.fixed_offset,
        axis_dir=args.axis_dir,
        helix_radius=args.helix_radius,
        pitch=args.pitch,
        helix_turns=args.helix_turns,
        r_min=args.r_min,
        r_max=args.r_max,
        azimuth_deg=args.azimuth,
        elevation_deg=args.elevation,
        origin=source.origin,
    )

    result = evaluate_flight(
        loaded_model,
        source,
        trajectory,
        sigma=args.sigma,
        seed=args.seed,
        baseline_kind=args.baseline,
    )

    print(format_flight_summary(result))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(result.to_summary_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"JSON-отчёт сохранён: {args.json_out}")

    if not args.no_plots and (args.out_dir is not None or args.show):
        import matplotlib.pyplot as plt

        from ml_proto.plot_flight import create_flight_figures, save_figures

        figures = create_flight_figures(result)
        if args.out_dir is not None:
            saved = save_figures(figures, args.out_dir, close=not args.show)
            print("Сохранены графики:")
            for path in saved.values():
                print(f"  - {path}")
        if args.show:
            plt.show()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
