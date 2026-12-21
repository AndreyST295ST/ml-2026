"""Единственная точка выбора физической модели маяка для ML-экспериментов.

Чтобы переключить проект на другой источник, достаточно заменить назначение
``SOURCE_FACTORY`` одной строкой на callable ``(beacon_id, rng, sobol_row=None) -> MagneticSource``.
Новый класс должен реализовывать контракт из ``mag_nav.source.base.MagneticSource``.
Физика существующего Solenoid не модифицируется.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from importlib import import_module

import numpy as np

from ..source.base import MagneticSource
from ..source.solenoid import CrossedSolenoids, Solenoid

SourceFactory = Callable[..., MagneticSource]


def _default_solenoid_factory(
    beacon_id: int,
    rng: np.random.Generator,
    *,
    sobol_row: np.ndarray | None = None,
) -> MagneticSource:
    """Соленоид с параметрами из 4-D куба.

    Если ``sobol_row`` задан (Sobol/LHS), то ``u`` берётся из него,
    иначе — из ``rng``. Это позволяет использовать один низкодисперсный
    набор точек на все маяки (см. :func:`sobol_beacon_params`).
    """
    del beacon_id
    if sobol_row is None:
        u = rng.random(4)
    else:
        u = np.asarray(sobol_row, dtype=np.float64).reshape(-1)
        if u.size < 4:
            raise ValueError(f"sobol_row должен содержать >= 4 значений, получено {u.size}")
    radius  = float(0.040 + (0.6 - 0.040) * u[0])
    length  = float(0.070 + (1.0 - 0.070) * u[1])
    n_turns = int(20   + (200 -  20)   * u[2])
    current = float(0.2 + (4.0 - 0.2)  * u[3])
    return Solenoid(
        origin=np.zeros(3, dtype=np.float64),
        n_turns=n_turns,
        current=current,
        radius=radius,
        length=length,
        n_quad=48,
        quadrant_policy="off",
    )


def _default_crossed_solenoids_factory(
    beacon_id: int,
    rng: np.random.Generator,
    *,
    sobol_row: np.ndarray | None = None,
) -> MagneticSource:
    """Основная фабрика маяков: две перпендикулярные катушки с токами A*cos(wt), A*sin(wt)."""
    del beacon_id
    if sobol_row is None:
        u = rng.random(4)
    else:
        u = np.asarray(sobol_row, dtype=np.float64).reshape(-1)
        if u.size < 4:
            raise ValueError(f"sobol_row должен содержать >= 4 значений, получено {u.size}")
    radius  = float(0.040 + (0.6 - 0.040) * u[0])
    length  = float(0.070 + (1.0 - 0.070) * u[1])
    n_turns = int(20   + (200 -  20)   * u[2])
    current = float(0.2 + (4.0 - 0.2)  * u[3])
    return CrossedSolenoids(
        origin=np.zeros(3, dtype=np.float64),
        n_turns=n_turns,
        current=current,
        radius=radius,
        length=length,
        n_quad=48,
        quadrant_policy="off",
    )


SOURCE_FACTORY: SourceFactory | str = _default_crossed_solenoids_factory


def sobol_beacon_params(n: int, seed: int) -> np.ndarray:
    """(n, 4) точек в [0,1)⁴ с низким расхождением.

    Использует scrambled Sobol. При отсутствии scipy — iid-uniform fallback.
    """
    try:
        from scipy.stats.qmc import Sobol
        sobol = Sobol(d=4, scramble=True, seed=int(seed) + 7)
        return sobol.random(int(n))
    except ImportError:
        rng = np.random.default_rng(int(seed) + 7)
        return rng.random((int(n), 4))


def make_source(
    beacon_id: int,
    seed: int = 42,
    *,
    sobol_row: np.ndarray | None = None,
) -> MagneticSource:
    """Создать источник; ``sobol_row`` опционален и прокидывается фабрике,
    если та его принимает (по умолчанию — да)."""
    rng = np.random.default_rng(
        np.random.SeedSequence([int(seed), int(beacon_id), 9143])
    )
    factory: SourceFactory
    if isinstance(SOURCE_FACTORY, str):
        module_name, sep, attr = SOURCE_FACTORY.partition(":")
        if not sep or not module_name or not attr:
            raise ValueError(
                "SOURCE_FACTORY в строковом виде: 'module.path:factory_name'"
            )
        factory = getattr(import_module(module_name), attr)
    else:
        factory = SOURCE_FACTORY

    if sobol_row is not None:
        try:
            params = inspect.signature(factory).parameters
            if "sobol_row" in params:
                return factory(int(beacon_id), rng, sobol_row=sobol_row)
        except (ValueError, TypeError):
            pass
    return factory(int(beacon_id), rng)
