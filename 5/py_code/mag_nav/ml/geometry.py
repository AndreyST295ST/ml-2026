"""Геометрические утилиты для описания источников магнитного поля."""

from __future__ import annotations

import numpy as np


def bounding_radius(source: object) -> float:
    """Радиус описанной сферы источника ``s = hypot(L / 2, R)``.

    Для соленоида (атрибуты ``length`` и ``radius``) возвращает половину
    диагонали осевого сечения. Если атрибуты ``length`` и ``radius``
    отсутствуют, выбрасывает :class:`ValueError`.
    """
    if hasattr(source, "length") and hasattr(source, "radius"):
        return float(np.hypot(0.5 * float(source.length), float(source.radius)))
    raise ValueError(
        f"bounding_radius: источник {type(source).__name__!r} не имеет "
        f"обязательных атрибутов 'length' и 'radius'"
    )
