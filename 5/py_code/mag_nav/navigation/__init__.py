"""Навигация: определение позиции (реализовано) и ориентации (заглушка)."""

from .orientation import (
    IDENTITY,
    OrientationEstimate,
    RotationMatrix,
    solve_orientation,
)
from .position import (
    PositionSolution,
    calc_r,
    calc_temp,
    calc_u,
    calc_v,
    calc_w,
    calc_x,
    calc_y,
    calc_z,
    error_statistics,
    position_error,
    recompose_position,
    solve_from_invariants,
    solve_position,
)

__all__ = [
    "PositionSolution",
    "solve_position",
    "solve_from_invariants",
    "position_error",
    "error_statistics",
    "calc_r",
    "calc_temp",
    "calc_u",
    "calc_v",
    "calc_w",
    "calc_x",
    "calc_y",
    "calc_z",
    "recompose_position",
    "RotationMatrix",
    "OrientationEstimate",
    "solve_orientation",
    "IDENTITY",
]
from .parametric_decoder import (
    ParametricSolution,
    canonical_to_rl,
    crossed_solenoids_ab,
    field_radius_eff,
    rl_to_canonical,
    solve_position_parametric,
)
