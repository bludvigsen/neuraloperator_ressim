"""Well-related utilities (inflow performance, property interpolation, etc.)."""

from .well_inflow_performance import (
    compute_oil_rate,
    connection_transmissibility,
    interpolate_props,
    log_peaceman_inputs,
    parse_minc_tables,
    peaceman_well_index,
    solve_pwf_for_target_rate,
)

__all__ = [
    "compute_oil_rate",
    "connection_transmissibility",
    "interpolate_props",
    "log_peaceman_inputs",
    "parse_minc_tables",
    "peaceman_well_index",
    "solve_pwf_for_target_rate",
]
