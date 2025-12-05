"""
Eclipse-style well inflow performance utilities (Eq. 8.1, black-oil only):
connection transmissibility, mobility, and phase rate at stock-tank conditions.

Defaults mirror the current 2D areal setup so callers can stay lightweight; callers
can always override geometry and pressures explicitly. Cartesian grids only (no radial).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import numpy as np
import torch

# Default geometry/physics (can be overridden per call)
DX_DEFAULT = 200.0
DY_DEFAULT = 200.0
DZ_DEFAULT = 50.0
RW_DEFAULT = 0.1905
SKIN_DEFAULT = 0.0
G_CONST_DEFAULT = 9.81
PWF_MIN_BAR_DEFAULT = 10.0
Z_WF_DEFAULT = 1870.0
CELL_MID_DEPTH_DEFAULT = Z_WF_DEFAULT + DZ_DEFAULT / 2.0
# Connection transmissibility (Cartesian) defaults per Eclipse Eq. 8.5 (metric units)
C_CONN_DEFAULT = 0.008527  # metric conversion factor
THETA_CONN_DEFAULT = 2 * math.pi  # radians, center of Cartesian grid block


def parse_minc_tables(path: str) -> Dict[str, Any]:
    """Parse PVDO, SWOF, density from a MINC/Eclipse-style include file."""
    pvdo = []
    swof = []
    rho_o = None
    with open(path, "r") as f:
        lines = f.readlines()

    def parse_block(start_idx: int):
        data = []
        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            i += 1
            if not line or line.startswith("--"):
                continue
            if line.startswith("/"):
                break
            parts = line.replace("/", "").split()
            # stop if we hit a new keyword (non-numeric token)
            if parts and not parts[0].replace(".", "", 1).lstrip("+-").isdigit():
                break
            try:
                if parts:
                    data.append([float(x) for x in parts])
            except ValueError:
                # skip lines that contain non-numeric content inside block
                continue
        return data, i

    i = 0
    while i < len(lines):
        line = lines[i].strip().upper()
        if line.startswith("PVDO"):
            block, i = parse_block(i)
            pvdo = block
            continue
        if line.startswith("SWOF"):
            block, i = parse_block(i)
            swof = block
            continue
        if line.startswith("DENSITY"):
            j = i + 1
            while j < len(lines):
                l2 = lines[j].strip()
                j += 1
                if not l2 or l2.startswith("--"):
                    continue
                if l2.startswith("/"):
                    break
                parts = l2.split()
                if parts:
                    rho_o = float(parts[0])
                    break
            i = j
            continue
        i += 1

    if not pvdo:
        raise ValueError(f"PVDO not found in {path}")
    if not swof:
        raise ValueError(f"SWOF not found in {path}")
    if rho_o is None:
        raise ValueError(f"Oil density not found in {path}")
    pvdo_arr = np.array(pvdo, dtype=float)
    swof_arr = np.array(swof, dtype=float)
    return {
        "pvdo": {"p_bar": pvdo_arr[:, 0], "bo_rm3_sm3": pvdo_arr[:, 1], "mu_cp": pvdo_arr[:, 2]},
        "swof": {"sw": swof_arr[:, 0], "krw": swof_arr[:, 1], "kro": swof_arr[:, 2]},
        "rho_o": rho_o,
    }


def _pressure_equivalent_radius(dx: float, dy: float) -> float:
    """
    Pressure equivalent radius r_o for Cartesian grid.
    Uses Peaceman approximation for rectangular blocks (isotropic assumption here).
    """
    return 0.14 * math.sqrt(dx * dy)


def peaceman_well_index(
    k_mD: np.ndarray,
    dx: float = DX_DEFAULT,
    dy: float = DY_DEFAULT,
    h: float = DZ_DEFAULT,
    rw: float = RW_DEFAULT,
    skin: float = SKIN_DEFAULT,
    c: float = C_CONN_DEFAULT,
    theta: float = THETA_CONN_DEFAULT,
) -> np.ndarray:
    """
    Connection transmissibility Twj for Cartesian grids (Eclipse Eq. 8.5, black-oil).

    Twj = c * theta * Kh / (ln(r_o / r_w) + S)

    where Kh is k * h (here k is assumed isotropic; extend as needed for kx/ky),
    r_o is the pressure equivalent radius (Peaceman), and S is skin.
    """
    k_m2 = k_mD * 9.869233e-16  # mD -> m^2
    ro = _pressure_equivalent_radius(dx, dy)
    denom = math.log(ro / rw) + skin
    return c * theta * k_m2 * h / denom


# Alias to emphasize Eclipse notation Twj (connection transmissibility)
connection_transmissibility = peaceman_well_index


def interpolate_props(p_bar: np.ndarray, sw: np.ndarray, tables: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear interpolation for Bo(p), mu(p), kro(Sw)."""
    pvdo = tables["pvdo"]
    swof = tables["swof"]
    bo = np.interp(p_bar, pvdo["p_bar"], pvdo["bo_rm3_sm3"], left=pvdo["bo_rm3_sm3"][0], right=pvdo["bo_rm3_sm3"][-1])
    mu = np.interp(p_bar, pvdo["p_bar"], pvdo["mu_cp"], left=pvdo["mu_cp"][0], right=pvdo["mu_cp"][-1])
    kro = np.interp(sw, swof["sw"], swof["kro"], left=swof["kro"][0], right=swof["kro"][-1])
    return bo, mu, kro


def compute_oil_rate(
    p_r_bar: np.ndarray,
    sw: np.ndarray,
    perm_mD: np.ndarray,
    p_wf_bar: float,
    tables: Dict[str, Any],
    skin: float = SKIN_DEFAULT,
    dx: float = DX_DEFAULT,
    dy: float = DY_DEFAULT,
    h: float = DZ_DEFAULT,
    rw: float = RW_DEFAULT,
    z_wf: float = Z_WF_DEFAULT,
    cell_mid_depth: float = CELL_MID_DEPTH_DEFAULT,
    g_const: float = G_CONST_DEFAULT,
    pwf_min_bar: float = PWF_MIN_BAR_DEFAULT,
    c: float = C_CONN_DEFAULT,
    theta: float = THETA_CONN_DEFAULT,
) -> Tuple[np.ndarray, float]:
    """
    Eclipse inflow performance (Eq. 8.1 in Eclipse Reference Manual, black-oil) for oil:
    q_p,j = Twj * M_p,j * (P_j - P_w - H_wj).
    Returns per-connection rate (m^3/day at stock-tank conditions) and total.

    Inputs may be numpy arrays or torch tensors; they are converted to numpy for computation.
    """
    if torch.is_tensor(p_r_bar):
        p_r_bar = p_r_bar.detach().cpu().numpy()
    if torch.is_tensor(sw):
        sw = sw.detach().cpu().numpy()
    if torch.is_tensor(perm_mD):
        perm_mD = perm_mD.detach().cpu().numpy()

    p_wf_bar = max(float(p_wf_bar), pwf_min_bar)
    bo, mu, kro = interpolate_props(p_r_bar, sw, tables)
    # Twj: connection transmissibility
    wi = peaceman_well_index(perm_mD, dx=dx, dy=dy, h=h, rw=rw, skin=skin, c=c, theta=theta)

    # Pressure drawdown corrected for gravity, in Pa
    delta_p_bar = (p_r_bar - p_wf_bar) - tables["rho_o"] * g_const * (cell_mid_depth - z_wf) / 1e5
    delta_p_pa = delta_p_bar * 1e5

    mu_pa_s = mu * 1e-3  # cP -> Pa.s
    # Eclipse Eq. 8.22–8.23 (black-oil): Mp,j = k_rp / (B_p * mu_p)
    mobility = kro / (bo * mu_pa_s)  # Mp,j, 1/(Pa.s)
    q_cell_m3_s = wi * mobility * delta_p_pa  # m^3/s at stock-tank conditions
    q_cell_m3_d = q_cell_m3_s * 86400.0
    q_total = float(np.sum(q_cell_m3_d))
    return q_cell_m3_d, q_total


def solve_pwf_for_target_rate(
    p_r_bar: np.ndarray,
    sw: np.ndarray,
    perm_mD: np.ndarray,
    target_sm3_d: float,
    tables: Dict[str, Any],
    skin: float = SKIN_DEFAULT,
    dx: float = DX_DEFAULT,
    dy: float = DY_DEFAULT,
    h: float = DZ_DEFAULT,
    rw: float = RW_DEFAULT,
    z_wf: float = Z_WF_DEFAULT,
    cell_mid_depth: float = CELL_MID_DEPTH_DEFAULT,
    g_const: float = G_CONST_DEFAULT,
    pwf_min_bar: float = PWF_MIN_BAR_DEFAULT,
    c: float = C_CONN_DEFAULT,
    theta: float = THETA_CONN_DEFAULT,
    max_iter: int = 40,
    tol: float = 1e-3,
) -> Tuple[float, float]:
    """
    Solve for p_wf (bar) to hit a reservoir rate target derived from standard volume.
    Returns (p_wf_bar, achieved_q_m3_d).
    """
    if torch.is_tensor(p_r_bar):
        p_r_bar = p_r_bar.detach().cpu().numpy()
    if torch.is_tensor(sw):
        sw = sw.detach().cpu().numpy()
    if torch.is_tensor(perm_mD):
        perm_mD = perm_mD.detach().cpu().numpy()

    bo_mean = float(np.mean(interpolate_props(p_r_bar, sw, tables)[0]))
    target_rm3_d = target_sm3_d / bo_mean

    p_low = max(pwf_min_bar, 0.0)
    p_high = float(np.max(p_r_bar) + 1.0)
    q_high = compute_oil_rate(
        p_r_bar, sw, perm_mD, p_low, tables, skin, dx, dy, h, rw, z_wf, cell_mid_depth, g_const, pwf_min_bar, c, theta
    )[1]
    if q_high < target_rm3_d:
        # Even at zero bottomhole pressure we cannot hit target; return best effort
        return p_low, q_high

    p_best = p_high
    q_best = compute_oil_rate(
        p_r_bar, sw, perm_mD, p_best, tables, skin, dx, dy, h, rw, z_wf, cell_mid_depth, g_const, pwf_min_bar, c, theta
    )[1]

    for _ in range(max_iter):
        p_mid = 0.5 * (p_low + p_high)
        q_mid = compute_oil_rate(
            p_r_bar, sw, perm_mD, p_mid, tables, skin, dx, dy, h, rw, z_wf, cell_mid_depth, g_const, pwf_min_bar, c, theta
        )[1]
        if abs(q_mid - target_rm3_d) <= tol:
            p_best, q_best = p_mid, q_mid
            break
        if q_mid > target_rm3_d:
            p_low = p_mid  # need higher pwf to reduce rate
        else:
            p_high = p_mid
        p_best, q_best = p_mid, q_mid
    return p_best, q_best


def log_peaceman_inputs(
    dx: float = DX_DEFAULT,
    dy: float = DY_DEFAULT,
    dz: float = DZ_DEFAULT,
    rw: float = RW_DEFAULT,
    skin: float = SKIN_DEFAULT,
    z_wf: float = Z_WF_DEFAULT,
    cell_mid_depth: float = CELL_MID_DEPTH_DEFAULT,
    g_const: float = G_CONST_DEFAULT,
    pwf_min_bar: float = PWF_MIN_BAR_DEFAULT,
    std_q_sm3_d: float = None,
    minc_path: str = None,
    tables: Dict[str, Any] | None = None,
):
    """Log constants used by the inflow performance (Eq. 8.1) calculation."""
    print("\n[Inflow performance inputs]")
    print(f"  Geometry: DX={dx} m, DY={dy} m, DZ={dz} m, rw={rw} m, skin default={skin}")
    print(f"  Depths: z_wf={z_wf} m, cell_mid_depth={cell_mid_depth} m")
    print(f"  Gravity: g={g_const}")
    print(f"  Min pwf: {pwf_min_bar} bar")
    if std_q_sm3_d is not None:
        print(f"  Standard rate control (Sm3/d): {std_q_sm3_d}")
        print("  Target reservoir rate formula: q_R = STD_Q / Bo")
    if minc_path is not None:
        print(f"  MINC path: {minc_path}")
    if tables is None:
        print("  Tables: unavailable")
        return
    print(f"  Oil density rho_o: {tables['rho_o']} kg/m3\n")
