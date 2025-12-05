"""
FNO with permeability input -> pressure and water saturation outputs.

This script mirrors plot_FNO_darcy.py but:
- uses permeability, porosity, KRWR, SOWCR, Pini, and Sini as inputs (optional switches per channel)
- predicts both Pressure and Water_saturation at a single timestep
- produces plots for train/test/super-res for both outputs
"""

import gzip
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import torch
import imageio
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import math
from typing import Tuple, Dict, Any

# Ensure repository root is on sys.path when running the example directly
repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from neuralop import H1Loss, LpLoss, Trainer
from neuralop.data.datasets.tensor_dataset import TensorDataset
from neuralop.data.transforms.data_processors import DefaultDataProcessor
from neuralop.data.transforms.normalizers import UnitGaussianNormalizer
from neuralop.models import FNO
from neuralop.training import AdamW
from neuralop.utils import count_model_params

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from datetime import datetime

# Toggle individual input channels (all default to True)
USE_CHANNELS = {
    "perm": True,
    "poro": True,
    "krwr": True,
    "sowcr": True,
    "pini": False,
    "sini": True,
}

# Petrel-like HSV ramp: magenta → blue → cyan → green → yellow → red
petrel_colors = [
    (1.0, 0.0, 1.0),  # magenta
    (0.0, 0.0, 1.0),  # blue
    (0.0, 1.0, 1.0),  # cyan
    (0.0, 1.0, 0.0),  # green
    (1.0, 1.0, 0.0),  # yellow
    (1.0, 0.0, 0.0),  # red
]
petrel_cmap = mcolors.LinearSegmentedColormap.from_list("petrel_hsv", petrel_colors, N=256)

# --------------------
#   Flow utilities
# --------------------
# Grid / well geometry (SI)
DX = 200.0  # m
DY = 200.0  # m
DZ = 50.0   # m (layer thickness)
RW = 0.1905  # m
SKIN_DEFAULT = 0.0
Z_WF = 1870.0  # m (top reservoir depth)
CELL_MID_DEPTH = Z_WF + DZ / 2.0  # 1895 m
G_CONST = 9.81
STD_Q_SM3_D = 2000.0  # standard rate control
PWF_MIN_BAR = 10.0  # enforce a minimum bottom-hole pressure
MINC_PATH = (
    "/home/azureuser/cloudfiles/code/Users/admin.bjorn.egil.ludvigsen/"
    "neuraloperator_ressim/examples/models/2DAREA_DX200DY200DZ50_STOCHUNI_NX10NY11.MINC"
)

# Report steps available in current dataset (32 timesteps used for training)
STEPPIS_REPORTS = [
    0, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71, 77, 83, 89,
    95, 101, 107, 113, 119, 125, 131, 137, 143, 149, 155, 161, 167,
    173, 179, 185, 191
]
# Optional enable/disable per report; set True for active timesteps (default: report 59 only)
STEPPIS_ENABLED = {r: False for r in STEPPIS_REPORTS}
STEPPIS_ENABLED[59] = True
# Map report -> index in the 32-step dataset ordering
STEPPIS_REPORT_TO_INDEX = {r: i for i, r in enumerate(STEPPIS_REPORTS)}
# Active time indices derived from enabled reports
ACTIVE_REPORTS = [r for r in STEPPIS_REPORTS if STEPPIS_ENABLED.get(r, False)]
if not ACTIVE_REPORTS:
    ACTIVE_REPORTS = [59]
ACTIVE_TIME_INDICES = [STEPPIS_REPORT_TO_INDEX[r] for r in ACTIVE_REPORTS]
NUM_ACTIVE_TIMES = len(ACTIVE_TIME_INDICES)
# Fallback to original TIME_INDEX=10 (report 59) if none enabled
DEFAULT_TIME_INDEX = ACTIVE_TIME_INDICES[0] if ACTIVE_TIME_INDICES else 10

# Eclipse-like report dates (static manual input)
ECLIPSE_REPORT_DATES = [
    (0, "1 JAN 2020"), (1, "2 JAN 2020"), (2, "5 JAN 2020"), (3, "10 JAN 2020"),
    (4, "20 JAN 2020"), (5, "1 FEB 2020"), (6, "1 MAR 2020"), (7, "1 MAY 2020"),
    (8, "1 JUL 2020"), (9, "1 SEP 2020"), (10, "1 NOV 2020"), (11, "1 JAN 2021"),
    (12, "1 MAR 2021"), (13, "1 MAY 2021"), (14, "1 JUL 2021"), (15, "1 SEP 2021"),
    (16, "1 NOV 2021"), (17, "1 JAN 2022"), (18, "1 MAR 2022"), (19, "1 MAY 2022"),
    (20, "1 JUL 2022"), (21, "1 SEP 2022"), (22, "1 NOV 2022"), (23, "1 JAN 2023"),
    (24, "1 MAR 2023"), (25, "1 MAY 2023"), (26, "1 JUL 2023"), (27, "1 SEP 2023"),
    (28, "1 NOV 2023"), (29, "1 JAN 2024"), (30, "1 MAR 2024"), (31, "1 MAY 2024"),
    (32, "1 JUL 2024"), (33, "1 SEP 2024"), (34, "1 NOV 2024"), (35, "1 JAN 2025"),
    (36, "1 MAR 2025"), (37, "1 MAY 2025"), (38, "1 JUL 2025"), (39, "1 SEP 2025"),
    (40, "1 NOV 2025"), (41, "1 JAN 2026"), (42, "1 MAR 2026"), (43, "1 MAY 2026"),
    (44, "1 JUL 2026"), (45, "1 SEP 2026"), (46, "1 NOV 2026"), (47, "1 JAN 2027"),
    (48, "1 MAR 2027"), (49, "1 MAY 2027"), (50, "1 JUL 2027"), (51, "1 SEP 2027"),
    (52, "1 NOV 2027"), (53, "1 JAN 2028"), (54, "1 MAR 2028"), (55, "1 MAY 2028"),
    (56, "1 JUL 2028"), (57, "1 SEP 2028"), (58, "1 NOV 2028"), (59, "1 JAN 2029"),
    (60, "1 MAR 2029"), (61, "1 MAY 2029"), (62, "1 JUL 2029"), (63, "1 SEP 2029"),
    (64, "1 NOV 2029"), (65, "1 FEB 2030"), (66, "1 MAR 2030"), (67, "1 MAY 2030"),
    (68, "1 JUL 2030"), (69, "1 SEP 2030"), (70, "1 NOV 2030"), (71, "1 JAN 2031"),
    (72, "1 MAR 2031"), (73, "1 MAY 2031"), (74, "1 JUL 2031"), (75, "1 SEP 2031"),
    (76, "1 NOV 2031"), (77, "1 JAN 2032"), (78, "1 MAR 2032"), (79, "1 MAY 2032"),
    (80, "1 JUL 2032"), (81, "1 SEP 2032"), (82, "1 NOV 2032"), (83, "1 JAN 2033"),
    (84, "1 MAR 2033"), (85, "1 MAY 2033"), (86, "1 JUL 2033"), (87, "1 SEP 2033"),
    (88, "1 NOV 2033"), (89, "1 JAN 2034"), (90, "1 MAR 2034"), (91, "1 MAY 2034"),
    (92, "1 JUL 2034"), (93, "1 SEP 2034"), (94, "1 NOV 2034"), (95, "1 JAN 2035"),
    (96, "1 MAR 2035"), (97, "1 MAY 2035"), (98, "1 JUL 2035"), (99, "1 SEP 2035"),
    (100, "1 NOV 2035"), (101, "1 JAN 2036"), (102, "1 MAR 2036"), (103, "1 MAY 2036"),
    (104, "1 JUL 2036"), (105, "1 SEP 2036"), (106, "1 NOV 2036"), (107, "1 JAN 2037"),
    (108, "1 MAR 2037"), (109, "1 MAY 2037"), (110, "1 JUL 2037"), (111, "1 SEP 2037"),
    (112, "1 NOV 2037"), (113, "1 JAN 2038"), (114, "1 MAR 2038"), (115, "1 MAY 2038"),
    (116, "1 JUL 2038"), (117, "1 SEP 2038"), (118, "1 NOV 2038"), (119, "1 JAN 2039"),
    (120, "1 MAR 2039"), (121, "1 MAY 2039"), (122, "1 JUL 2039"), (123, "1 SEP 2039"),
    (124, "1 NOV 2039"), (125, "1 JAN 2040"), (126, "1 MAR 2040"), (127, "1 MAY 2040"),
    (128, "1 JUL 2040"), (129, "1 SEP 2040"), (130, "1 NOV 2040"), (131, "1 JAN 2041"),
    (132, "1 MAR 2041"), (133, "1 MAY 2041"), (134, "1 JUL 2041"), (135, "1 SEP 2041"),
    (136, "1 NOV 2041"), (137, "1 JAN 2042"), (138, "1 MAR 2042"), (139, "1 MAY 2042"),
    (140, "1 JUL 2042"), (141, "1 SEP 2042"), (142, "1 NOV 2042"), (143, "1 JAN 2043"),
    (144, "1 MAR 2043"), (145, "1 MAY 2043"), (146, "1 JUL 2043"), (147, "1 SEP 2043"),
    (148, "1 NOV 2043"), (149, "1 JAN 2044"), (150, "1 MAR 2044"), (151, "1 MAY 2044"),
    (152, "1 JUL 2044"), (153, "1 SEP 2044"), (154, "1 NOV 2044"), (155, "1 JAN 2045"),
    (156, "1 MAR 2045"), (157, "1 MAY 2045"), (158, "1 JUL 2045"), (159, "1 SEP 2045"),
    (160, "1 NOV 2045"), (161, "1 JAN 2046"), (162, "1 MAR 2046"), (163, "1 MAY 2046"),
    (164, "1 JUL 2046"), (165, "1 SEP 2046"), (166, "1 NOV 2046"), (167, "1 JAN 2047"),
    (168, "1 MAR 2047"), (169, "1 MAY 2047"), (170, "1 JUL 2047"), (171, "1 SEP 2047"),
    (172, "1 NOV 2047"), (173, "1 JAN 2048"), (174, "1 MAR 2048"), (175, "1 MAY 2048"),
    (176, "1 JUL 2048"), (177, "1 SEP 2048"), (178, "1 NOV 2048"), (179, "1 JAN 2049"),
    (180, "1 MAR 2049"), (181, "1 MAY 2049"), (182, "1 JUL 2049"), (183, "1 SEP 2049"),
    (184, "1 NOV 2049"), (185, "1 JAN 2050"), (186, "1 JAN 2051"), (187, "1 JAN 2052"),
    (188, "1 JAN 2053"), (189, "1 JAN 2054"), (190, "1 JAN 2055"), (191, "1 JAN 2056"),
    (192, "1 JAN 2057"), (193, "1 JAN 2058"), (194, "1 JAN 2059"), (195, "1 JAN 2060"),
    (196, "1 JAN 2061"), (197, "1 JAN 2062"), (198, "1 JAN 2063"), (199, "1 JAN 2064"),
    (200, "1 JAN 2065"), (201, "1 JAN 2066"), (202, "1 JAN 2067"), (203, "1 JAN 2068"),
    (204, "1 JAN 2069"), (205, "1 JAN 2070"),
]

ECLIPSE_REPORT_TO_DATETIME = {r: datetime.strptime(d, "%d %b %Y") for r, d in ECLIPSE_REPORT_DATES}


def parse_minc_tables(path: str) -> Dict[str, Any]:
    """Parse PVDO, SWOF, and DENSITY tables from an Eclipse deck-like MINC file."""
    pvdo = []
    swof = []
    rho_o = None
    with open(path, "r") as f:
        lines = f.readlines()

    def parse_block(start_idx: int) -> Tuple[list, int]:
        data = []
        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            i += 1
            if not line or line.startswith("--"):
                continue
            if line.startswith("/"):
                break
            parts = line.split()
            try:
                row = [float(p) for p in parts]
                data.append(row)
            except ValueError:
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
                if len(parts) >= 1:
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


def peaceman_well_index(k_mD: np.ndarray, dx=DX, dy=DY, h=DZ, rw=RW, skin=SKIN_DEFAULT) -> np.ndarray:
    """Peaceman WI for vertical well, isotropic k (mD). Returns WI in m^3."""
    k_m2 = k_mD * 9.869233e-16  # mD -> m^2
    re = 0.198 * math.sqrt(dx * dy)
    denom = math.log(re / rw) + skin
    return 2.0 * math.pi * k_m2 * h / denom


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
    dx: float = DX,
    dy: float = DY,
    h: float = DZ,
    rw: float = RW,
    z_wf: float = Z_WF,
    cell_mid_depth: float = CELL_MID_DEPTH,
) -> Tuple[np.ndarray, float]:
    """
    Peaceman vertical well oil rate per cell (m^3/day) and total.

    Inputs may be numpy arrays or torch tensors; they are converted to numpy for computation.
    """
    if torch.is_tensor(p_r_bar):
        p_r_bar = p_r_bar.detach().cpu().numpy()
    if torch.is_tensor(sw):
        sw = sw.detach().cpu().numpy()
    if torch.is_tensor(perm_mD):
        perm_mD = perm_mD.detach().cpu().numpy()

    p_wf_bar = max(float(p_wf_bar), PWF_MIN_BAR)
    bo, mu, kro = interpolate_props(p_r_bar, sw, tables)
    wi = peaceman_well_index(perm_mD, dx=dx, dy=dy, h=h, rw=rw, skin=skin)

    # Pressure drawdown corrected for gravity, in Pa
    delta_p_bar = (p_r_bar - p_wf_bar) - tables["rho_o"] * G_CONST * (cell_mid_depth - z_wf) / 1e5
    delta_p_pa = delta_p_bar * 1e5

    mu_pa_s = mu * 1e-3  # cP -> Pa.s
    mobility = kro / mu_pa_s  # 1/(Pa.s)
    q_cell_m3_s = wi * mobility * delta_p_pa  # m^3/s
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
    dx: float = DX,
    dy: float = DY,
    h: float = DZ,
    rw: float = RW,
    z_wf: float = Z_WF,
    cell_mid_depth: float = CELL_MID_DEPTH,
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

    p_low = max(PWF_MIN_BAR, 0.0)
    p_high = float(np.max(p_r_bar) + 1.0)
    q_high = compute_oil_rate(p_r_bar, sw, perm_mD, p_low, tables, skin, dx, dy, h, rw, z_wf, cell_mid_depth)[1]
    if q_high < target_rm3_d:
        # Even at zero bottomhole pressure we cannot hit target; return best effort
        return p_low, q_high

    p_best = p_high
    q_best = compute_oil_rate(p_r_bar, sw, perm_mD, p_best, tables, skin, dx, dy, h, rw, z_wf, cell_mid_depth)[1]

    for _ in range(max_iter):
        p_mid = 0.5 * (p_low + p_high)
        q_mid = compute_oil_rate(
            p_r_bar, sw, perm_mD, p_mid, tables, skin, dx, dy, h, rw, z_wf, cell_mid_depth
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


try:
    PROPS_TABLES = parse_minc_tables(MINC_PATH)
except Exception as exc:  # keep training runnable even if file missing
    print(f"Warning: failed to parse MINC tables from {MINC_PATH}: {exc}")
    PROPS_TABLES = None


def log_peaceman_inputs():
    """Log constants used by the Peaceman rate calculation."""
    print("\n[Peaceman inputs]")
    print(f"  Geometry: DX={DX} m, DY={DY} m, DZ={DZ} m, rw={RW} m, skin default={SKIN_DEFAULT}")
    print(f"  Depths: z_wf={Z_WF} m, cell_mid_depth={CELL_MID_DEPTH} m")
    print(f"  Gravity: g={G_CONST}")
    print(f"  Min pwf: {PWF_MIN_BAR} bar")
    print(f"  Standard rate control (Sm3/d): {STD_Q_SM3_D}")
    print("  Target reservoir rate formula: q_R = STD_Q / Bo")
    print(f"  MINC path: {MINC_PATH}")
    if PROPS_TABLES is None:
        print("  Tables: unavailable")
        return
    print(f"  Oil density rho_o: {PROPS_TABLES['rho_o']} kg/m3")


def _find_sample_by_rid(dataset, rid_target: int):
    for i in range(len(dataset)):
        try:
            rid_val = int(dataset[i].get("rid", -1))
        except Exception:
            continue
        if rid_val == rid_target:
            return i, dataset[i]
    return None, None


def log_rate_inputs_for_realization(
    model,
    data_processor,
    dataset,
    rid_target: int = 0,
    label: str = "base",
    fixed_pwf_bar: float = None,
    sample_idx: int = None,
):
    """Log the actual interpolated values used to compute rate for a given realization."""
    if PROPS_TABLES is None:
        print("[Rate inputs] Tables unavailable; skipping.")
        return
    if sample_idx is not None:
        if not (0 <= sample_idx < len(dataset)):
            print(f"[Rate inputs] sample_idx {sample_idx} out of range for {label} dataset (size {len(dataset)}); skipping.")
            return
        idx, data = sample_idx, dataset[sample_idx]
    else:
        idx, data = _find_sample_by_rid(dataset, rid_target)
        if data is None:
            print(f"[Rate inputs] Realization {rid_target} not found in {label} dataset; using first sample instead.")
            if len(dataset) == 0:
                print("[Rate inputs] Dataset empty; skipping.")
                return
            idx, data = 0, dataset[0]

    data = data_processor.preprocess(data, batched=False)
    with torch.no_grad():
        x = _ensure_4d(data["x"])
        y = _ensure_4d(data["y"])
        out = model(x)

    # denormalize targets and predictions to physical units
    if data_processor.out_normalizer is not None:
        y_denorm = data_processor.out_normalizer.inverse_transform(y)
        out_denorm = data_processor.out_normalizer.inverse_transform(out)
    else:
        y_denorm = y
        out_denorm = out

    # denormalize inputs to get perm
    x_denorm = (
        data_processor.in_normalizer.inverse_transform(x)
        if data_processor.in_normalizer is not None
        else x
    )
    x_den = x_denorm.squeeze(0)
    input_cols = []
    for name in ["perm", "poro", "krwr", "sowcr", "pini", "sini"]:
        if USE_CHANNELS.get(name, False):
            input_cols.append(name)
    idx_map = {name: i for i, name in enumerate(input_cols)}
    if "perm" not in idx_map:
        print("[Rate inputs] perm channel missing; skipping.")
        return
    perm_grid = x_den[idx_map["perm"]].detach().cpu().numpy()

    y_press = y_denorm.squeeze(0)[0].detach().cpu().numpy()
    out_press = out_denorm.squeeze(0)[0].detach().cpu().numpy()
    out_water = out_denorm.squeeze(0)[1].detach().cpu().numpy()
    out_water = np.clip(out_water, 0.0, 1.0)

    # Use predicted pressure/water for rate calculation
    p_r = out_press
    sw = out_water
    perm = perm_grid

    bo, mu_cP, kro = interpolate_props(p_r, sw, PROPS_TABLES)
    mu_pa_s = mu_cP * 1e-3
    mobility = kro / mu_pa_s  # 1/(Pa.s)
    wi = peaceman_well_index(perm)
    if fixed_pwf_bar is not None:
        p_wf = max(fixed_pwf_bar, PWF_MIN_BAR)
        q_cell_full, _ = compute_oil_rate(p_r, sw, perm, p_wf, PROPS_TABLES)
        p_wf_solved = None
    else:
        p_wf_solved, _ = solve_pwf_for_target_rate(p_r, sw, perm, STD_Q_SM3_D, PROPS_TABLES)
        p_wf = max(p_wf_solved, PWF_MIN_BAR)
        q_cell_full, _ = compute_oil_rate(p_r, sw, perm, p_wf, PROPS_TABLES)
    delta_p_bar = (p_r - p_wf) - PROPS_TABLES["rho_o"] * G_CONST * (CELL_MID_DEPTH - Z_WF) / 1e5
    delta_p_pa = delta_p_bar * 1e5

    def stats(arr):
        return float(np.min(arr)), float(np.mean(arr)), float(np.max(arr))

    prod_coord = (9, 5)  # x, y (0-based original grid indices; x=9 -> 1-based x=10)
    x_idx, y_idx = prod_coord
    x_idx = min(max(0, x_idx), p_r.shape[1] - 1)
    y_idx = min(max(0, y_idx), p_r.shape[0] - 1)

    def val_at(arr):
        return float(arr[y_idx, x_idx])

    # Compute rate only for the producer cell
    p_r_cell = np.array([[val_at(p_r)]], dtype=float)
    sw_cell = np.array([[val_at(sw)]], dtype=float)
    perm_cell = np.array([[val_at(perm)]], dtype=float)
    q_cell_only, _ = compute_oil_rate(p_r_cell, sw_cell, perm_cell, p_wf, PROPS_TABLES)
    q_prod = float(np.sum(q_cell_only))
    q_total = q_prod
    q_cell = q_cell_full  # full-grid rates for stats

    rid_val = int(data.get("rid", torch.tensor(-1))) if hasattr(data, "get") else -1
    print(f"\n[Rate inputs] {label}: sample idx {idx}, rid={rid_val}")
    print("  Using predicted p_r and Sw for rate computation (producer cell only).")
    if fixed_pwf_bar is not None:
        print(f"  pwf (fixed, clamped): {p_wf:.3f} bar (requested {fixed_pwf_bar} bar)")
    else:
        print(f"  pwf (solved, clamped): {p_wf:.3f} bar")
    target_rm3d = STD_Q_SM3_D / float(np.mean(bo))
    print(f"  Target reservoir rate q_R = {STD_Q_SM3_D}/Bo_mean: {target_rm3d:.2f} m3/d")
    print(f"  Achieved q_total (producer cell only): {q_total:.2f} m3/d")
    print("  Producer-cell inputs:")
    print(f"    p_r: {val_at(p_r):.4f} bar")
    print(f"    Sw: {val_at(sw):.6f}")
    print(f"    perm: {val_at(perm):.4f} mD")
    print(f"    Bo: {val_at(bo):.6f}")
    print(f"    mu: {val_at(mu_cP):.6f} cP ({val_at(mu_cP)*1e-3:.6e} Pa.s)")
    print(f"    kro: {val_at(kro):.6f}")
    # WI inputs
    re = 0.14 * math.sqrt(DX * DY)
    ln_term = math.log(re / RW) + SKIN_DEFAULT
    k_mD_pc = val_at(perm)
    k_m2_pc = k_mD_pc * 9.869233e-16
    wi_pc = val_at(wi)
    print(f"    WI inputs: k={k_mD_pc:.4f} mD ({k_m2_pc:.4e} m2), h={DZ} m, re={re:.3f} m, rw={RW} m, ln(re/rw)+s={ln_term:.4f}")
    delta_p_pc_bar = val_at(delta_p_bar)
    delta_p_pc_pa = delta_p_pc_bar * 1e5
    mobility_pc = val_at(mobility)
    pi_pc_m3d_bar = wi_pc * mobility_pc * 86400.0 * 1e5  # m3/d/bar (since q = WI*mob*Δp(Pa)*86400)
    print(f"    WI: {wi_pc:.6e} (m^3)")
    print(f"    delta_p: {delta_p_pc_bar:.6f} bar ({delta_p_pc_pa:.3e} Pa)")
    print(f"    mobility: {mobility_pc:.6f} 1/(Pa.s)")
    print(f"    PI = WI*mobility*86400*1e5: {pi_pc_m3d_bar:.6e} m3/d/bar")
    print(f"    q_cell (producer): {q_prod:.4f} m3/d")
    print("  Field stats (min/mean/max):")
    print(f"    p_r: {stats(p_r)} bar")
    print(f"    Sw: {stats(sw)}")
    print(f"    perm (mD): {stats(perm)}")
    print(f"    Bo: {stats(bo)}")
    print(f"    mu (cP): {stats(mu_cP)}")
    print(f"    kro: {stats(kro)}")
    print(f"    WI: {stats(wi)}")
    print(f"    delta_p (bar): {stats(delta_p_bar)}")
    print(f"    mobility (1/(Pa.s)): {stats(mobility)}")
    print(f"    q_cell (m3/d): {stats(q_cell)}")


def load_custom_dataset(
    path,
    batch_size=32,
    train_frac=0.8,
    time_indices=None,
    super_res=(40, 44),
    fine_path=None,
    shuffle=True,
):
    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, x, y, sg, idx, rid, qo):
            self.x = x
            self.y = y
            self.sg = sg
            self.idx = idx
            self.rid = rid
            self.qo = qo

        def __len__(self):
            return self.x.shape[0]

        def __getitem__(self, i):
            return {
                "x": self.x[i],
                "y": self.y[i],
                "sg": self.sg[i],
                "idx": self.idx[i],
                "rid": self.rid[i],
                "qo": self.qo[i],
            }

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Coarse dataset not found at {path}")
    with gzip.open(path, "rb") as f:
        raw = pickle.load(f)

    inputs = {}
    if USE_CHANNELS["perm"]:
        inputs["perm"] = torch.flip(torch.from_numpy(raw["permeability"]).float().squeeze(1), dims=[-2])
    if USE_CHANNELS["poro"]:
        inputs["poro"] = torch.flip(torch.from_numpy(raw["porosity"]).float().squeeze(1), dims=[-2])
    if USE_CHANNELS["krwr"]:
        inputs["krwr"] = torch.flip(torch.from_numpy(raw["KRWR"]).float().squeeze(1), dims=[-2])
    if USE_CHANNELS["sowcr"]:
        inputs["sowcr"] = torch.flip(torch.from_numpy(raw["SOWCR"]).float().squeeze(1), dims=[-2])
    if USE_CHANNELS["pini"]:
        inputs["pini"] = torch.flip(torch.from_numpy(raw["Pini"]).float().squeeze(1), dims=[-2])
    if USE_CHANNELS["sini"]:
        inputs["sini"] = torch.flip(torch.from_numpy(raw["Sini"]).float().squeeze(1), dims=[-2])  # initial water sat
    input_order = [k for k, v in USE_CHANNELS.items() if v]
    x = torch.cat([inputs[k] for k in input_order], dim=1)  # (N,C,H,W)
    # Realization ids if present; fall back to arange
    if "realization_id" in raw:
        real_ids = torch.from_numpy(raw["realization_id"]).long()
    else:
        real_ids = torch.arange(x.shape[0])

    # select timestep for both targets, keep channel dim
    press_all = torch.from_numpy(raw["Pressure"]).float()
    water_all = torch.from_numpy(raw["Water_saturation"]).float()
    gas_all = torch.from_numpy(raw["Gas_saturation"]).float() if "Gas_saturation" in raw else None
    qo_all = torch.from_numpy(raw["Qo"]).float() if "Qo" in raw else None
    press_all = torch.flip(press_all, dims=[-2])
    water_all = torch.flip(water_all, dims=[-2])
    if gas_all is not None:
        gas_all = torch.flip(gas_all, dims=[-2])
    if qo_all is not None:
        qo_all = torch.flip(qo_all, dims=[-2])
    # time_indices handling
    if time_indices is None:
        time_indices = ACTIVE_TIME_INDICES if ACTIVE_TIME_INDICES else [0]
    time_indices = sorted(time_indices)
    for ti in time_indices:
        assert 0 <= ti < press_all.shape[1], f"time_index {ti} out of range"
    press_sel = press_all[:, time_indices, 0, ...]  # (N,T,H,W)
    water_sel = water_all[:, time_indices, 0, ...]  # (N,T,H,W)
    if gas_all is not None:
        gas = gas_all[:, time_indices, 0, ...]  # (N,T,H,W)
    else:
        gas = torch.zeros_like(water_sel)
    if qo_all is not None:
        qo_sel = qo_all[:, time_indices, 0, ...]
    else:
        qo_sel = torch.zeros_like(water_sel)
    # stack along channel: [P_t0...P_tn, Sw_t0...Sw_tn]
    y = torch.cat([press_sel, water_sel], dim=1)  # (N,2*T,H,W)

    coarse_orig_idx = torch.arange(x.shape[0])

    # Optional fine-grid data (for super-res)
    fine_data = None
    if super_res and fine_path is not None:
        fine_path = Path(fine_path)
        if not fine_path.exists():
            raise FileNotFoundError(f"Fine dataset not found at {fine_path}")
        with gzip.open(fine_path, "rb") as f:
            fine_raw = pickle.load(f)
        required_keys = ["Pressure", "Water_saturation"]
        key_map = {
            "perm": "permeability",
            "poro": "porosity",
            "krwr": "KRWR",
            "sowcr": "SOWCR",
            "pini": "Pini",
            "sini": "Sini",
        }
        for k in input_order:
            required_keys.append(key_map[k])
        missing = [k for k in required_keys if k not in fine_raw]
        if missing:
            raise KeyError(
                f"Fine dataset {fine_path} is missing keys {missing}. Available keys: {list(fine_raw.keys())}"
            )
        f_inputs = {}
        if USE_CHANNELS["perm"]:
            f_inputs["perm"] = torch.flip(torch.from_numpy(fine_raw["permeability"]).float().squeeze(1), dims=[-2])
        if USE_CHANNELS["poro"]:
            f_inputs["poro"] = torch.flip(torch.from_numpy(fine_raw["porosity"]).float().squeeze(1), dims=[-2])
        if USE_CHANNELS["krwr"]:
            f_inputs["krwr"] = torch.flip(torch.from_numpy(fine_raw["KRWR"]).float().squeeze(1), dims=[-2])
        if USE_CHANNELS["sowcr"]:
            f_inputs["sowcr"] = torch.flip(torch.from_numpy(fine_raw["SOWCR"]).float().squeeze(1), dims=[-2])
        if USE_CHANNELS["pini"]:
            f_inputs["pini"] = torch.flip(torch.from_numpy(fine_raw["Pini"]).float().squeeze(1), dims=[-2])
        if USE_CHANNELS["sini"]:
            f_inputs["sini"] = torch.flip(torch.from_numpy(fine_raw["Sini"]).float().squeeze(1), dims=[-2])
        f_press_all = torch.from_numpy(fine_raw["Pressure"]).float()
        f_water_all = torch.from_numpy(fine_raw["Water_saturation"]).float()
        f_gas_all = torch.from_numpy(fine_raw["Gas_saturation"]).float() if "Gas_saturation" in fine_raw else None
        f_press_all = torch.flip(f_press_all, dims=[-2])
        f_water_all = torch.flip(f_water_all, dims=[-2])
        if f_gas_all is not None:
            f_gas_all = torch.flip(f_gas_all, dims=[-2])
        f_real_ids = torch.from_numpy(fine_raw["realization_id"]).long() if "realization_id" in fine_raw else torch.arange(f_perm.shape[0])
        f_press = f_press_all[:, time_index]
        f_water = f_water_all[:, time_index]
        f_y = torch.cat([f_press, f_water], dim=1)
        f_gas = f_gas_all[:, time_index].squeeze(1) if f_gas_all is not None else torch.zeros_like(f_water).squeeze(1)
        f_x = torch.cat([f_inputs[k] for k in input_order], dim=1)
        fine_data = {
            "x": f_x,
            "y": f_y,
            "sg": f_gas,
            "rid": f_real_ids,
            "orig_idx": torch.arange(f_x.shape[0]),
        }

    # Align coarse/fine on realization_id (intersection), then shuffle jointly
    if fine_data is not None:
        coarse_rids_set = set(real_ids.tolist())
        fine_rids_set = set(fine_data["rid"].tolist())
        common_rids = sorted(coarse_rids_set & fine_rids_set)
        if not common_rids:
            raise ValueError("No matching realization_id between coarse and fine datasets.")
        common_rids_t = torch.tensor(common_rids, dtype=torch.long)

        def first_idx_for_rid(rids, rid_val):
            return torch.nonzero(rids == rid_val, as_tuple=True)[0][0]

        coarse_order = torch.tensor([first_idx_for_rid(real_ids, r) for r in common_rids_t])
        fine_order = torch.tensor([first_idx_for_rid(fine_data["rid"], r) for r in common_rids_t])

        x = x[coarse_order]
        y = y[coarse_order]
        gas = gas[coarse_order]
        real_ids = real_ids[coarse_order]
        coarse_orig_idx = coarse_orig_idx[coarse_order]

        fine_data = {
            k: v[fine_order] if torch.is_tensor(v) else v
            for k, v in fine_data.items()
        }

    n_total = x.shape[0]
    if n_total == 0:
        raise ValueError("No samples remaining after alignment.")
    order = torch.randperm(n_total) if shuffle else torch.arange(n_total)

    def reord(t):
        return t[order]

    x = reord(x)
    y = reord(y)
    gas = reord(gas)
    qo_sel = reord(qo_sel)
    real_ids = reord(real_ids)
    coarse_orig_idx = reord(coarse_orig_idx)
    if fine_data is not None:
        fine_data = {k: reord(v) if torch.is_tensor(v) else v for k, v in fine_data.items()}

    n_train = max(1, int(train_frac * n_total))

    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]
    train_sg, test_sg = gas[:n_train], gas[n_train:]
    train_qo, test_qo = qo_sel[:n_train], qo_sel[n_train:]
    train_idx, test_idx = coarse_orig_idx[:n_train], coarse_orig_idx[n_train:]
    train_rid, test_rid = real_ids[:n_train], real_ids[n_train:]

    # Debug: print per-channel stats before fitting normalizer
    with torch.no_grad():
        chan_mean = train_x.mean(dim=(0, 2, 3))
        chan_std = train_x.std(dim=(0, 2, 3))
        print("Input channel mean:", chan_mean)
        print("Input channel std:", chan_std)
    in_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    in_norm.fit(train_x)
    # Pini is constant in the dataset; avoid divide-by-zero by neutralizing its normalization
    if in_norm.std.shape[0] >= 5 and in_norm.std[4] == 0:
        in_norm.std[4] = 1.0
        in_norm.inv_std[4] = 1.0
        in_norm.mean[4] = 0.0
    out_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    out_norm.fit(train_y)
    processor = DefaultDataProcessor(in_normalizer=in_norm, out_normalizer=out_norm)

    coarse_h, coarse_w = train_x.shape[-2:]

    train_loader = DataLoader(
        IndexedDataset(train_x, train_y, train_sg, train_idx, train_rid, train_qo),
        batch_size=batch_size,
        shuffle=True,
    )

    test_loaders = {
        "base": DataLoader(
            IndexedDataset(test_x, test_y, test_sg, test_idx, test_rid, test_qo),
            batch_size=batch_size,
            shuffle=False,
        )
    }

    if super_res:
        if fine_data is not None:
            f_test_x = fine_data["x"][n_train:]
            f_test_y = fine_data["y"][n_train:]
            f_test_sg = fine_data["sg"][n_train:]
            f_test_rid = fine_data["rid"][n_train:]
            f_test_idx = test_idx  # keep coarse original idx for labelling
            fine_h, fine_w = f_test_x.shape[-2:]
            fine_key = f"{fine_h}x{fine_w}"
            if (fine_h, fine_w) == (coarse_h, coarse_w):
                raise ValueError(
                    f"Fine super-res data resolution {fine_h}x{fine_w} matches coarse {coarse_h}x{coarse_w}. "
                    "Provide a fine-grid dataset (e.g., 60x66) with matching realization_id."
                )
            test_loaders[fine_key] = DataLoader(
                IndexedDataset(f_test_x, f_test_y, f_test_sg, f_test_idx, f_test_rid),
                batch_size=batch_size,
                shuffle=False,
            )
        else:
            x_up = F.interpolate(test_x, size=super_res, mode="bicubic", align_corners=False)
            y_up = F.interpolate(test_y, size=super_res, mode="bicubic", align_corners=False)
            sg_up = F.interpolate(test_sg.unsqueeze(1), size=super_res, mode="bicubic", align_corners=False).squeeze(1)
            test_loaders[f"{super_res[0]}x{super_res[1]}"] = DataLoader(
                IndexedDataset(x_up, y_up, sg_up, test_idx, test_rid),
                batch_size=batch_size,
                shuffle=False,
            )

    return train_loader, test_loaders, processor


TIME_INDEX = DEFAULT_TIME_INDEX
train_loader, test_loaders, data_processor = load_custom_dataset(
    path="/home/azureuser/cloudfiles/code/Users/admin.bjorn.egil.ludvigsen/neuraloperator_ressim/examples/models/2d_x_data1_allreal_nx10ny11.pkl.gz",
    batch_size=32,
    train_frac=0.8,
    time_index=TIME_INDEX,
    super_res=(60, 66),
    fine_path="/home/azureuser/cloudfiles/code/Users/admin.bjorn.egil.ludvigsen/neuraloperator_ressim/examples/models/2d_x_data1_allreal_nx60ny66.pkl.gz",
)
data_processor = data_processor.to(device)
super_res_keys = [k for k in test_loaders if k != "base"]
super_res_key = super_res_keys[0] if super_res_keys else "base"
BASE_H, BASE_W = train_loader.dataset[0]["x"].shape[-2:]
print(f"BASE resolution: {BASE_H}x{BASE_W}  Super-res test: {super_res_key}")

# history
train_history = []
eval_history = []


class LoggingTrainer(Trainer):
    def log_training(
        self,
        epoch: int,
        time: float,
        avg_loss: float,
        train_err: float,
        avg_lasso_loss: float = None,
        lr: float = None,
    ):
        # ensure lr is populated so the log line includes it
        if lr is None:
            try:
                lr = self.optimizer.param_groups[0]["lr"]
            except Exception:
                lr = None
        train_history.append(
            {
                "epoch": epoch,
                "avg_loss": float(avg_loss),
                "train_err": float(train_err),
                "lr": float(lr) if lr is not None else None,
            }
        )
        # emit a single line with lr appended
        if lr is not None:
            print(f"[{epoch}] time={time:.2f}, lr={lr:.6f}, avg_loss={avg_loss:.4f}, train_err={train_err:.4f}")
        else:
            print(f"[{epoch}] time={time:.2f}, avg_loss={avg_loss:.4f}, train_err={train_err:.4f}")

    def log_eval(self, epoch: int, eval_metrics: dict):
        record = {"epoch": epoch}
        for k, v in eval_metrics.items():
            record[k] = float(v) if hasattr(v, "item") else v
        eval_history.append(record)
        super().log_eval(epoch=epoch, eval_metrics=eval_metrics)


def _ensure_4d(tensor):
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    return tensor


N_EPOCHS = 10000
OUT_CHANNELS = max(2, 2 * NUM_ACTIVE_TIMES)

model = FNO(
    n_modes=(5, 5),
    in_channels=len([k for k, v in USE_CHANNELS.items() if v]),
    out_channels=OUT_CHANNELS,  # pressure + water saturation per active timestep
    hidden_channels=24,
    projection_channel_ratio=2,
)
model = model.to(device)

n_params = count_model_params(model)
print(f"\nOur model has {n_params} parameters.")
sys.stdout.flush()

optimizer = AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
# Make the cosine schedule span the whole run to avoid frequent LR resets
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=N_EPOCHS)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100, eta_min=1e-5)

l2loss = LpLoss(d=2, p=2)
h1loss = H1Loss(d=2)

train_loss = h1loss
eval_losses = {"h1": h1loss, "l2": l2loss}

print("\n### MODEL ###\n", model)
print("\n### OPTIMIZER ###\n", optimizer)
print("\n### SCHEDULER ###\n", scheduler)
print("\n### LOSSES ###")
print(f"\n * Train: {train_loss}")
print(f"\n * Test: {eval_losses}")
sys.stdout.flush()

trainer = LoggingTrainer(
    model=model,
    n_epochs=N_EPOCHS,
    device=device,
    data_processor=data_processor,
    wandb_log=False,
    eval_interval=100,
    use_distributed=False,
    verbose=True,
)

trainer.train(
    train_loader=train_loader,
    test_loaders=test_loaders,
    optimizer=optimizer,
    scheduler=scheduler,
    regularizer=False,
    training_loss=train_loss,
    eval_losses=eval_losses,
)

log_peaceman_inputs()
log_rate_inputs_for_realization(
    model=model,
    data_processor=data_processor,
    dataset=test_loaders.get("base", next(iter(test_loaders.values()))).dataset,
    rid_target=0,
    label="test (base)",
    sample_idx=0,  # dynamic test sample 0
    fixed_pwf_bar=178.8,
)

# Switch to eval mode for plotting
model.eval()
data_processor.eval()

# training/eval curves
fig = plt.figure(figsize=(8, 5))
if train_history:
    epochs_train = [r["epoch"] for r in train_history]
    plt.plot(epochs_train, [r["train_err"] for r in train_history], label="train_err")
    plt.plot(epochs_train, [r["avg_loss"] for r in train_history], label="train_avg_loss")
if eval_history:
    metric_keys = set()
    for rec in eval_history:
        metric_keys.update([k for k in rec if k != "epoch"])
    for key in sorted(metric_keys):
        epochs_eval = [rec["epoch"] for rec in eval_history if key in rec]
        values = [rec[key] for rec in eval_history if key in rec]
        plt.plot(epochs_eval, values, label=f"eval_{key}")
plt.xlabel("Epoch")
plt.ylabel("Error")
plt.yscale("log")
plt.ylim(top=10)
plt.title("Training vs evaluation error")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fno_train_eval_pressure_sat.png", dpi=150)
plt.show()

# LR curve
epochs_lr = [r["epoch"] for r in train_history if r.get("lr") is not None]
lrs = [r["lr"] for r in train_history if r.get("lr") is not None]
if epochs_lr:
    fig_lr = plt.figure(figsize=(6, 3))
    plt.plot(epochs_lr, lrs, label="lr")
    plt.xlabel("Epoch")
    plt.ylabel("Learning rate")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("fno_lr.png", dpi=150)
    plt.show()


def plot_samples(
    samples,
    title,
    filename,
    label_prefix,
    limit_ticks=False,
    color_ranges=None,
    ternary_water=True,
    sample_indices=None,
):
    # Optional per-column color ranges
    # keys: perm, poro, krwr, sowcr, pini, sini, gt_press, pred_press, err_press, gt_water, pred_water, err_water
    if color_ranges is None:
        color_ranges = {
            "perm": (100, 10000),
            "poro": (0.05, 0.25),
            "krwr": (0.0, 0.7),
            "sowcr": (0.03, 0.13),
            "pini": (190, 195),
            "sini": (0.05, 0.7),
            "gt_press": (180, 200), "pred_press": (180, 200), 
            "err_press": (-2, 2), 
            "gt_water": (0.06, 0.75), "pred_water": (0.06, 0.75), 
            "err_water": (-0.1, 0.1)}

    input_cols = []
    for name in ["perm", "poro", "krwr", "sowcr", "pini", "sini"]:
        if USE_CHANNELS.get(name, False):
            input_cols.append(name)
    total_cols = len(input_cols) + 6  # inputs + (GT P, Pred P, Err P, GT W, Pred W, Err W)

    fig = plt.figure(constrained_layout=True, figsize=(3 * total_cols, 10))
    gs = fig.add_gridspec(5, total_cols, height_ratios=[0.2, 1, 1, 1, 0.05])
    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis("off")
    title_ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=12, fontweight="bold")
    cbar_axes = [fig.add_subplot(gs[4, j]) for j in range(total_cols)]
    colorbar_added = [False] * total_cols  # one per column
    cbar_labels = input_cols + [
        "GT pressure",
        "Pred pressure",
        "Error pressure",
        "GT water sat",
        "Pred water sat",
        "Error water sat",
    ]

    # validate sample indices
    if sample_indices is not None:
        idxs = [i for i in sample_indices if 0 <= i < len(samples)]
        if not idxs:
            print(f"Warning: provided sample_indices {sample_indices} are out of range for dataset of size {len(samples)}. Falling back to first 3.")
            idxs = list(range(min(3, len(samples))))
    else:
        idxs = list(range(min(3, len(samples))))
    for plot_row, index in enumerate(idxs):
        data = samples[index]
        data = data_processor.preprocess(data, batched=False)

        with torch.no_grad():
            x = _ensure_4d(data["x"])
            y = _ensure_4d(data["y"])
            out = model(x)

        # denormalize input for visualization
        x_denorm = (
            data_processor.in_normalizer.inverse_transform(x)
            if data_processor.in_normalizer is not None
            else x
        )
        x_den = x_denorm.squeeze(0)
        chan_data = {}
        idx_map = {name: i for i, name in enumerate(input_cols)}
        for name, idx in idx_map.items():
            chan_data[name] = x_den[idx].detach().cpu()
        y_press = y.squeeze(0)[0].detach().cpu()
        y_water = y.squeeze(0)[1].detach().cpu()
        sg = data.get("sg", torch.zeros_like(y_press))
        # denormalize targets and outputs to physical units
        if data_processor.out_normalizer is not None:
            y_den = data_processor.out_normalizer.inverse_transform(y)
            out_den = data_processor.out_normalizer.inverse_transform(out)
        else:
            y_den, out_den = y, out
        y_press_phys = y_den.squeeze(0)[0].detach().cpu()
        y_water_phys = y_den.squeeze(0)[1].detach().cpu()
        out_press_phys = out_den.squeeze(0)[0].detach().cpu()
        out_water_phys = out_den.squeeze(0)[1].detach().cpu()
        out_water_phys = torch.clamp(out_water_phys, 0.0, 1.0)
        y_water_phys = torch.clamp(y_water_phys, 0.0, 1.0)
        out_press = out_press_phys
        out_water = out_water_phys
        y_press = y_press_phys
        y_water = y_water_phys
        err_press = out_press - y_press
        err_water = out_water - y_water

        orig_idx = int(data.get("idx", torch.tensor(-1)))
        rid = int(data.get("rid", torch.tensor(-1)))
        sample_label = f"{label_prefix} {index} (orig {orig_idx}, rid {rid}), t={TIME_INDEX}"
        sample_slug = sample_label.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")

        # Peaceman oil rate diagnostics (reservoir m^3/d) for GT and prediction
        rate_info = None
        if PROPS_TABLES is not None and "perm" in chan_data:
            perm_grid = chan_data["perm"]
            target_sm3_d = STD_Q_SM3_D
            p_wf_gt, q_gt = solve_pwf_for_target_rate(
                y_press, y_water, perm_grid, target_sm3_d, PROPS_TABLES
            )
            p_wf_pred, q_pred = solve_pwf_for_target_rate(
                out_press, out_water, perm_grid, target_sm3_d, PROPS_TABLES
            )
            bo_gt = float(np.mean(interpolate_props(y_press, y_water, PROPS_TABLES)[0]))
            bo_pred = float(np.mean(interpolate_props(out_press, out_water, PROPS_TABLES)[0]))
            target_rm3d_gt = target_sm3_d / bo_gt
            target_rm3d_pred = target_sm3_d / bo_pred
            rate_info = {
                "p_wf_gt": p_wf_gt,
                "q_gt": q_gt,
                "p_wf_pred": p_wf_pred,
                "q_pred": q_pred,
                "target_rm3d_gt": target_rm3d_gt,
                "target_rm3d_pred": target_rm3d_pred,
            }
            print(
                f"[Rate] {sample_label}: GT pwf={p_wf_gt:.2f} bar -> q={q_gt:.1f} m3/d (target ~{target_rm3d_gt:.1f}); "
                f"Pred pwf={p_wf_pred:.2f} bar -> q={q_pred:.1f} m3/d (target ~{target_rm3d_pred:.1f})"
            )
            try:
                fig_rate, ax_rate = plt.subplots(figsize=(3.5, 2.5))
                bars = ["GT", "Pred"]
                vals = [q_gt, q_pred]
                ax_rate.bar(bars, vals, color=["tab:blue", "tab:orange"])
                ax_rate.axhline(target_rm3d_gt, color="tab:green", linestyle="--", label="Target (GT Bo)")
                ax_rate.set_ylabel("Oil rate (Rm³/d)")
                ax_rate.set_title(sample_label)
                ax_rate.legend(fontsize=7)
                ax_rate.tick_params(labelsize=8)
                plt.tight_layout()
                rate_fname = f"fno_rate_{sample_slug}.png"
                fig_rate.savefig(rate_fname, dpi=120)
                plt.close(fig_rate)
                print(f"[Rate plot] saved {rate_fname}")
            except Exception as exc:
                print(f"Warning: failed to plot rate for {sample_label}: {exc}")

        # Rotate 90 degrees to correct orientation (flip both axes)
        def rot(img):
            return torch.rot90(img, k=-1, dims=(0, 1))

        chan_rot = {k: rot(v) for k, v in chan_data.items()}
        y_press_rot = rot(y_press)
        y_water_rot = rot(y_water)
        sg_rot = rot(sg)
        out_press_rot = rot(out_press)
        out_water_rot = rot(out_water)
        err_press_rot = rot(err_press)
        err_water_rot = rot(err_water)

        # determine spatial dims from first available input channel, else from target
        if chan_rot:
            first_img = next(iter(chan_rot.values()))
        else:
            first_img = y_press_rot
        h, w = first_img.shape  # rotated dims

        def make_ticks(n):
            if not limit_ticks or n <= 10:
                return list(range(n))
            step = max((n - 1) // 8, 1)
            ticks = list(range(0, n, step))
            if ticks[-1] != n - 1:
                ticks.append(n - 1)
            return ticks

        xticks = make_ticks(w)
        yticks = make_ticks(h)

        injector = (0, 5)  # (x, y) in original grid
        producer = (9, 5)

        def show(ax, img, title=None, ylabel=None, cmap=None, add_legend=False, col_idx=0, clim=None):
            vmin, vmax = (None, None)
            norm = None
            use_cmap = cmap
            if col_idx == 0:
                use_cmap = petrel_cmap
                if clim is not None:
                    vmin, vmax = clim
                    norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)
            else:
                if clim is not None:
                    vmin, vmax = clim
            extent = [0, w, 0, h]
            if img.ndim == 3:  # RGB image
                im = ax.imshow(img, origin="lower", extent=extent)
            elif norm is not None:
                im = ax.imshow(img, origin="lower", cmap=use_cmap, norm=norm, extent=extent)
            else:
                im = ax.imshow(img, origin="lower", cmap=use_cmap, vmin=vmin, vmax=vmax, extent=extent)
            if title:
                ax.set_title(title, pad=8)
            # grid lines: major (labels) and minor (every cell)
            # ax.set_xticks(range(w), minor=True)
            # ax.set_yticks(range(h), minor=True)                
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_xlim(0, w)
            ax.set_ylim(0, h)
            ax.set_xlabel("x-index", fontsize=8)
            ax.set_ylabel(ylabel if ylabel is not None else "y-index", fontsize=8)
            ax.tick_params(labelsize=6)
            ax.set_aspect("equal")
            # ax.grid(color="lightgray", linewidth=0.15, linestyle="-", alpha=0.4)
            # ax.grid(which="minor", color="lightgray", linewidth=0.15, linestyle="-", alpha=0.4)
            # scale well locations to current resolution (no rotation applied to coordinates)
            scale_x = w / BASE_H
            scale_y = h / BASE_W
            # flip marker y to account for flipped data
            inj_y_idx = h - injector[1] - 1
            prod_y_idx = h - producer[1] - 1
            inj_x = (injector[0] + 0.5) * scale_x - 0.5
            inj_y = (inj_y_idx + 0.5) * scale_y - 0.5
            prod_x = (producer[0] + 0.5) * scale_x - 0.5
            prod_y = (prod_y_idx + 0.5) * scale_y - 0.5
            ax.scatter(inj_x, inj_y, marker="x", color="cyan", s=20, linewidths=2)
            ax.scatter(prod_x, prod_y, marker="o", facecolors="none", edgecolors="lime", s=20, linewidths=2)
            # colorbar on dedicated top row only
            if not colorbar_added[col_idx]:
                cax = cbar_axes[col_idx]
                cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
                cbar.ax.tick_params(labelsize=6)
                # show min/max ticks explicitly
                cmin, cmax = im.get_clim()
                cbar.set_ticks([cmin, cmax])
                cbar.set_ticklabels([f"{cmin:.3g}", f"{cmax:.3g}"])
                cbar.set_label(cbar_labels[col_idx], fontsize=7)
                colorbar_added[col_idx] = True

        # columns: selected inputs, gt pressure, pred pressure, error pressure, gt water, pred water, error water
        col_idx = 0
        for name in input_cols:
            show(
                fig.add_subplot(gs[plot_row + 1, col_idx]),
                chan_rot[name],
                title=name.upper() if plot_row == 0 else None,
                ylabel=f"{sample_label}\n(y index)" if col_idx == 0 else None,
                cmap="viridis",
                col_idx=col_idx,
                clim=color_ranges.get(name),
            )
            col_idx += 1
        show(
            fig.add_subplot(gs[plot_row + 1, col_idx]),
            y_press_rot,
            title="GT P" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=col_idx,
            clim=color_ranges.get("gt_press"),
        )
        col_idx += 1
        show(
            fig.add_subplot(gs[plot_row + 1, col_idx]),
            out_press_rot,
            title="Pred P" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=col_idx,
            clim=color_ranges.get("pred_press"),
        )
        col_idx += 1
        show(
            fig.add_subplot(gs[plot_row + 1, col_idx]),
            err_press_rot,
            title="Error P (pred-gt)" if plot_row == 0 else None,
            cmap="coolwarm",
            col_idx=col_idx,
            clim=color_ranges.get("err_press"),
        )
        col_idx += 1
        if ternary_water:
            # build RGB from saturations: R=gas, G=oil, B=water
            oil_rot = torch.clamp(1.0 - y_water_rot - sg_rot, min=0.0)
            oil_rot = torch.clamp(oil_rot, max=1.0)
            oil_rot = oil_rot.to(y_water_rot.dtype)
            gt_rgb = torch.stack(
                [
                    sg_rot,
                    oil_rot,
                    torch.clamp(y_water_rot, min=0.0, max=1.0),
                ],
                dim=-1,
            ).detach().cpu().numpy()
            out_oil_rot = torch.clamp(1.0 - out_water_rot - sg_rot, min=0.0)
            out_oil_rot = torch.clamp(out_oil_rot, max=1.0)
            pred_rgb = torch.stack(
                [
                    sg_rot,
                    out_oil_rot,
                    torch.clamp(out_water_rot, min=0.0, max=1.0),
                ],
                dim=-1,
            ).detach().cpu().numpy()
            show(
                fig.add_subplot(gs[plot_row + 1, col_idx]),
                gt_rgb,
                title="GT Sw" if plot_row == 0 else None,
                col_idx=col_idx,
            )
            col_idx += 1
            show(
                fig.add_subplot(gs[plot_row + 1, col_idx]),
                pred_rgb,
                title="Pred Sw)" if plot_row == 0 else None,
                col_idx=col_idx,
            )
            col_idx += 1
        else:
            show(
                fig.add_subplot(gs[plot_row + 1, col_idx]),
                y_water_rot,
                title="GT Sw" if plot_row == 0 else None,
                cmap="viridis",
                col_idx=col_idx,
                clim=color_ranges.get("gt_water"),
            )
            col_idx += 1
            show(
                fig.add_subplot(gs[plot_row + 1, col_idx]),
                out_water_rot,
                title="Pred water sat" if plot_row == 0 else None,
                cmap="viridis",
                col_idx=col_idx,
                clim=color_ranges.get("pred_water"),
            )
            col_idx += 1
        show(
            fig.add_subplot(gs[plot_row + 1, col_idx]),
            err_water_rot,
            title="Error Sw (pred-gt)" if plot_row == 0 else None,
            cmap="coolwarm",
            col_idx=col_idx,
            clim=color_ranges.get("err_water"),
        )

    # fig.suptitle(title, y=0.98)
    plt.savefig(filename, dpi=150)
    plt.show()


# Train samples (coarse; show all ticks)
plot_samples(
    samples=train_loader.dataset,
    title="FNO predictions on training samples (pressure + water)", 
    filename="fno_predictions_train_press_water.png",
    label_prefix="Train sample",
    limit_ticks=False,
    sample_indices=[0,1,2],  # e.g., [0, 5, 10] within train set
)

# Test base resolution (coarse; show all ticks)
plot_samples(
    samples=test_loaders["base"].dataset,
    title="FNO predictions on base test samples (pressure + water)",
    filename="fno_predictions_base_press_water.png",
    label_prefix="Test sample",
    limit_ticks=False,
    sample_indices=[0,1,2],  # e.g., [0, 5, 10] within base test set
)

# Super-res (limit ticks to first/last plus up to 8 interior)
plot_samples(
    samples=test_loaders[super_res_key].dataset,
    title=f"Zero-shot super-resolution ({super_res_key}) predictions (pressure + water)",
    filename="fno_predictions_superres_press_water.png",
    label_prefix=f"Super-res {super_res_key}",
    limit_ticks=True,
    sample_indices=[0,1,2],  # e.g., [0, 5, 10] within super-res test set
)
