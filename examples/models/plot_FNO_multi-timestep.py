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
import random
import io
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
from reservoir.wells.well_inflow_performance import (
    compute_oil_rate,
    interpolate_props,
    log_peaceman_inputs,
    parse_minc_tables,
    peaceman_well_index,
    solve_pwf_for_target_rate,
)
from reservoir.data.ecl_dates import ECLIPSE_REPORT_DATES, build_report_datetime_map

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from itertools import islice

# Toggle individual input channels (all default to True)
USE_CHANNELS = {
    "perm": True,
    "poro": True,
    "krwr": True,
    "sowcr": True,
    "pini": False,
    "sini": True,
}
# Option: use connection phase rates from X_data1 (Qo/Qw/Qg) as GT instead of bhp file (X_data2)
USE_CONN_RATES_GT = True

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

try:
    PROPS_TABLES = parse_minc_tables(MINC_PATH)
except Exception as exc:
    raise RuntimeError(f"Failed to parse MINC tables from {MINC_PATH}: {exc}")
GIF_FRAME_DURATION = 1.5  # seconds per frame in GIFs
RATE_PLOT_FONT = 6  # base font size for rate vs time plots
RATE_X_TICKS = None  # list of report numbers or None for default
RATE_RIGHT_Y_TICKS = None  # list of ticks for right y-axis or None
RATE_MARKER_SIZE = 3  # marker size for rate/pred/BHP curves
RATE_LEFT_Y_LIMS = None  # tuple (ymin, ymax) or None
RATE_RIGHT_Y_LIMS = None  # tuple (ymin, ymax) or None

# Report steps available in current dataset (35 timesteps used for training)
STEPPIS_REPORTS = [
    0, 11, 17, 23, 29, 35, 41, 47, 53, 59, 65, 71, 77, 83, 89,
    95, 101, 107, 113, 119, 125, 131, 137, 143, 149, 155, 161, 167,
    173, 179, 185, 190, 195, 200, 205
]
# Optional enable/disable per report; set True for active timesteps (default: 8 enabled)
ENABLED_REPORTS = [11, 17, 23, 29, 35, 41, 47, 53, 59, 77, 95, 125, 155, 185, 190, 195, 200, 205]
STEPPIS_ENABLED = {r: (r in ENABLED_REPORTS) for r in STEPPIS_REPORTS}
# Map report -> index in the 32-step dataset ordering
STEPPIS_REPORT_TO_INDEX = {r: i for i, r in enumerate(STEPPIS_REPORTS)}
# Active time indices derived from enabled reports
missing_enabled = [r for r in ENABLED_REPORTS if r not in STEPPIS_REPORT_TO_INDEX]
if missing_enabled:
    print(f"[WARN] Enabled reports not present in STEPPIS_REPORTS and will be skipped: {missing_enabled}")
ACTIVE_REPORTS = [r for r in ENABLED_REPORTS if r in STEPPIS_REPORT_TO_INDEX]
if not ACTIVE_REPORTS:
    ACTIVE_REPORTS = [59]
ACTIVE_TIME_INDICES = [STEPPIS_REPORT_TO_INDEX[r] for r in ACTIVE_REPORTS]
NUM_ACTIVE_TIMES = len(ACTIVE_TIME_INDICES)
# Fallback to original TIME_INDEX=10 (report 59) if none enabled
DEFAULT_TIME_INDEX = ACTIVE_TIME_INDICES[0] if ACTIVE_TIME_INDICES else 10
PLOT_TIME_IDX = 4  # use 5th enabled timestep for static plots/rate diag (index within enabled list)

ECLIPSE_REPORT_TO_DATETIME = build_report_datetime_map()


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
    print("  Using predicted p_r and Sw for inflow performance (producer cell only).")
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
    # Transmissibility inputs (Twj)
    re = 0.14 * math.sqrt(DX * DY)  # pressure equivalent radius (Cartesian, isotropic)
    ln_term = math.log(re / RW) + SKIN_DEFAULT
    k_mD_pc = val_at(perm)
    k_m2_pc = k_mD_pc * 9.869233e-16
    wi_pc = val_at(wi)
    print(f"    Twj inputs: k={k_mD_pc:.4f} mD ({k_m2_pc:.4e} m2), h={DZ} m, re={re:.3f} m, rw={RW} m, ln(re/rw)+s={ln_term:.4f}")
    delta_p_pc_bar = val_at(delta_p_bar)
    delta_p_pc_pa = delta_p_pc_bar * 1e5
    mobility_pc = val_at(mobility)
    pi_pc_m3d_bar = wi_pc * mobility_pc * 86400.0 * 1e5  # m3/d/bar (since q = WI*mob*Δp(Pa)*86400)
    print(f"    Twj: {wi_pc:.6e} (m^3)")
    print(f"    delta_p: {delta_p_pc_bar:.6f} bar ({delta_p_pc_pa:.3e} Pa)")
    print(f"    mobility: {mobility_pc:.6f} 1/(Pa.s)")
    print(f"    PI = Twj*Mp*86400*1e5: {pi_pc_m3d_bar:.6e} m3/d/bar")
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
    bhp_path=None,
    batch_size=32,
    train_frac=0.8,
    time_indices=None,
    super_res=(40, 44),
    fine_path=None,
    shuffle=True,
):
    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, x, y, sg, idx, rid, qo, bhp, qo_gt):
            self.x = x
            self.y = y
            self.sg = sg
            self.idx = idx
            self.rid = rid
            self.qo = qo
            self.bhp = bhp
            self.qo_gt = qo_gt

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
                "bhp": self.bhp[i],
                "qo_gt": self.qo_gt[i],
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
    # Optional BHP/oil_rate from separate file
    bhp_map = {}
    qo_gt_map = {}
    if bhp_path:
        bhp_path = Path(bhp_path)
        if not bhp_path.exists():
            print(f"[WARN] BHP file not found at {bhp_path}, continuing with constant pwf.")
        else:
            with gzip.open(bhp_path, "rb") as f:
                bhp_raw = pickle.load(f)
            if "raw_well_production" in bhp_raw:
                for rid_key, well_dict in bhp_raw["raw_well_production"].items():
                    if "PRODUCER" in well_dict and "bhp" in well_dict["PRODUCER"]:
                        bhp_map[int(rid_key)] = np.array(well_dict["PRODUCER"]["bhp"])
                    if "PRODUCER" in well_dict and "oil_rate" in well_dict["PRODUCER"]:
                        qo_gt_map[int(rid_key)] = np.array(well_dict["PRODUCER"]["oil_rate"])
            else:
                print(f"[WARN] BHP file at {bhp_path} does not contain 'raw_well_production'; skipping BHP.")
    press_all = torch.flip(press_all, dims=[-2])
    water_all = torch.flip(water_all, dims=[-2])
    if gas_all is not None:
        gas_all = torch.flip(gas_all, dims=[-2])
    if qo_all is not None:
        qo_all = torch.flip(qo_all, dims=[-2])
    # time_indices handling (guard against requested > available)
    if time_indices is None:
        time_indices = ACTIVE_TIME_INDICES if ACTIVE_TIME_INDICES else [0]
    time_indices = sorted(time_indices)
    max_t = press_all.shape[1]
    valid_time_indices = [ti for ti in time_indices if 0 <= ti < max_t]
    if len(valid_time_indices) < len(time_indices):
        dropped = [ti for ti in time_indices if ti not in valid_time_indices]
        print(f"[WARN] Dropping time indices not present in coarse data (max index {max_t-1}): {dropped}")
    time_indices = valid_time_indices if valid_time_indices else [0]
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
    # Build GT rate vector from X_data1 connection rates (sum over all connections)
    conn_rate_gt = qo_sel.sum(dim=(-2, -1))  # (N, T)
    bhp_sel = []
    qo_gt_sel = []
    for rid_val in real_ids.tolist():
        if rid_val in bhp_map:
            bhp_vec = bhp_map[rid_val]
            if len(bhp_vec) >= max(time_indices) + 1:
                bhp_sel.append(torch.tensor(bhp_vec[time_indices], dtype=torch.float32))
                continue
        bhp_sel.append(torch.full((len(time_indices),), float(178.8)))
        # oil_rate GT
    for i, rid_val in enumerate(real_ids.tolist()):
        if USE_CONN_RATES_GT:
            qo_gt_sel.append(conn_rate_gt[i])
        elif rid_val in qo_gt_map and len(qo_gt_map[rid_val]) >= max(time_indices) + 1:
            qo_gt_sel.append(torch.tensor(qo_gt_map[rid_val][time_indices], dtype=torch.float32))
        else:
            qo_gt_sel.append(torch.zeros((len(time_indices),), dtype=torch.float32))
    bhp_sel = torch.stack(bhp_sel, dim=0)  # (N,T)
    qo_gt_sel = torch.stack(qo_gt_sel, dim=0)  # (N,T)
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
        f_qo_all = torch.from_numpy(fine_raw["Qo"]).float() if "Qo" in fine_raw else None
        f_bhp_all = None
        f_press_all = torch.flip(f_press_all, dims=[-2])
        f_water_all = torch.flip(f_water_all, dims=[-2])
        if f_gas_all is not None:
            f_gas_all = torch.flip(f_gas_all, dims=[-2])
        if f_qo_all is not None:
            f_qo_all = torch.flip(f_qo_all, dims=[-2])
        f_real_ids = torch.from_numpy(fine_raw["realization_id"]).long() if "realization_id" in fine_raw else torch.arange(f_press_all.shape[0])
        f_max_t = f_press_all.shape[1]
        f_valid_time_indices = [ti for ti in time_indices if 0 <= ti < f_max_t]
        if len(f_valid_time_indices) < len(time_indices):
            dropped = [ti for ti in time_indices if ti not in f_valid_time_indices]
            print(f"[WARN] Dropping time indices not present in fine data (max index {f_max_t-1}): {dropped}")
        f_time_indices = f_valid_time_indices if f_valid_time_indices else [0]
        f_press_sel = f_press_all[:, f_time_indices, 0, ...]
        f_water_sel = f_water_all[:, f_time_indices, 0, ...]
        if f_gas_all is not None:
            f_gas = f_gas_all[:, f_time_indices, 0, ...]
        else:
            f_gas = torch.zeros_like(f_water_sel)
        if f_qo_all is not None:
            f_qo_sel = f_qo_all[:, f_time_indices, 0, ...]
        else:
            f_qo_sel = torch.zeros_like(f_water_sel)
        f_bhp_sel = torch.zeros((f_press_sel.shape[0], len(f_time_indices)), dtype=torch.float32)
        f_y = torch.cat([f_press_sel, f_water_sel], dim=1)
        f_x = torch.cat([f_inputs[k] for k in input_order], dim=1)
        fine_data = {
            "x": f_x,
            "y": f_y,
            "sg": f_gas,
            "qo": f_qo_sel,
            "bhp": f_bhp_sel,
            "qo_gt": f_qo_sel,  # fallback GT if needed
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
    bhp_sel = reord(bhp_sel)
    real_ids = reord(real_ids)
    coarse_orig_idx = reord(coarse_orig_idx)
    if fine_data is not None:
        fine_data = {k: reord(v) if torch.is_tensor(v) else v for k, v in fine_data.items()}

    n_train = max(1, int(train_frac * n_total))

    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]
    train_sg, test_sg = gas[:n_train], gas[n_train:]
    train_qo, test_qo = qo_sel[:n_train], qo_sel[n_train:]
    train_bhp, test_bhp = bhp_sel[:n_train], bhp_sel[n_train:]
    train_qo_gt, test_qo_gt = qo_gt_sel[:n_train], qo_gt_sel[n_train:]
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
        IndexedDataset(train_x, train_y, train_sg, train_idx, train_rid, train_qo, train_bhp, train_qo_gt),
        batch_size=batch_size,
        shuffle=True,
    )

    test_loaders = {
        "base": DataLoader(
            IndexedDataset(test_x, test_y, test_sg, test_idx, test_rid, test_qo, test_bhp, test_qo_gt),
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
                IndexedDataset(
                    f_test_x,
                    f_test_y,
                    f_test_sg,
                    f_test_idx,
                    f_test_rid,
                    fine_data["qo"][n_train:],
                    fine_data.get("bhp", torch.zeros_like(fine_data["qo"][n_train:])),
                    fine_data.get("qo_gt", torch.zeros_like(fine_data["qo"][n_train:])),
                ),
                batch_size=batch_size,
                shuffle=False,
            )
        else:
            x_up = F.interpolate(test_x, size=super_res, mode="bicubic", align_corners=False)
            y_up = F.interpolate(test_y, size=super_res, mode="bicubic", align_corners=False)
            sg_up = F.interpolate(test_sg.unsqueeze(1), size=super_res, mode="bicubic", align_corners=False).squeeze(1)
            test_loaders[f"{super_res[0]}x{super_res[1]}"] = DataLoader(
                IndexedDataset(x_up, y_up, sg_up, test_idx, test_rid, test_qo),
                batch_size=batch_size,
                shuffle=False,
            )

    return train_loader, test_loaders, processor


TIME_INDEX = DEFAULT_TIME_INDEX
train_loader, test_loaders, data_processor = load_custom_dataset(
    path="/home/azureuser/cloudfiles/code/Users/admin.bjorn.egil.ludvigsen/neuraloperator_ressim/examples/models/2d_x_data1_allreal_nx10ny11.pkl.gz",
    bhp_path="/home/azureuser/cloudfiles/code/Users/admin.bjorn.egil.ludvigsen/neuraloperator_ressim/examples/models/2d_x_data2_allreal.pkl.gz",
    batch_size=32,
    train_frac=0.8,
    time_indices=ACTIVE_TIME_INDICES,
    super_res=(60, 66),
    fine_path="/home/azureuser/cloudfiles/code/Users/admin.bjorn.egil.ludvigsen/neuraloperator_ressim/examples/models/2d_x_data1_allreal_nx60ny66.pkl.gz",
)
data_processor = data_processor.to(device)
super_res_keys = [k for k in test_loaders if k != "base"]
super_res_key = super_res_keys[0] if super_res_keys else "base"
BASE_H, BASE_W = train_loader.dataset[0]["x"].shape[-2:]
print(f"BASE resolution: {BASE_H}x{BASE_W}  Super-res test: {super_res_key}")

# Recompute active timestep count from loaded data (handles filtered/available timesteps)
NUM_ACTIVE_TIMES = train_loader.dataset[0]["y"].shape[0] // 2
OUT_CHANNELS = max(2, 2 * NUM_ACTIVE_TIMES)
print(f"Using {NUM_ACTIVE_TIMES} active timesteps -> OUT_CHANNELS={OUT_CHANNELS}")

# Build model after dataset so OUT_CHANNELS matches available timesteps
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


N_EPOCHS = 1000
h1loss = H1Loss(d=2)
l2loss = LpLoss(d=2, p=2)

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

log_peaceman_inputs(
    dx=DX,
    dy=DY,
    dz=DZ,
    rw=RW,
    skin=SKIN_DEFAULT,
    z_wf=Z_WF,
    cell_mid_depth=CELL_MID_DEPTH,
    g_const=G_CONST,
    pwf_min_bar=PWF_MIN_BAR,
    std_q_sm3_d=STD_Q_SM3_D,
    minc_path=MINC_PATH,
    tables=PROPS_TABLES,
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
plt.savefig("fno_train_eval_pressure_sat.png", dpi=180)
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
    plt.savefig("fno_lr.png", dpi=180)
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
            y_raw = torch.as_tensor(samples[index]["y"])  # raw GT (not normalized)
            y = _ensure_4d(y_raw)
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
        # reshape outputs into (T,H,W)
        T = len(ACTIVE_TIME_INDICES)
        y_press = y.squeeze(0)[:T].detach().cpu()
        y_water = y.squeeze(0)[T:2*T].detach().cpu()
        sg = data.get("sg", torch.zeros_like(y_press))
        bhp_series = data.get("bhp", None)
        # denormalize targets and outputs to physical units
        # GT from raw, pred inverse-transformed
        if data_processor.out_normalizer is not None:
            out_den = data_processor.out_normalizer.inverse_transform(out)
        else:
            out_den = out
        out_den = out_den.squeeze(0)
        y_press_phys = y.squeeze(0)[:T].detach().cpu()
        y_water_phys = y.squeeze(0)[T:2*T].detach().cpu()
        out_press_phys = out_den[:T].detach().cpu()
        out_water_phys = out_den[T:2*T].detach().cpu()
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
        sample_label = f"{label_prefix} {index} (orig {orig_idx}, rid {rid})"
        sample_slug = sample_label.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")

        # choose timestep for static plot: PLOT_TIME_IDX if available else 0
        plot_t = PLOT_TIME_IDX if T > PLOT_TIME_IDX else 0

        # Inflow performance (Eclipse Eq. 8.1) oil rate diagnostics for GT and prediction at plot_t
        if PROPS_TABLES is not None and "perm" in chan_data:
            perm_grid = chan_data["perm"]
            p_wf_use = float(bhp_series[plot_t]) if bhp_series is not None else 178.8
            p_r_t = y_press[plot_t]
            sw_t = y_water[plot_t]
            perm_t = perm_grid
            # producer cell (0-based)
            prod_coord = (9, 5)
            x_idx, y_idx = prod_coord
            y_idx = min(max(0, y_idx), p_r_t.shape[0] - 1)
            x_idx = min(max(0, x_idx), p_r_t.shape[1] - 1)
            def val_at(arr):
                return float(arr[y_idx, x_idx])
            p_r_cell = np.array([[val_at(p_r_t)]], dtype=float)
            sw_cell = np.array([[val_at(sw_t)]], dtype=float)
            perm_cell = np.array([[val_at(perm_t)]], dtype=float)
            q_pred_cell, _ = compute_oil_rate(p_r_cell, sw_cell, perm_cell, p_wf_use, PROPS_TABLES)
            q_pred = float(np.sum(q_pred_cell))
            qo_gt = data.get("qo", None)
            if qo_gt is not None:
                qo_gt = qo_gt if torch.is_tensor(qo_gt) else torch.as_tensor(qo_gt)
                qo_t = qo_gt[plot_t]
                qo_gt_val = float(qo_t[y_idx, x_idx])
            else:
                qo_gt_val = None
            # detailed inputs
            bo_t, mu_t, kro_t = interpolate_props(p_r_t.numpy(), sw_t.numpy(), PROPS_TABLES)
            mobility_t = kro_t / (bo_t * mu_t * 1e-3)  # Mp = kr/(Bo*mu)
            wi_pc = peaceman_well_index(np.array([[val_at(perm_t)]], dtype=float))[0][0]
            delta_p_bar = (p_r_cell - p_wf_use) - PROPS_TABLES["rho_o"] * G_CONST * (CELL_MID_DEPTH - Z_WF) / 1e5
            delta_p_pa = delta_p_bar * 1e5
            print(f"[Rate diag] {sample_label} plot_t={plot_t} pwf={p_wf_use:.2f} bar")
            print(f"  p_r={p_r_cell[0][0]:.2f} bar, Sw={sw_cell[0][0]:.2f}, perm={perm_cell[0][0]:.0f} mD")
            print(f"  Bo={bo_t[y_idx,x_idx]:.2f}, mu={mu_t[y_idx,x_idx]:.2f} cP ({mu_t[y_idx,x_idx]*1e-3:.2e} Pa.s), kro={kro_t[y_idx,x_idx]:.2f}")
            print(f"  Twj={wi_pc:.2e} m^3, delta_p={delta_p_bar[0][0]:.2f} bar ({delta_p_pa[0][0]:.2e} Pa), Mp={mobility_t[y_idx,x_idx]:.2f} 1/(Pa.s)")
            print(f"  Pred q={q_pred:.0f} m3/d ; GT q={qo_gt_val:.0f}" if qo_gt_val is not None else f"  Pred q={q_pred:.0f} m3/d ; GT q=None")

        # Rotate 90 degrees to correct orientation (flip both axes)
        def rot(img):
            return torch.rot90(img, k=-1, dims=(0, 1))

        chan_rot = {k: rot(v) for k, v in chan_data.items()}
        # choose timestep for static plot: PLOT_TIME_IDX if available else 0
        y_press_rot = rot(y_press[plot_t])
        y_water_rot = rot(y_water[plot_t])
        sg_rot = rot(sg[plot_t] if sg.ndim == 3 else sg)
        out_press_rot = rot(out_press[plot_t])
        out_water_rot = rot(out_water[plot_t])
        err_press_rot = rot(err_press[plot_t])
        err_water_rot = rot(err_water[plot_t])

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
    plt.savefig(filename, dpi=180)
    plt.show()


def _rotate(img):
    return torch.rot90(img, k=-1, dims=(0, 1))


def render_frame(gt, pred, vmin, vmax, cmap, title_gt, title_pred):
    fig, axes = plt.subplots(1, 2, figsize=(6*1.75, 3*1.75))
    for ax, img, ttl in zip(axes, [gt, pred], [title_gt, title_pred]):
        im = ax.imshow(img, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(ttl, fontsize=8)
        ax.axis("off")
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    return imageio.v2.imread(buf)


def pick_indices(dataset, desired=3, base_indices=None, base_rids=None):
    if base_indices is not None:
        idxs = [i for i in base_indices if i < len(dataset)]
        if idxs:
            return idxs[:desired]
    if base_rids is not None:
        idxs = []
        for rid_val in base_rids:
            for i in range(len(dataset)):
                try:
                    rid_here = int(dataset[i].get("rid", -1))
                except Exception:
                    rid_here = -1
                if rid_here == rid_val:
                    idxs.append(i)
                    break
            if len(idxs) >= desired:
                break
        if idxs:
            return idxs[:desired]
    # default: pick first N when sorted by rid to be deterministic
    rid_with_idx = []
    for i in range(len(dataset)):
        try:
            rid_here = int(dataset[i].get("rid", -1))
        except Exception:
            rid_here = -1
        rid_with_idx.append((rid_here, i))
    rid_with_idx.sort()
    return [i for _, i in rid_with_idx[:min(desired, len(rid_with_idx))]]


def save_static_plots():
    # pick deterministic indices based on rid ordering
    train_idxs = pick_indices(train_loader.dataset, desired=3)
    test_idxs = pick_indices(test_loaders["base"].dataset, desired=3)
    sr_idxs = pick_indices(test_loaders[super_res_key].dataset, desired=3, base_indices=test_idxs) if super_res_keys else []
    # Train samples (coarse; show all ticks)
    plot_samples(
        samples=train_loader.dataset,
        title="FNO predictions on training samples (pressure + water)", 
        filename="fno_predictions_train_press_water.png",
        label_prefix="Train sample",
        limit_ticks=False,
        sample_indices=train_idxs,
    )

    # Test base resolution (coarse; show all ticks)
    plot_samples(
        samples=test_loaders["base"].dataset,
        title="FNO predictions on base test samples (pressure + water)",
        filename="fno_predictions_base_press_water.png",
        label_prefix="Test sample",
        limit_ticks=False,
        sample_indices=test_idxs,
    )

    # Super-res (limit ticks to first/last plus up to 8 interior)
    plot_samples(
        samples=test_loaders[super_res_key].dataset,
        title=f"Zero-shot super-resolution ({super_res_key}) predictions (pressure + water)",
        filename="fno_predictions_superres_press_water.png",
        label_prefix=f"Super-res {super_res_key}",
        limit_ticks=True,
        sample_indices=sr_idxs if sr_idxs else [0,1,2],
    )


save_static_plots()


# Run static plots after helpers are defined
save_static_plots()


def make_gifs(split_name, dataset, sample_indices=None):
    if NUM_ACTIVE_TIMES <= 1:
        print(f"[GIF] Skipping GIFs for {split_name}: only single timestep.")
        return
    idxs = sample_indices if sample_indices is not None else list(range(min(3, len(dataset))))
    for idx in idxs:
        data = dataset[idx]
        rid_val = int(data.get("rid", torch.tensor(-1))) if hasattr(data, "get") else -1
        data_prep = data_processor.preprocess(data, batched=False)
        with torch.no_grad():
            x = _ensure_4d(data_prep["x"])
            y_raw = torch.as_tensor(data["y"])
            y = _ensure_4d(y_raw)
            out = model(x)
        # denorm
        if data_processor.out_normalizer is not None:
            out_den = data_processor.out_normalizer.inverse_transform(out)
        else:
            out_den = out
        y_den = y.squeeze(0)
        out_den = out_den.squeeze(0)
        T = NUM_ACTIVE_TIMES
        y_press = y_den[:T].cpu()
        y_water = torch.clamp(y_den[T:2*T], 0.0, 1.0).cpu()
        out_press = out_den[:T].cpu()
        out_water = torch.clamp(out_den[T:2*T], 0.0, 1.0).cpu()
        # use rotated orientation
        frames_p = []
        frames_sw = []
        for t in range(T):
            gt_p = _rotate(y_press[t])
            pd_p = _rotate(out_press[t])
            gt_sw = _rotate(y_water[t])
            pd_sw = _rotate(out_water[t])
            frames_p.append(render_frame(gt_p, pd_p, vmin=180, vmax=200, cmap="viridis",
                                         title_gt=f"GT P t={t} (rid {rid_val})", title_pred=f"Pred P t={t} (rid {rid_val})"))
            frames_sw.append(render_frame(gt_sw, pd_sw, vmin=0.0, vmax=1.0, cmap="viridis",
                                          title_gt=f"GT Sw t={t} (rid {rid_val})", title_pred=f"Pred Sw t={t} (rid {rid_val})"))
        gif_p_name = f"gif_{split_name}_sample{idx}_rid{rid_val}_pressure.gif"
        gif_sw_name = f"gif_{split_name}_sample{idx}_rid{rid_val}_water.gif"
        imageio.mimsave(gif_p_name, frames_p, duration=GIF_FRAME_DURATION)
        imageio.mimsave(gif_sw_name, frames_sw, duration=GIF_FRAME_DURATION)
        print(f"[GIF] Saved {gif_p_name} and {gif_sw_name}")


def compute_rate_series(data):
    # build input channel map to locate perm
    input_order = [k for k, v in USE_CHANNELS.items() if v]
    if "perm" not in input_order:
        print("[Rate vs time] perm channel missing; skipping.")
        return [], []
    perm_idx = input_order.index("perm")
    data_prep = data_processor.preprocess(data, batched=False)
    with torch.no_grad():
        x = _ensure_4d(data_prep["x"])
        y_raw = torch.as_tensor(data["y"])
        y = _ensure_4d(y_raw)
        out = model(x)
    if data_processor.out_normalizer is not None:
        out_den = data_processor.out_normalizer.inverse_transform(out)
    else:
        out_den = out
    y_den = y.squeeze(0)
    out_den = out_den.squeeze(0)
    T = NUM_ACTIVE_TIMES
    y_press = y_den[:T].detach().cpu().numpy()
    y_water = np.clip(y_den[T:2*T].detach().cpu().numpy(), 0.0, 1.0)
    out_press = out_den[:T].detach().cpu().numpy()
    out_water = np.clip(out_den[T:2*T].detach().cpu().numpy(), 0.0, 1.0)
    # perm from input
    x_den = data_processor.in_normalizer.inverse_transform(x).squeeze(0) if data_processor.in_normalizer is not None else x.squeeze(0)
    perm_grid = x_den[perm_idx].detach().cpu().numpy()
    # GT Qo preference: qo_gt from bhp file, else Qo grid from sample
    qo_gt = data.get("qo_gt", None)
    if qo_gt is not None:
        qo_gt = qo_gt if torch.is_tensor(qo_gt) else torch.as_tensor(qo_gt)
        qo_gt_np = qo_gt.detach().cpu().numpy()
    else:
        qo_gt_np = None
    qo_grid = data.get("qo", None)
    if qo_grid is not None:
        qo_grid = qo_grid if torch.is_tensor(qo_grid) else torch.as_tensor(qo_grid)
        qo_grid_np = qo_grid.detach().cpu().numpy()
    else:
        qo_grid_np = None
    bhp_vec = data.get("bhp", None)
    if bhp_vec is not None:
        bhp_vec = bhp_vec if torch.is_tensor(bhp_vec) else torch.as_tensor(bhp_vec)
        bhp_np = bhp_vec.detach().cpu().numpy()
    else:
        bhp_np = None
    # producer cell
    prod_coord = (9, 5)
    px, py = prod_coord
    def at(arr_t):
        return arr_t[..., py, px]
    p_wf_use = 178.8
    pred_rates = []
    gt_rates = []
    pred_press = []
    for t in range(T):
        p_r_cell = np.array([[at(out_press[t])]], dtype=float)
        sw_cell = np.array([[at(out_water[t])]], dtype=float)
        perm_cell = np.array([[at(perm_grid)]], dtype=float)
        p_wf_t = float(bhp_np[t]) if bhp_np is not None and t < len(bhp_np) else p_wf_use
        q_pred_cell, _ = compute_oil_rate(p_r_cell, sw_cell, perm_cell, p_wf_t, PROPS_TABLES)
        pred_rates.append(float(np.sum(q_pred_cell)))
        pred_press.append(float(p_r_cell[0][0]))
        if qo_gt_np is not None:
            if qo_gt_np.ndim == 1:
                val = qo_gt_np[t]
            else:
                # if stored as grid or higher-dim, reduce to scalar
                val = np.sum(qo_gt_np[t])
        elif qo_grid_np is not None and t < qo_grid_np.shape[0]:
            val = at(qo_grid_np[t])
        else:
            val = None
        if val is not None:
            try:
                gt_rates.append(float(val))
            except Exception:
                gt_rates.append(float(np.array(val).mean()))
    return pred_rates, gt_rates, bhp_np, pred_press


def plot_rate_vs_time(split_name, dataset, sample_indices=None):
    if NUM_ACTIVE_TIMES <= 1:
        print(f"[Rate vs time] Skipping for {split_name}: single timestep.")
        return
    idxs = sample_indices if sample_indices is not None else list(range(min(3, len(dataset))))
    times = sorted(ACTIVE_REPORTS)
    dates = [ECLIPSE_REPORT_TO_DATETIME[r] for r in times]
    for idx in idxs:
        data = dataset[idx]
        rid_val = int(data.get("rid", torch.tensor(-1))) if hasattr(data, "get") else -1
        pred_rates, gt_rates, bhp_np, pred_press = compute_rate_series(data)
        # trim lengths
        n_pred = min(len(pred_rates), len(times))
        n_gt = min(len(gt_rates), len(times))
        n_press = min(len(pred_press), len(times))
        if n_gt > 1:
            gt_range = float(np.ptp(gt_rates[:n_gt]))
            if gt_range < 1e-2:  # nearly flat; help debug constant GT issue
                print(f"[Rate vs time] GT Qo appears flat (Δ={gt_range:.4f}) for sample {idx} rid={rid_val}. Values={gt_rates[:n_gt]}")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(times[:n_pred], pred_rates[:n_pred], label="Pred", marker="o", markersize=RATE_MARKER_SIZE)
        if n_gt:
            ax.plot(times[:n_gt], gt_rates[:n_gt], label="GT Qo", marker="x", markersize=RATE_MARKER_SIZE)
        ax.set_xlabel("Simulation report number", fontsize=RATE_PLOT_FONT+2)
        ax.set_ylabel("Oil rate [Rm3/d]", fontsize=RATE_PLOT_FONT+2)
        ax.set_title(f"Oil rate vs time ({split_name}), sample {idx}, rid={rid_val}", fontsize=RATE_PLOT_FONT + 5)
        ax.legend(fontsize=RATE_PLOT_FONT)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=RATE_PLOT_FONT)
        if RATE_LEFT_Y_LIMS is not None:
            ax.set_ylim(*RATE_LEFT_Y_LIMS)
        # date axis on top
        ax_top = ax.twiny()
        ax_top.set_xlim(ax.get_xlim())
        xticks = RATE_X_TICKS if RATE_X_TICKS is not None else times[:n_pred]
        ax_top.set_xticks(xticks)
        ax_top.set_xticklabels([ECLIPSE_REPORT_TO_DATETIME.get(t, dates[min(len(dates)-1, i)]).strftime("%Y-%m-%d") for i, t in enumerate(xticks)], rotation=45, ha="left", fontsize=RATE_PLOT_FONT)
        ax_top.set_xlabel("Date", fontsize=RATE_PLOT_FONT)
        # right y-axis for BHP if available
        bhp = data.get("bhp", None)
        if bhp is not None:
            bhp_arr = bhp if torch.is_tensor(bhp) else torch.as_tensor(bhp)
            bhp_np_plot = bhp_arr.detach().cpu().numpy()
            n_bhp = min(len(bhp_np_plot), len(times))
            ax_bhp = ax.twinx()
            ax_bhp.plot(times[:n_bhp], bhp_np_plot[:n_bhp], color="tab:green", linestyle="--", marker="^", markersize=RATE_MARKER_SIZE, label="BHP")
            if n_press:
                ax_bhp.plot(times[:n_press], pred_press[:n_press], color="tab:purple", linestyle=":", marker="s", markersize=RATE_MARKER_SIZE, label="Pred P")
            ax_bhp.set_ylabel("Well BHP / Well gridblock pred P [bar]", color="tab:green", fontsize=RATE_PLOT_FONT+2)
            ax_bhp.tick_params(axis="y", labelcolor="tab:green", labelsize=RATE_PLOT_FONT)
            if RATE_RIGHT_Y_TICKS is not None:
                ax_bhp.set_yticks(RATE_RIGHT_Y_TICKS)
            if RATE_RIGHT_Y_LIMS is not None:
                ax_bhp.set_ylim(*RATE_RIGHT_Y_LIMS)
            ax_bhp.legend(fontsize=RATE_PLOT_FONT-1)
        plt.tight_layout()
        fname = f"rate_vs_time_{split_name}_sample{idx}_rid{rid_val}.png"
        fig.savefig(fname, dpi=180)
        plt.close(fig)
        print(f"[Rate vs time] Saved {fname}")


if NUM_ACTIVE_TIMES > 1:
    print("\n[Post] Multi-timestep detected; generating GIFs and rate-vs-time plots.")
    train_idxs = pick_indices(train_loader.dataset, desired=3)
    test_idxs = pick_indices(test_loaders["base"].dataset, desired=3)
    make_gifs("train", train_loader.dataset, sample_indices=train_idxs)
    make_gifs("test_base", test_loaders["base"].dataset, sample_indices=test_idxs)
    # super-res gifs/rates if available
    if super_res_keys:
        sr_idxs = pick_indices(test_loaders[super_res_key].dataset, desired=3, base_indices=test_idxs)
        make_gifs(f"test_{super_res_key}", test_loaders[super_res_key].dataset, sample_indices=sr_idxs)
        plot_rate_vs_time(f"test_{super_res_key}", test_loaders[super_res_key].dataset, sample_indices=sr_idxs)
    plot_rate_vs_time("train", train_loader.dataset, sample_indices=train_idxs)
    plot_rate_vs_time("test_base", test_loaders["base"].dataset, sample_indices=test_idxs)
# Build model after dataset so OUT_CHANNELS matches available timesteps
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
