"""
FNO with permeability input -> pressure and water saturation outputs.

This script mirrors plot_FNO_darcy.py but:
- uses permeability, porosity, KRWR, and SOWCR as inputs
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np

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


def load_custom_dataset(
    path,
    batch_size=32,
    train_frac=0.8,
    time_index=10,
    super_res=(40, 44),
    fine_path=None,
    shuffle=True,
):
    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, x, y, sg, idx, rid):
            self.x = x
            self.y = y
            self.sg = sg
            self.idx = idx
            self.rid = rid

        def __len__(self):
            return self.x.shape[0]

        def __getitem__(self, i):
            return {
                "x": self.x[i],
                "y": self.y[i],
                "sg": self.sg[i],
                "idx": self.idx[i],
                "rid": self.rid[i],
            }

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Coarse dataset not found at {path}")
    with gzip.open(path, "rb") as f:
        raw = pickle.load(f)

    perm = torch.from_numpy(raw["permeability"]).float().squeeze(1)
    poro = torch.from_numpy(raw["porosity"]).float().squeeze(1)
    krwr = torch.from_numpy(raw["KRWR"]).float().squeeze(1)
    sowcr = torch.from_numpy(raw["SOWCR"]).float().squeeze(1)
    # Flip y-axis (dim=-2) to convert reservoir convention (y downwards) to ours (y upwards)
    perm = torch.flip(perm, dims=[-2])
    poro = torch.flip(poro, dims=[-2])
    krwr = torch.flip(krwr, dims=[-2])
    sowcr = torch.flip(sowcr, dims=[-2])
    # Realization ids if present; fall back to arange
    if "realization_id" in raw:
        real_ids = torch.from_numpy(raw["realization_id"]).long()
    else:
        real_ids = torch.arange(perm.shape[0])
    x = torch.cat([perm, poro, krwr, sowcr], dim=1)  # (N,4,H,W)

    # select timestep for both targets, keep channel dim
    press_all = torch.from_numpy(raw["Pressure"]).float()
    water_all = torch.from_numpy(raw["Water_saturation"]).float()
    gas_all = torch.from_numpy(raw["Gas_saturation"]).float() if "Gas_saturation" in raw else None
    press_all = torch.flip(press_all, dims=[-2])
    water_all = torch.flip(water_all, dims=[-2])
    if gas_all is not None:
        gas_all = torch.flip(gas_all, dims=[-2])
    if time_index < 0:
        time_index = press_all.shape[1] + time_index
    assert 0 <= time_index < press_all.shape[1], "time_index out of range"
    press = press_all[:, time_index]  # (N,1,H,W)
    water = water_all[:, time_index]  # (N,1,H,W)
    if gas_all is not None:
        gas = gas_all[:, time_index].squeeze(1)
    else:
        gas = torch.zeros_like(water).squeeze(1)
    y = torch.cat([press, water], dim=1)  # (N,2,H,W)

    coarse_orig_idx = torch.arange(x.shape[0])

    # Optional fine-grid data (for super-res)
    fine_data = None
    if super_res and fine_path is not None:
        fine_path = Path(fine_path)
        if not fine_path.exists():
            raise FileNotFoundError(f"Fine dataset not found at {fine_path}")
        with gzip.open(fine_path, "rb") as f:
            fine_raw = pickle.load(f)
        required_keys = ["permeability", "porosity", "KRWR", "SOWCR", "Pressure", "Water_saturation"]
        missing = [k for k in required_keys if k not in fine_raw]
        if missing:
            raise KeyError(
                f"Fine dataset {fine_path} is missing keys {missing}. Available keys: {list(fine_raw.keys())}"
            )
        f_perm = torch.from_numpy(fine_raw["permeability"]).float().squeeze(1)
        f_poro = torch.from_numpy(fine_raw["porosity"]).float().squeeze(1)
        f_krwr = torch.from_numpy(fine_raw["KRWR"]).float().squeeze(1)
        f_sowcr = torch.from_numpy(fine_raw["SOWCR"]).float().squeeze(1)
        f_perm = torch.flip(f_perm, dims=[-2])
        f_poro = torch.flip(f_poro, dims=[-2])
        f_krwr = torch.flip(f_krwr, dims=[-2])
        f_sowcr = torch.flip(f_sowcr, dims=[-2])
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
        f_x = torch.cat([f_perm, f_poro, f_krwr, f_sowcr], dim=1)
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
    real_ids = reord(real_ids)
    coarse_orig_idx = reord(coarse_orig_idx)
    if fine_data is not None:
        fine_data = {k: reord(v) if torch.is_tensor(v) else v for k, v in fine_data.items()}

    n_train = max(1, int(train_frac * n_total))

    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]
    train_sg, test_sg = gas[:n_train], gas[n_train:]
    train_idx, test_idx = coarse_orig_idx[:n_train], coarse_orig_idx[n_train:]
    train_rid, test_rid = real_ids[:n_train], real_ids[n_train:]

    in_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    in_norm.fit(train_x)
    out_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    out_norm.fit(train_y)
    processor = DefaultDataProcessor(in_normalizer=in_norm, out_normalizer=out_norm)

    coarse_h, coarse_w = train_x.shape[-2:]

    train_loader = DataLoader(
        IndexedDataset(train_x, train_y, train_sg, train_idx, train_rid),
        batch_size=batch_size,
        shuffle=True,
    )

    test_loaders = {
        "base": DataLoader(
            IndexedDataset(test_x, test_y, test_sg, test_idx, test_rid),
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


TIME_INDEX = 10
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
        train_history.append(
            {"epoch": epoch, "avg_loss": float(avg_loss), "train_err": float(train_err)}
        )
        super().log_training(
            epoch=epoch,
            time=time,
            avg_loss=avg_loss,
            train_err=train_err,
            avg_lasso_loss=avg_lasso_loss,
            lr=lr,
        )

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


model = FNO(
    n_modes=(5, 5),
    in_channels=4,  # permeability + porosity + KRWR + SOWCR
    out_channels=2,  # pressure + water saturation
    hidden_channels=24,
    projection_channel_ratio=2,
)
model = model.to(device)

n_params = count_model_params(model)
print(f"\nOur model has {n_params} parameters.")
sys.stdout.flush()

optimizer = AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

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
    n_epochs=1000,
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
    # keys: perm, poro, krwr, sowcr, gt_press, pred_press, err_press, gt_water, pred_water, err_water
    if color_ranges is None:
        color_ranges = {
            "perm": (100, 10000),
            "poro": (0.05, 0.25),
            "krwr": (0.0, 0.7),
            "sowcr": (0.03, 0.13),
            "gt_press": (180, 200), "pred_press": (180, 200), 
            "err_press": (-2, 2), 
            "gt_water": (0.06, 0.75), "pred_water": (0.06, 0.75), 
            "err_water": (-0.1, 0.1)}

    fig = plt.figure(constrained_layout=True, figsize=(16, 9))
    gs = fig.add_gridspec(5, 10, height_ratios=[0.2, 1, 1, 1, 0.05])
    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis("off")
    title_ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=12, fontweight="bold")
    cbar_axes = [fig.add_subplot(gs[4, j]) for j in range(10)]
    colorbar_added = [False] * 10  # one per column
    cbar_labels = [
        "Perm",
        "Porosity",
        "KRWR",
        "SOWCR",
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
            # denormalize model outputs for fair comparison with raw targets
            out, _ = data_processor.postprocess(out, data)

        # denormalize input for visualization
        x_denorm = (
            data_processor.in_normalizer.inverse_transform(x)
            if data_processor.in_normalizer is not None
            else x
        )
        perm_vis = x_denorm.squeeze(0)[0].detach().cpu()
        poro_vis = x_denorm.squeeze(0)[1].detach().cpu()
        krwr_vis = x_denorm.squeeze(0)[2].detach().cpu()
        sowcr_vis = x_denorm.squeeze(0)[3].detach().cpu()
        y_press = y.squeeze(0)[0].detach().cpu()
        y_water = y.squeeze(0)[1].detach().cpu()
        sg = data.get("sg", torch.zeros_like(y_press))
        out_press = out.squeeze(0)[0].detach().cpu()
        out_water = out.squeeze(0)[1].detach().cpu()
        err_press = out_press - y_press
        err_water = out_water - y_water

        orig_idx = int(data.get("idx", torch.tensor(-1)))
        rid = int(data.get("rid", torch.tensor(-1)))
        sample_label = f"{label_prefix} {index} (orig {orig_idx}, rid {rid}), t={TIME_INDEX}"

        # Rotate 90 degrees to correct orientation (flip both axes)
        def rot(img):
            return torch.rot90(img, k=-1, dims=(0, 1))

        perm_rot = rot(perm_vis)
        poro_rot = rot(poro_vis)
        krwr_rot = rot(krwr_vis)
        sowcr_rot = rot(sowcr_vis)
        y_press_rot = rot(y_press)
        y_water_rot = rot(y_water)
        sg_rot = rot(sg)
        out_press_rot = rot(out_press)
        out_water_rot = rot(out_water)
        err_press_rot = rot(err_press)
        err_water_rot = rot(err_water)

        h, w = perm_rot.shape  # rotated dims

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

        # columns: perm, poro, krwr, sowcr, gt pressure, pred pressure, error pressure, gt water, pred water, error water
        show(
            fig.add_subplot(gs[plot_row + 1, 0]),
            perm_rot,
            title="Perm (mD)" if plot_row == 0 else None,
            ylabel=f"{sample_label}\n(y index)",
            cmap="viridis",
            add_legend=False,
            col_idx=0,
            clim=color_ranges.get("perm"),
        )
        show(
            fig.add_subplot(gs[plot_row + 1, 1]),
            poro_rot,
            title="Porosity" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=1,
            clim=color_ranges.get("poro"),
        )
        show(
            fig.add_subplot(gs[plot_row + 1, 2]),
            krwr_rot,
            title="KRWR" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=2,
            clim=color_ranges.get("krwr"),
        )
        show(
            fig.add_subplot(gs[plot_row + 1, 3]),
            sowcr_rot,
            title="SOWCR" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=3,
            clim=color_ranges.get("sowcr"),
        )
        show(
            fig.add_subplot(gs[plot_row + 1, 4]),
            y_press_rot,
            title="GT P" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=4,
            clim=color_ranges.get("gt_press"),
        )
        show(
            fig.add_subplot(gs[plot_row + 1, 5]),
            out_press_rot,
            title="Pred P" if plot_row == 0 else None,
            cmap="viridis",
            col_idx=5,
            clim=color_ranges.get("pred_press"),
        )
        show(
            fig.add_subplot(gs[plot_row + 1, 6]),
            err_press_rot,
            title="Error P (pred-gt)" if plot_row == 0 else None,
            cmap="coolwarm",
            col_idx=6,
            clim=color_ranges.get("err_press"),
        )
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
                fig.add_subplot(gs[plot_row + 1, 7]),
                gt_rgb,
                title="GT Sw" if plot_row == 0 else None,
                col_idx=7,
            )
            show(
                fig.add_subplot(gs[plot_row + 1, 8]),
                pred_rgb,
                title="Pred Sw)" if plot_row == 0 else None,
                col_idx=8,
            )
        else:
            show(
                fig.add_subplot(gs[plot_row + 1, 7]),
                y_water_rot,
                title="GT Sw" if plot_row == 0 else None,
                cmap="viridis",
                col_idx=7,
                clim=color_ranges.get("gt_water"),
            )
            show(
                fig.add_subplot(gs[plot_row + 1, 8]),
                out_water_rot,
                title="Pred water sat" if plot_row == 0 else None,
                cmap="viridis",
                col_idx=8,
                clim=color_ranges.get("pred_water"),
            )
        show(
            fig.add_subplot(gs[plot_row + 1, 9]),
            err_water_rot,
            title="Error Sw (pred-gt)" if plot_row == 0 else None,
            cmap="coolwarm",
            col_idx=9,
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
