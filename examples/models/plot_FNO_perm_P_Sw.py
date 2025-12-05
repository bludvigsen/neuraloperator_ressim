"""
FNO with permeability input -> pressure and water saturation outputs.

This script mirrors plot_FNO_darcy.py but:
- uses permeability as input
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
    shuffle=True,
):
    class IndexedDataset(torch.utils.data.Dataset):
        def __init__(self, x, y, idx):
            self.x = x
            self.y = y
            self.idx = idx

        def __len__(self):
            return self.x.shape[0]

        def __getitem__(self, i):
            return {"x": self.x[i], "y": self.y[i], "idx": self.idx[i]}

    with gzip.open(path, "rb") as f:
        raw = pickle.load(f)

    x = torch.from_numpy(raw["permeability"]).float().squeeze(1)

    # select timestep for both targets, keep channel dim
    press_all = torch.from_numpy(raw["Pressure"]).float()
    water_all = torch.from_numpy(raw["Water_saturation"]).float()
    if time_index < 0:
        time_index = press_all.shape[1] + time_index
    assert 0 <= time_index < press_all.shape[1], "time_index out of range"
    press = press_all[:, time_index]  # (N,1,H,W)
    water = water_all[:, time_index]  # (N,1,H,W)
    y = torch.cat([press, water], dim=1)  # (N,2,H,W)

    n_total = x.shape[0]
    n_train = max(1, int(train_frac * n_total))
    indices = torch.arange(n_total)

    if shuffle:
        idx = torch.randperm(n_total)
        x = x[idx]
        y = y[idx]
        indices = indices[idx]

    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]
    train_idx, test_idx = indices[:n_train], indices[n_train:]

    in_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    in_norm.fit(train_x)
    out_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    out_norm.fit(train_y)
    processor = DefaultDataProcessor(in_normalizer=in_norm, out_normalizer=out_norm)

    train_loader = DataLoader(
        IndexedDataset(train_x, train_y, train_idx),
        batch_size=batch_size,
        shuffle=True,
    )

    test_loaders = {
        "base": DataLoader(
            IndexedDataset(test_x, test_y, test_idx),
            batch_size=batch_size,
            shuffle=False,
        )
    }

    if super_res:
        x_up = F.interpolate(test_x, size=super_res, mode="bicubic", align_corners=False)
        y_up = F.interpolate(test_y, size=super_res, mode="bicubic", align_corners=False)
        test_loaders[f"{super_res[0]}x{super_res[1]}"] = DataLoader(
            IndexedDataset(x_up, y_up, test_idx),
            batch_size=batch_size,
            shuffle=False,
        )

    return train_loader, test_loaders, processor


TIME_INDEX = 10
train_loader, test_loaders, data_processor = load_custom_dataset(
    path="2d_x_data1_allreal.pkl.gz",
    batch_size=32,
    train_frac=0.8,
    time_index=TIME_INDEX,
    super_res=(60, 66),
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
    in_channels=1,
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
    n_epochs=10000,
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
):
    # Optional per-column color ranges
    # keys: input, gt_press, pred_press, err_press, gt_water, pred_water, err_water
    if color_ranges is None:
        color_ranges = {
            "input": (100, 10000),
            "gt_press": (180, 200), "pred_press": (180, 200), 
            "err_press": (-3, 3), 
            "gt_water": (0.06, 0.75), "pred_water": (0.06, 0.75), 
            "err_water": (-0.1, 0.1)}

    fig = plt.figure(constrained_layout=True, figsize=(14, 9))
    gs = fig.add_gridspec(5, 7, height_ratios=[0.2, 1, 1, 1, 0.05])
    title_ax = fig.add_subplot(gs[0, :])
    title_ax.axis("off")
    title_ax.text(0.5, 0.5, title, ha="center", va="center", fontsize=12, fontweight="bold")
    cbar_axes = [fig.add_subplot(gs[4, j]) for j in range(7)]
    colorbar_added = [False] * 7  # one per column

    for index in range(3):
        data = samples[index]
        data = data_processor.preprocess(data, batched=False)

        with torch.no_grad():
            x = _ensure_4d(data["x"])
            y = _ensure_4d(data["y"])
            out = model(x)
            # denormalize model outputs for fair comparison with raw targets
            out, _ = data_processor.postprocess(out, data)

        x_vis = x.squeeze(0)[0].detach().cpu()
        y_press = y.squeeze(0)[0].detach().cpu()
        y_water = y.squeeze(0)[1].detach().cpu()
        out_press = out.squeeze(0)[0].detach().cpu()
        out_water = out.squeeze(0)[1].detach().cpu()
        err_press = out_press - y_press
        err_water = out_water - y_water

        # denormalize input for visualization
        x_denorm = (
            data_processor.in_normalizer.inverse_transform(x)
            if data_processor.in_normalizer is not None
            else x
        )
        x_vis = x_denorm.squeeze(0)[0].detach().cpu()

        orig_idx = int(data.get("idx", torch.tensor(-1)))
        sample_label = f"{label_prefix} {index} (orig {orig_idx}), t={TIME_INDEX}"

        # Rotate grid +90° for visualization; tick every grid block.
        def rot(img):
            return torch.rot90(img, k=1, dims=(0, 1))

        x_rot = rot(x_vis)
        y_press_rot = rot(y_press)
        y_water_rot = rot(y_water)
        out_press_rot = rot(out_press)
        out_water_rot = rot(out_water)
        err_press_rot = rot(err_press)
        err_water_rot = rot(err_water)

        h, w = x_rot.shape  # rotated dims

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
            if norm is not None:
                im = ax.imshow(img, origin="lower", cmap=use_cmap, norm=norm)
            else:
                im = ax.imshow(img, origin="lower", cmap=use_cmap, vmin=vmin, vmax=vmax)
            if title:
                ax.set_title(title, pad=8)
            # grid lines: major (labels) and minor (every cell)
            # ax.set_xticks(range(w), minor=True)
            # ax.set_yticks(range(h), minor=True)                
            ax.set_xticks(xticks)
            ax.set_yticks(yticks)
            ax.set_xlabel("x-index", fontsize=8)
            ax.set_ylabel(ylabel if ylabel is not None else "y-index", fontsize=8)
            ax.tick_params(labelsize=6)
            # ax.grid(color="lightgray", linewidth=0.15, linestyle="-", alpha=0.4)
            # ax.grid(which="minor", color="lightgray", linewidth=0.15, linestyle="-", alpha=0.4)
            # scale well locations to current resolution (no rotation applied to coordinates)
            scale_x = w / BASE_H
            scale_y = h / BASE_W
            inj_x = (injector[0] + 0.5) * scale_x - 0.5
            inj_y = (injector[1] + 0.5) * scale_y - 0.5
            prod_x = (producer[0] + 0.5) * scale_x - 0.5
            prod_y = (producer[1] + 0.5) * scale_y - 0.5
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
                colorbar_added[col_idx] = True

        # columns: input, gt pressure, pred pressure, error pressure, gt water, pred water, error water
        show(
            fig.add_subplot(gs[index + 1, 0]),
            x_rot,
            title="Input x" if index == 0 else None,
            ylabel=f"{sample_label}\n(y index)",
            cmap="viridis",
            add_legend=False,
            col_idx=0,
            clim=color_ranges.get("input"),
        )
        show(
            fig.add_subplot(gs[index + 1, 1]),
            y_press_rot,
            title="GT pressure" if index == 0 else None,
            cmap="viridis",
            col_idx=1,
            clim=color_ranges.get("gt_press"),
        )
        show(
            fig.add_subplot(gs[index + 1, 2]),
            out_press_rot,
            title="Pred pressure" if index == 0 else None,
            cmap="viridis",
            col_idx=2,
            clim=color_ranges.get("pred_press"),
        )
        show(
            fig.add_subplot(gs[index + 1, 3]),
            err_press_rot,
            title="Error pressure (pred-gt)" if index == 0 else None,
            cmap="coolwarm",
            col_idx=3,
            clim=color_ranges.get("err_press"),
        )
        show(
            fig.add_subplot(gs[index + 1, 4]),
            y_water_rot,
            title="GT water sat" if index == 0 else None,
            cmap="viridis",
            col_idx=4,
            clim=color_ranges.get("gt_water"),
        )
        show(
            fig.add_subplot(gs[index + 1, 5]),
            out_water_rot,
            title="Pred water sat" if index == 0 else None,
            cmap="viridis",
            col_idx=5,
            clim=color_ranges.get("pred_water"),
        )
        show(
            fig.add_subplot(gs[index + 1, 6]),
            err_water_rot,
            title="Error water sat (pred-gt)" if index == 0 else None,
            cmap="coolwarm",
            col_idx=6,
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
)

# Test base resolution (coarse; show all ticks)
plot_samples(
    samples=test_loaders["base"].dataset,
    title="FNO predictions on base test samples (pressure + water)",
    filename="fno_predictions_base_press_water.png",
    label_prefix="Test sample",
    limit_ticks=False,
)

# Super-res (limit ticks to first/last plus up to 8 interior)
plot_samples(
    samples=test_loaders[super_res_key].dataset,
    title=f"Zero-shot super-resolution ({super_res_key}) predictions (pressure + water)",
    filename="fno_predictions_superres_press_water.png",
    label_prefix=f"Super-res {super_res_key}",
    limit_ticks=True,
)
