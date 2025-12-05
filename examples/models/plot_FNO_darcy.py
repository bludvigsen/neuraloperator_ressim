"""
Training an FNO on Darcy-Flow
=============================

We train a Fourier Neural Operator (FNO) on our small :ref:`Darcy-Flow example <sphx_glr_auto_examples_data_plot_darcy_flow.py>`.

This tutorial demonstrates the complete workflow of training a neural operator:
1. Loading and preprocessing the Darcy-Flow dataset
2. Creating an FNO model architecture
3. Setting up training components (optimizer, scheduler, losses)
4. Training the model
5. Evaluating predictions and zero-shot super-resolution

Note that this dataset is much smaller than one we would use in practice. The small Darcy-flow is an example built to
be trained on a CPU in a few seconds, whereas normally we would train on one or multiple GPUs. 

The FNO's key advantage is its resolution invariance - it can make predictions at different resolutions
without retraining, which we will demonstrate in the zero-shot super-resolution section.
"""

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
import gzip
import pickle
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt
from pathlib import Path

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

# %%
# Loading your dataset
# ------------------------------
# We replace the built-in Darcy loader with a small helper that
# 1) reads the provided gzip-pickled dict
# 2) uses permeability as input and Pressure at timestep 10 as output
# 3) builds a base-resolution test loader and an upsampled super-res loader

def load_custom_dataset(
    path,
    batch_size=32,
    train_frac=0.8,
    time_index=10,
    super_res=(60, 66),
    shuffle=True,
):
    with gzip.open(path, "rb") as f:
        raw = pickle.load(f)

    # Inputs: permeability (N, 1, 1, H, W) -> (N, 1, H, W)
    x = torch.from_numpy(raw["permeability"]).float().squeeze(1)

    # Outputs: one timestep of Pressure (N, T, 1, H, W) -> (N, 1, H, W)
    y_all = torch.from_numpy(raw["Pressure"]).float()
    if time_index < 0:
        time_index = y_all.shape[1] + time_index
    assert 0 <= time_index < y_all.shape[1], "time_index out of range for Pressure"
    y = y_all[:, time_index]  # keep channel dim

    n_total = x.shape[0]
    n_train = max(1, int(train_frac * n_total))

    if shuffle:
        idx = torch.randperm(n_total)
        x = x[idx]
        y = y[idx]

    train_x, test_x = x[:n_train], x[n_train:]
    train_y, test_y = y[:n_train], y[n_train:]

    # Fit normalizers only on train resolution
    in_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    in_norm.fit(train_x)
    out_norm = UnitGaussianNormalizer(dim=[0, 2, 3])
    out_norm.fit(train_y)
    processor = DefaultDataProcessor(in_normalizer=in_norm, out_normalizer=out_norm)

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
    )

    test_loaders = {
        "base": DataLoader(
            TensorDataset(test_x, test_y),
            batch_size=batch_size,
            shuffle=False,
        )
    }

    if super_res:
        x_up = F.interpolate(test_x, size=super_res, mode="bicubic", align_corners=False)
        y_up = F.interpolate(test_y, size=super_res, mode="bicubic", align_corners=False)
        test_loaders[f"{super_res[0]}x{super_res[1]}"] = DataLoader(
            TensorDataset(x_up, y_up),
            batch_size=batch_size,
            shuffle=False,
        )

    return train_loader, test_loaders, processor


TIME_INDEX = 10  # timestep selected from Pressure
train_loader, test_loaders, data_processor = load_custom_dataset(
    path="2d_x_data1_allreal.pkl.gz",
    batch_size=32,
    train_frac=0.8,
    time_index=TIME_INDEX,  # stationary: single timestep
    super_res=(60, 66),  # super-res grid for zero-shot evaluation
)
data_processor = data_processor.to(device)
super_res_keys = [k for k in test_loaders if k != "base"]
super_res_key = super_res_keys[0] if super_res_keys else "base"

# Track history for plotting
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
            {
                "epoch": epoch,
                "avg_loss": float(avg_loss),
                "train_err": float(train_err),
            }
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
    """
    Make sure tensors have shape (batch=1, channels, H, W) before feeding the model.
    Handles unbatched samples coming from the Dataset.
    """
    if tensor.ndim == 2:  # H, W
        tensor = tensor.unsqueeze(0).unsqueeze(0)
    elif tensor.ndim == 3:  # C, H, W
        tensor = tensor.unsqueeze(0)
    return tensor


# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Creating the FNO model
# ----------------------

model = FNO(
    n_modes=(5, 5),
    in_channels=1,  # permeability only
    out_channels=1,  # pressure at timestep 10
    hidden_channels=24,
    projection_channel_ratio=2,
)
model = model.to(device)

# Count and display the number of parameters
n_params = count_model_params(model)
print(f"\nOur model has {n_params} parameters.")
sys.stdout.flush()


# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Creating the optimizer and scheduler
# ------------------------------------
# We use AdamW optimizer with weight decay for regularization
optimizer = AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Setting up loss functions
# -------------------------
# We use H1 loss for training and L2 loss for evaluation
# H1 loss is particularly good for PDE problems as it penalizes both function values and gradients
l2loss = LpLoss(d=2, p=2)  # L2 loss for function values
h1loss = H1Loss(d=2)  # H1 loss includes gradient information

train_loss = h1loss
eval_losses = {"h1": h1loss, "l2": l2loss}


# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Training the model
# ---------------------
# We display the training configuration and then train the model

print("\n### MODEL ###\n", model)
print("\n### OPTIMIZER ###\n", optimizer)
print("\n### SCHEDULER ###\n", scheduler)
print("\n### LOSSES ###")
print(f"\n * Train: {train_loss}")
print(f"\n * Test: {eval_losses}")
sys.stdout.flush()

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Creating the trainer
# --------------------
# We create a Trainer object that handles the training loop, evaluation, and logging
trainer = LoggingTrainer(
    model=model,
    n_epochs=1000,
    device=device,
    data_processor=data_processor,
    wandb_log=False,  # Disable Weights & Biases logging for this tutorial
    eval_interval=10,  # Evaluate every 10 epochs
    use_distributed=False,  # Single GPU/CPU training
    verbose=True,  # Print training progress
)

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Training the model
# ------------------
# We train the model on our Darcy-Flow dataset. The trainer will:
# 1. Run the forward pass through the FNO
# 2. Compute the H1 loss
# 3. Backpropagate and update weights
# 4. Evaluate on test data every 3 epochs

trainer.train(
    train_loader=train_loader,
    test_loaders=test_loaders,
    optimizer=optimizer,
    scheduler=scheduler,
    regularizer=False,
    training_loss=train_loss,
    eval_losses=eval_losses,
)

# %%
# Training vs evaluation curves
# -----------------------------
# Plot train_err/avg_loss alongside eval metrics for each loader/metric
fig = plt.figure(figsize=(8, 5))

if train_history:
    epochs_train = [r["epoch"] for r in train_history]
    plt.plot(epochs_train, [r["train_err"] for r in train_history], label="train_err")
    plt.plot(epochs_train, [r["avg_loss"] for r in train_history], label="train_avg_loss")

if eval_history:
    metric_keys = set()
    for rec in eval_history:
        metric_keys.update([k for k in rec.keys() if k != "epoch"])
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
plt.savefig("fno_train_eval.png", dpi=150)
plt.show()

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Visualizing training samples
# ----------------------------
# Show predictions vs. ground truth on a few training-set examples
train_samples = train_loader.dataset

fig = plt.figure(figsize=(7, 7))
for index in range(3):
    data = train_samples[index]
    data = data_processor.preprocess(data, batched=False)

    x = _ensure_4d(data["x"])
    y = _ensure_4d(data["y"])
    out = model(x)
    x_vis = x.squeeze(0)[0].detach().cpu()
    y_vis = y.squeeze(0).squeeze(0).detach().cpu()
    out_vis = out.squeeze(0).squeeze(0).detach().cpu()

    sample_label = f"Train sample {index}, t={TIME_INDEX}"

    ax = fig.add_subplot(3, 3, index * 3 + 1)
    ax.imshow(x_vis, cmap="gray")
    if index == 0:
        ax.set_title("Input x (train)")
    ax.set_ylabel(sample_label)
    plt.xticks([], [])
    plt.yticks([], [])

    ax = fig.add_subplot(3, 3, index * 3 + 2)
    ax.imshow(y_vis)
    if index == 0:
        ax.set_title("Ground-truth y (train)")
    plt.xticks([], [])
    plt.yticks([], [])

    ax = fig.add_subplot(3, 3, index * 3 + 3)
    ax.imshow(out_vis)
    if index == 0:
        ax.set_title("Model prediction (train)")
    plt.xticks([], [])
    plt.yticks([], [])

fig.suptitle("FNO predictions on training samples", y=0.98)
plt.tight_layout()
fig.savefig("fno_predictions_train.png", dpi=150)
fig.show()

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# .. _plot_preds :
# Visualizing predictions
# ------------------------
# Let's take a look at what our model's predicted outputs look like.
# We wll compare the inputs, ground-truth outputs, and model predictions side by side.
#
# Note that in this example, we train on a very small resolution for
# a very small number of epochs. In practice, we would train at a larger
# resolution on many more samples.

test_samples = test_loaders["base"].dataset

fig = plt.figure(figsize=(7, 7))
for index in range(3):
    data = test_samples[index]
    data = data_processor.preprocess(data, batched=False)

    # Input
    x = _ensure_4d(data["x"])
    # Ground-truth output
    y = _ensure_4d(data["y"])
    # Model prediction
    out = model(x)
    x_vis = x.squeeze(0)[0].detach().cpu()
    y_vis = y.squeeze(0).squeeze(0).detach().cpu()
    out_vis = out.squeeze(0).squeeze(0).detach().cpu()

    sample_label = f"Realization {index} (test idx), t={TIME_INDEX}"

    # Plot input
    ax = fig.add_subplot(3, 3, index * 3 + 1)
    ax.imshow(x_vis, cmap="gray")
    if index == 0:
        ax.set_title("Input x")
    ax.set_ylabel(sample_label)
    plt.xticks([], [])
    plt.yticks([], [])

    # Plot ground-truth output
    ax = fig.add_subplot(3, 3, index * 3 + 2)
    ax.imshow(y_vis)
    if index == 0:
        ax.set_title("Ground-truth output")
    plt.xticks([], [])
    plt.yticks([], [])

    # Plot model prediction
    ax = fig.add_subplot(3, 3, index * 3 + 3)
    ax.imshow(out_vis)
    if index == 0:
        ax.set_title("Model prediction")
    plt.xticks([], [])
    plt.yticks([], [])

fig.suptitle("FNO predictions on base-resolution data", y=0.98)
plt.tight_layout()
fig.savefig("fno_predictions_base.png", dpi=150)
fig.show()


# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# .. zero_shot :
# Zero-shot super-resolution evaluation
# -------------------------------------
# One of the key advantages of neural operators is their resolution invariance.
# The FNO's invariance to the discretization of input data means we can natively
# make predictions on higher-resolution inputs and get higher-resolution outputs
# without retraining the model!

test_samples = test_loaders[super_res_key].dataset

fig = plt.figure(figsize=(7, 7))
for index in range(3):
    data = test_samples[index]
    data = data_processor.preprocess(data, batched=False)

    # Input at higher-resolution
    x = _ensure_4d(data["x"])
    # Ground-truth output at higher-resolution
    y = _ensure_4d(data["y"])
    # Model prediction at higher-resolution
    out = model(x)
    x_vis = x.squeeze(0)[0].detach().cpu()
    y_vis = y.squeeze(0).squeeze(0).detach().cpu()
    out_vis = out.squeeze(0).squeeze(0).detach().cpu()

    # Plot input at higher-resolution
    ax = fig.add_subplot(3, 3, index * 3 + 1)
    ax.imshow(x_vis, cmap="gray")
    if index == 0:
        ax.set_title(f"Input at {super_res_key}")
    ax.set_ylabel(f"Realization {index} (test idx), t={TIME_INDEX}")
    plt.xticks([], [])
    plt.yticks([], [])

    # Plot ground-truth output at higher-resolution
    ax = fig.add_subplot(3, 3, index * 3 + 2)
    ax.imshow(y_vis)
    if index == 0:
        ax.set_title(f"Ground-truth at {super_res_key}")
    plt.xticks([], [])
    plt.yticks([], [])

    # Plot model prediction at higher-resolution
    ax = fig.add_subplot(3, 3, index * 3 + 3)
    ax.imshow(out_vis)
    if index == 0:
        ax.set_title(f"FNO prediction at {super_res_key}")
    plt.xticks([], [])
    plt.yticks([], [])

fig.suptitle(f"Zero-shot super-resolution: base → {super_res_key}", y=0.98)
plt.tight_layout()
fig.savefig("fno_predictions_superres.png", dpi=150)
fig.show()

# %%
# .. raw:: html
#
#    <div style="margin-top: 3em;"></div>
#
# Understanding zero-shot super-resolution
# ----------------------------------------
# We only trained the model on data at a resolution of 16x16, and with no modifications
# or special prompting, we were able to perform inference on higher-resolution input data
# and get higher-resolution predictions! This is a powerful capability of neural operators.
#
# In practice, we often want to evaluate neural operators at multiple resolutions to track
# a model's zero-shot super-resolution performance throughout training. That's why many of
# our datasets, including the small Darcy-flow we showcased, are parameterized with a list
# of `test_resolutions` to choose from.
#
# Note: These predictions may be noisier than we would expect for a model evaluated
# at the same resolution at which it was trained. This is because the model hasn't seen
# the higher-frequency patterns present in the 32x32 data during training. However, this
# demonstrates the fundamental resolution invariance of neural operators.
