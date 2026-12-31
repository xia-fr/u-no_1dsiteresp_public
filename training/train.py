"""Train the model, with the settings of the final model in the paper as defaults.

  python train.py --data my_training_data.h5 --name my_model

The README in this folder describes the data file. More than one file can be given after --data.

Results go to runs/<name>/ in this folder:
  best.pt         weights of the epoch with the lowest L_time on the validation pairs.
                  Load them with load_model("runs/<name>/best.pt") from model/predict.py.
  log.csv         training loss and validation errors of every epoch
  settings.json   the settings used
  last.pt         state after the latest epoch. If training stops early, run the same command again to continue from it.
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))

from loss import time_term, total_loss
from uno_1d import G, LAYER_MAX_HZ, UNO, count_parameters, rock_pga

parser = argparse.ArgumentParser(description="Train the site response model.")
parser.add_argument("--data", nargs="+", required=True, help="one or more HDF5 files with training and validation pairs")
parser.add_argument("--name", required=True, help="name of this run")
parser.add_argument("--epochs", type=int, default=50)
parser.add_argument("--batch", type=int, default=24, help="pairs per batch")
parser.add_argument("--lr", type=float, default=2e-3, help="highest learning rate")
parser.add_argument("--weight-decay", type=float, default=0.1)
parser.add_argument("--strong-g", type=float, default=1.0, help="rock PGA in g from which a motion counts as strong")
parser.add_argument("--strong-repeat", type=int, default=3, help="times that strong motions are shown per epoch")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

WARMUP_BATCHES = 500

out = HERE / "runs" / args.name
out.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(args.seed)


# ---- Data ------------------------------------------------------------------------------------------------------------
def read_data(files):
    """All pairs of all files, in memory: rock and surface motions, Vs30, whether each pair is for training, and dt."""
    rock, surface, vs30, part, dt = [], [], [], [], []
    for name in files:
        with h5py.File(name, "r") as f:
            dt.append(float(f.attrs["dt"]))
            rock.append(torch.from_numpy(f["rock"][:].astype("f4")))
            surface.append(torch.from_numpy(f["surface"][:].astype("f4")))
            vs30.append(torch.from_numpy(f["vs30"][:].astype("f4")))
            part.append(f["set"].asstr()[:].astype(str))
    if len({r.shape[1] for r in rock + surface}) != 1:
        raise SystemExit("all motions must have the same number of samples")
    if not np.allclose(dt, dt[0], rtol=1e-6):
        raise SystemExit("all files must have the same time step")
    min_rate = 2 * max(LAYER_MAX_HZ)
    if dt[0] <= 0 or 1 / dt[0] < min_rate * (1 - 1e-6):
        raise SystemExit(f"the motions need at least {min_rate:g} samples per second, but dt is {dt[0]:g} s")
    rock, surface, vs30, part = torch.cat(rock), torch.cat(surface), torch.cat(vs30), np.concatenate(part)
    if not set(part) <= {"train", "validation"}:
        raise SystemExit('"set" must be "train" or "validation" for every pair')
    if not (torch.isfinite(surface).all() and (surface.abs().amax(1) > 0).all()):
        raise SystemExit("some surface motions are all zero or not finite")
    return rock, surface, vs30, part == "train", dt[0]


rock, surface, vs30, is_train, dt = read_data(args.data)
train, validation = np.flatnonzero(is_train), np.flatnonzero(~is_train)
if not len(train) or not len(validation):
    raise SystemExit("the data needs both training and validation pairs")

# Strong motions are rare, so they are repeated within each epoch.
strong = rock[train].abs().amax(1).numpy() >= args.strong_g * G
print(f"{len(train)} training pairs ({strong.sum()} strong), {len(validation)} validation pairs, "
      f"{1 / dt:g} samples per second, on {device}", flush=True)
train = torch.from_numpy(np.concatenate([train, np.repeat(train[strong], args.strong_repeat - 1)]))
validation = torch.from_numpy(validation)

# Training is much faster with all data on the GPU, which is done if it leaves enough memory for the training itself.
data_bytes = rock.nbytes + surface.nbytes
if device.type == "cuda" and torch.cuda.mem_get_info()[0] > data_bytes + 20e9:
    rock, surface, vs30, train, validation = (t.to(device) for t in (rock, surface, vs30, train, validation))


def get_batch(rows):
    """Rock motions, Vs30, and the surface motions divided by the rock PGA."""
    x, v, y = rock[rows].to(device), vs30[rows].to(device), surface[rows].to(device)
    return x, v, y / rock_pga(x)


# ---- Model, optimizer and learning rate ------------------------------------------------------------------------------
model = UNO().to(device)
print(f"{count_parameters(model):,} parameters", flush=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
n_batches = math.ceil(len(train) / args.batch) * args.epochs


def learning_rate(step):
    """Share of the highest learning rate: rises over the first batches, then falls to zero along a cosine."""
    return min(1.0, (step + 1) / WARMUP_BATCHES) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / n_batches)))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate)

# Continue an earlier run with the same name, if there is one.
first_epoch, best = 0, float("inf")
if (out / "last.pt").exists():
    saved = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    if saved["settings"] != vars(args):
        raise SystemExit(f"{out} holds a run with other settings. Use a new --name.")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["random_state"])
    first_epoch, best = saved["epoch"], saved["best"]
    print(f"continuing after epoch {first_epoch}", flush=True)
(out / "settings.json").write_text(json.dumps(vars(args), indent=1) + "\n")


# ---- Training --------------------------------------------------------------------------------------------------------
def validate():
    """Errors on the validation pairs.

    val_time      mean of L_time, which decides the best epoch
    val_time_p50  its median, and val_time_p95 its 95th percentile
    pga_mean      mean of ln(PySeismoSoil PGA / model PGA), pga_std its standard deviation, pga_worst its largest size
    """
    model.eval()
    errors, pga = [], []
    with torch.no_grad():
        for i in range(0, len(validation), 96):
            x, v, y = get_batch(validation[i:i + 96])
            p = model.normalized(x, v, dt)
            errors.append(time_term(p, y))
            pga.append(torch.log(y.abs().amax(1) / p.abs().amax(1).clamp_min(1e-12)))
    errors, pga = torch.cat(errors).cpu().numpy(), torch.cat(pga).cpu().numpy()
    return dict(val_time=errors.mean(), val_time_p50=np.median(errors), val_time_p95=np.percentile(errors, 95),
                pga_mean=pga.mean(), pga_std=pga.std(), pga_worst=np.abs(pga).max())


for epoch in range(first_epoch + 1, args.epochs + 1):
    start = time.time()
    model.train()
    order = train[torch.randperm(len(train)).to(train.device)]
    loss_sum = torch.zeros((), device=device)
    for i in range(0, len(order), args.batch):
        x, v, y = get_batch(order[i:i + args.batch])
        optimizer.zero_grad(set_to_none=True)
        loss = total_loss(model.normalized(x, v, dt), y, dt)
        loss.mean().backward()
        optimizer.step()
        scheduler.step()
        loss_sum += loss.detach().sum()

    log = dict(epoch=epoch, train_loss=loss_sum.item() / len(train), **validate(), seconds=time.time() - start)
    log = {k: round(float(v), 6) if k != "epoch" else v for k, v in log.items()}
    if not math.isfinite(log["train_loss"]):
        raise SystemExit("the loss is not finite. last.pt still holds the epoch before.")
    print(log, flush=True)
    new_file = not (out / "log.csv").exists()
    with open(out / "log.csv", "a", newline="") as f:
        writer = csv.DictWriter(f, log)
        if new_file:
            writer.writeheader()
        writer.writerow(log)

    if log["val_time"] < best:
        best = log["val_time"]
        torch.save(model.state_dict(), out / "best.pt")
    # Written under another name first, so that a job killed while saving does not leave a broken last.pt.
    torch.save(dict(epoch=epoch, best=best, settings=vars(args), model=model.state_dict(), optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(), random_state=torch.get_rng_state()), out / "last.tmp")
    os.replace(out / "last.tmp", out / "last.pt")
