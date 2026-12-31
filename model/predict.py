"""Load the trained model and run it on input rock accel. motions.

  from predict import load_model, predict

  model = load_model()
  surface = predict(rock, vs30=400, dt=0.01, model=model)       # m/s^2 in, m/s^2 out
"""
import warnings
from pathlib import Path

import numpy as np
import torch

from uno_1d import G, LAYER_MAX_HZ, UNO

WEIGHTS = Path(__file__).with_name("weights.pt")

# Range that the model is intended for (see the README).
VS30_RANGE = (250, 750)                     # m/s
MAX_ROCK_PGA = 2.0                          # g
MIN_RATE = 2 * max(LAYER_MAX_HZ)            # samples per second


def load_model(weights=WEIGHTS, device=None):
    """The trained model, which is loaded on the GPU if there is one. 
    'weights' is the path to the file containing the trained weights for the model.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = UNO()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def predict(input_accel, vs30, dt, model, batch_size=32):
    """Surface acceleration in m/s^2 for one or more rock motions, as a NumPy array with the same shape as rock.

    input_accel  rock outcrop acceleration in m/s^2 (not g), has the shape (time,) for one motion or 
                   (motions, time) for several
    vs30         Vs30 of the site in m/s: one value, or one value per motion
    dt           time step of the records in seconds, the same for all of them (0.01 is 100 Hz)
    model        from load_model()
    batch_size   motions to run at the same time; use a smaller number if memory runs out
    """
    input_accel = np.asarray(input_accel, dtype=np.float32)
    motions = np.atleast_2d(input_accel)
    vs30 = np.broadcast_to(np.asarray(vs30, dtype=np.float32), len(motions))
    check_inputs(motions, vs30, dt)

    device = next(model.parameters()).device
    surface = np.empty_like(motions)
    with torch.no_grad():
        for i in range(0, len(motions), batch_size):
            batch = slice(i, i + batch_size)
            x = torch.tensor(motions[batch], device=device)
            v = torch.tensor(vs30[batch], device=device)
            surface[batch] = model(x, v, dt).cpu().numpy()
    return surface.reshape(input_accel.shape)


def check_inputs(motions, vs30, dt):
    """Stops if the model cannot run on the inputs, and warns if they are outside the range it is intended for."""
    if motions.ndim != 2:
        raise ValueError("rock must have the shape (time,) or (motions, time)")
    if not np.isfinite(motions).all():
        raise ValueError("rock holds values that are not finite numbers")
    if dt <= 0 or 1 / dt < MIN_RATE * (1 - 1e-6):
        raise ValueError(f"The model needs records with at least {MIN_RATE:g} samples per second (dt of at most "
                         f"{1 / MIN_RATE:.4f} s), but dt is {dt:g} s. Resample the record to 100 Hz first.")
    low, high = VS30_RANGE
    if vs30.min() < low or vs30.max() > high:
        warnings.warn(f"The model is intended for Vs30 from {low} to {high} m/s, but got {vs30.min():g} to "
                      f"{vs30.max():g} m/s.", stacklevel=3)
    pga = np.abs(motions).max() / G
    if pga > MAX_ROCK_PGA:
        warnings.warn(f"The model is intended for rock PGA up to about {MAX_ROCK_PGA:g} g, but the largest one here is "
                      f"{pga:.3g} g. Check that rock is in m/s^2.", stacklevel=3)
