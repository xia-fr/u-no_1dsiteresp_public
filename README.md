# Data-driven nonlinear site response module for the San Francisco Bay Area

A U-shaped Fourier Neural Operator that predicts the acceleration time series at the soil surface from the acceleration time series of a rock outcrop and the Vs30 of the site. It was trained to reproduce the 1D nonlinear site response from the code [PySeismoSoil](https://github.com/Caltech-geoquake/PySeismoSoil) for median San Francisco Bay Area (SFBA) velocity profiles, and takes about one second per motion on a single CPU core, or a small fraction of that on a GPU.

A GPU is used if PyTorch finds one, but it is not needed to run the model.

It accompanies the paper:

> Xia, F., G. Lavrentiadis, and D. Asimaki. A Data-Driven Nonlinear Site Response Module for Accelerated Ground-Motion Simulation: Application to the San Francisco Bay Area. Submitted to the *Bulletin of the Seismological Society of America*.

## Quick start

Run this from the `model` folder, or add that folder to your Python path as the example notebook does.

```python
from predict import load_model, predict

model = load_model()
surface = predict(input_accel, vs30=400, dt=0.01, model=model)
```

- `input_accel` is a NumPy array with the rock acceleration in **m/s²** (not g): one motion, or several as (# motions, record length).
- `vs30` is in m/s: one value, or one per motion.
- `dt` is the time step in seconds.

[`example/example.ipynb`](example/example.ipynb) shows this on 20 sample motions, compares the results with PySeismoSoil, and has a section for loading your own record.

## When to use it

| | Intended range |
|---|---|
| Sites | San Francisco Bay Area, as the median velocity profile for each Vs30 |
| Vs30 | 250 to 750 m/s |
| Rock PGA | up to about 2 g |
| Frequencies | 0.25 to 20 Hz |
| Sampling rate | at least 60 Hz (trained at 100 Hz) |
| Record length | 100 s; add zeros to the end of shorter records |

- **The input must represent outcropping rock with a shear-wave velocity of 1000 m/s.** If a simulated motion already includes the response of softer material near the surface, adjust it to this reference first. Otherwise that part of the site response is counted twice.
- **For strong shaking, the model underpredicts the highest frequencies,** close to 20 Hz.
- **The model represents a median profile.** Where a measured velocity profile is available, a site-specific analysis is preferable.

`predict` stops if the sampling rate is too low, and warns if Vs30 or the rock PGA is outside the range. The paper describes how the model was tested.

## Files

```
example/
  example.ipynb         how to use the model, with figures
  sample_motions.h5     20 sample rock motions and their corresponding surface motions from PySeismoSoil
model/
  uno_1d.py             the u-no model code
  predict.py            loads the trained model and runs it
  weights.pt            trained weights for the u-no model
  settings.json         settings that the model was trained with
training/
  train.py              trains the model
  loss.py               defines the training loss
  README.md             how to train on your own data
```

## Licenses

- Code: BSD 3-Clause, see [LICENSE](LICENSE).
- Trained weights and sample motions: CC BY 4.0, see [LICENSE-DATA](LICENSE-DATA).

If you use the model, please cite the paper above.

## Acknowledgments

This research was supported by the Statewide California Earthquake Center (Contribution No. 23186). SCEC is funded by NSF Cooperative Agreement EAR-2225216 and USGS Cooperative Agreement G26AC00077-00. Additional support was provided by the California Institute of Technology.
