# Training

`train.py` holds the training procedure of the final model in the paper, and its default settings are the ones used there. The training data are not part of this repository. To train on your own simulations, put them in an HDF5 file:

| Dataset | Shape | Content |
|---|---|---|
| `rock` | (pairs, samples) | rock outcrop acceleration in m/s² |
| `surface` | (pairs, samples) | surface acceleration in m/s² |
| `vs30` | (pairs,) | Vs30 in m/s |
| `set` | (pairs,) | text, `"train"` or `"validation"` |

The HDF5 file also needs an attribute `dt`, which is the time step in seconds. All records, in all files that you train on together, must have the same time step and length, and at least 60 samples per second. The model in the paper was trained on 100 s records at 100 Hz (`dt` of 0.01, 10,000 samples). 

The weights of the loss terms were chosen for training on input motions sampled at 100 Hz. For the same motions, `L_freq` is proportional to 1/sqrt(sampling rate), so at another rate its share of the total loss changes. For training on motions sampled at a rate other than 100 Hz, adjustment of the weights on the loss terms may be needed.

```python
import h5py

with h5py.File('my_training_data.h5', 'w') as f:
    f.attrs['dt'] = 0.01 # s, use the time step of your records
    f['rock'], f['surface'], f['vs30'] = rock, surface, vs30
    f['set'] = ['train', 'train', 'validation'] 

# example with 3 pairs: the first two train the model, the third validates it
#           rock      surface      vs30      set
# pair 0   rock[0]   surface[0]   vs30[0]   'train'
# pair 1   rock[1]   surface[1]   vs30[1]   'train'
# pair 2   rock[2]   surface[2]   vs30[2]   'validation'
```

Then run

```
python train.py --data my_training_data.h5 --name my_model
```

`python train.py --help` lists the settings. The results go to `runs/my_model/`, and the comment at the top of `train.py` describes each file. If training stops early, run the same command again and it should continue from the last finished epoch. To use the new model:

```python
model = load_model('../training/runs/my_model/best.pt')     # from the model folder
```

The model in the paper was trained on 123,972 pairs for 50 epochs, at about 3 minutes per epoch on one Nvidia H200 GPU. The program holds all pairs in memory, which takes about 11 GB for that many.

**For application to another region:** the travel time of the waves through the soil comes from a table in `../model/uno_1d.py`, computed from the median SFBA profiles. Replace `TRAVEL_TIME` there if your velocity profiles are different.
