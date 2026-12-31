"""The training loss: the weighted sum of the four terms in the Loss Function section of the paper.

  loss = 0.4 * L_time + L_freq + 0.25 * L_peak + 0.2 * L_band

Every term is a ratio, so weak and strong motions count on the same scale. In all functions, pred (the model) and
true (PySeismoSoil) are surface accelerations of shape (batch, time), both divided by the rock PGA of their motion,
and the result has one value per motion.
"""
import numpy as np
import torch

# Weights for the different parts of the loss function
W_TIME, W_FREQ, W_PEAK, W_BAND = 0.4, 1.0, 0.25, 0.2

EPS = 1e-12 # keeps the slope of a square root finite when pred and true are the same


def time_term(pred, true):
    """L_time: RMS of the difference between the two waveforms, divided by the RMS of true."""
    return torch.sqrt(((pred - true) ** 2).mean(-1) / (true ** 2).mean(-1) + EPS)


def freq_term(pred, true):
    """L_freq: difference between the two Fourier amplitude spectra, divided by the peak of the predicted spectrum."""
    P, Y = torch.fft.rfft(pred).abs(), torch.fft.rfft(true).abs()
    peak = P.amax(-1, keepdim=True)
    return torch.sqrt((((P - Y) / peak) ** 2).sum(-1) / pred.shape[-1] + EPS)


def peak_term(pred, true):
    """L_peak: relative error of the PGA.

    A narrow false spike barely changes L_time and L_freq, but it changes this term in full.
    """
    p, y = pred.abs().amax(-1), true.abs().amax(-1)
    return (p - y).abs() / y


def band_term(pred, true, dt, f_low=0.1, f_high=25.0, n_bands=24):
    """L_band: RMS over frequency bands of ln(band amplitude of pred / band amplitude of true).

    The bands have equal width in log frequency, and the amplitude of a band is the RMS of its Fourier amplitudes.
    A band that is 20 % off therefore counts the same at 0.2 Hz as at 20 Hz, however little energy it has.
    """
    P, Y = torch.fft.rfft(pred).abs() ** 2, torch.fft.rfft(true).abs() ** 2
    edges = np.searchsorted(np.fft.rfftfreq(pred.shape[-1], dt), np.geomspace(f_low, f_high, n_bands + 1))
    if np.any(np.diff(edges) == 0):
        raise ValueError("The records are too short: some frequency bands of the loss hold no Fourier frequency.")
    P = torch.stack([P[:, i:j].mean(-1) for i, j in zip(edges[:-1], edges[1:])], -1)
    Y = torch.stack([Y[:, i:j].mean(-1) for i, j in zip(edges[:-1], edges[1:])], -1)
    # A floor far below the amplitudes that matter keeps the logarithm finite
    floor = 1e-10 * Y.amax(-1, keepdim=True) + 1e-30
    ln_ratio = 0.5 * torch.log((P + floor) / (Y + floor))  # 0.5 because P and Y are squared amplitudes
    return torch.sqrt((ln_ratio ** 2).mean(-1) + EPS)


def total_loss(pred, true, dt):
    """The weighted sum of the four terms, for each motion. dt is the time step in seconds."""
    return (W_TIME * time_term(pred, true) + W_FREQ * freq_term(pred, true)
            + W_PEAK * peak_term(pred, true) + W_BAND * band_term(pred, true, dt))
