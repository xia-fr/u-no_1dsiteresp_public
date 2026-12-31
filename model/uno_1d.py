"""The site response model: a U-shaped neural operator (U-NO) that turns the acceleration of a rock outcrop
into the acceleration at the soil surface, for a site described by its Vs30.
U-NO code adapted from https://github.com/ashiq24/UNO for application to 1D site response.

To run the trained model, use predict.py. This file only holds the network.

Steps from input to output (the names follow the Methods section of the paper):

  rock acceleration, Vs30, dt
    1. Divide the rock motion by its own PGA, so that weak and strong motions have the same scale.
    2. Give the network three channels: the normalized motion, the cube root of Vs30, and ln(PGA).
    3. Lifting layer P -> four Fourier layers H1 to H4 -> projection layer Q.
    4. Shift the result later by the time the waves need to cross the soil column.
    5. Multiply by the rock PGA.
  surface acceleration, with the same length and time step as the input

Shape of the network at the training rate of 100 Hz, where Nt is the number of time samples:

  P         3 -> 32 channels     Nt
  H1       32 -> 64 channels     Nt     -> 3/4 Nt    up to 30 Hz       ----+
  H2       64 -> 128 channels    3/4 Nt -> 3/8 Nt    up to 10.24 Hz        | skip connection
  H3      128 -> 64 channels     3/8 Nt -> 3/4 Nt    up to 10.24 Hz        |
  H4  64 + 64 -> 32 channels     3/4 Nt -> Nt        up to 30 Hz       <---+
  Q   32 + 32 -> 1 channel       Nt                  (the second 32 are a skip connection from P)
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

G = 9.81 # m/s^2

# Sizes of the trained network. The trained weights only fit these values.
TRAINING_DT = 0.01                          # s, time step of the training motions (100 Hz)
KNOT_HZ = 0.1                               # Hz, spacing of the stored Fourier weights
LIFTED_CHANNELS = 32                        # channels after the lifting layer P
HIDDEN_CHANNELS = 250                       # channels inside the lifting and projection layers
LAYER_CHANNELS = (64, 128, 64, 32)          # output channels of H1 to H4
LAYER_MAX_HZ = (30.0, 10.24, 10.24, 30.0)   # highest frequency that the Fourier weights of H1 to H4 act on
LAYER_SIZES = (0.75, 0.375, 0.75, 1.0)      # output samples of H1 to H4, relative to Nt at 100 Hz

# Small-strain travel time in seconds of a vertical shear wave from the top of the rock (Vs = 1000 m/s) to the surface.
# It is the sum of thickness / Vs over the layers of the median San Francisco Bay Area profile,
# for Vs30 = 250, 260, ..., 750 m/s.
TRAVEL_VS30 = (250.0, 750.0)
TRAVEL_TIME = (0.29261, 0.28428, 0.27648, 0.26913, 0.26219, 0.25560, 0.24934, 0.24335, 0.23662, 0.23113, 0.22584,
               0.21976, 0.21385, 0.20811, 0.20253, 0.19710, 0.19181, 0.18565, 0.18062, 0.17471, 0.16992, 0.16425,
               0.15869, 0.15323, 0.14788, 0.14263, 0.13648, 0.13142, 0.12646, 0.12159, 0.11680, 0.11110, 0.10649,
               0.10195, 0.09749, 0.09311, 0.08880, 0.08456, 0.08038, 0.07627, 0.07322, 0.06923, 0.06630, 0.06242,
               0.05959, 0.05681, 0.05408, 0.05138, 0.04874, 0.04613, 0.04355)


def resample(x, n_out):
    """Changes the number of time samples of x to n_out, by cutting or zero-padding its Fourier spectrum.

    Unlike picking or interpolating samples, this does not fold high frequencies back into lower ones (aliasing).
    """
    n_in = x.shape[-1]
    if n_in == n_out:
        return x
    X = torch.fft.rfft(x, norm="forward")
    out = torch.zeros(*x.shape[:-1], n_out // 2 + 1, dtype=X.dtype, device=x.device)
    # Leave out the Nyquist frequency of the coarser of the two rates, since its phase is not defined there.
    k = (min(n_in, n_out) - 1) // 2 + 1
    out[..., :k] = X[..., :k]
    return torch.fft.irfft(out, n=n_out, norm="forward")


def delay(x, seconds, dt, pad_s=1.0):
    """Shifts each record of x, shape (batch, channels, time), later by its own number of seconds, shape (batch,).

    The shift is a change of phase in the Fourier spectrum. It can therefore be a fraction of a time step, and it
    leaves the Fourier amplitudes as they are. pad_s seconds of zeros are added first, because a phase shift is
    circular: without them, the end of the record would reappear at its start.
    """
    n = x.shape[-1]
    n_padded = n + int(round(pad_s / dt))
    X = torch.fft.rfft(x, n=n_padded)
    f = torch.fft.rfftfreq(n_padded, dt, device=x.device)
    X = X * torch.exp(-2j * math.pi * f * seconds[:, None, None])
    if x.device.type == "cpu":
        # Double precision, because on some CPUs PyTorch's single-precision inverse FFT of one record on its own is
        # wrong by up to a few percent at some record lengths (seen with PyTorch 2.16).
        X = X.to(torch.cdouble)
    return torch.fft.irfft(X, n=n_padded)[..., :n].to(x.dtype)


class SpectralConv(nn.Module):
    """Multiplies the Fourier spectrum by learned complex weights, up to the frequency max_hz.

    A standard Fourier neural operator stores one weight for each Fourier mode. Mode k of a record that lasts
    T seconds has the frequency k / T, so those weights only suit records of one duration. Here the weights are
    stored at fixed frequencies instead, every KNOT_HZ, and interpolated to the frequencies of the record.
    The same weights then work for any duration, and there are far fewer of them.
    """

    def __init__(self, c_in, c_out, max_hz):
        super().__init__()
        self.max_hz = max_hz
        n_knots = int(round(max_hz / KNOT_HZ)) + 1
        scale = (1 / (2 * c_in)) ** 0.5
        self.weight = nn.Parameter(scale * torch.randn(c_in, c_out, n_knots, dtype=torch.cfloat))

    def weights_at(self, duration):
        """The weights at the Fourier frequencies k / duration of a record, by linear interpolation."""
        n_modes = int(round(self.max_hz * duration))
        position = torch.arange(n_modes, device=self.weight.device) / duration / KNOT_HZ     # in units of knots
        left = position.floor().long().clamp(max=self.weight.shape[-1] - 2)
        a = (position - left).to(torch.float32)
        return self.weight[..., left] * (1 - a) + self.weight[..., left + 1] * a

    def forward(self, x, n_out, dt):
        """x has shape (batch, c_in, time) and time step dt. Returns (batch, c_out, n_out) over the same duration."""
        n_in = x.shape[-1]
        W = self.weights_at(n_in * dt)
        n_modes = W.shape[-1]
        if n_modes > min(n_in, n_out) // 2:
            raise ValueError(f"The model needs records with at least {2 * max(LAYER_MAX_HZ):g} samples per second. "
                             "Resample the record to 100 Hz first, or check dt.")
        # norm="forward" gives Fourier coefficients that do not depend on the number of samples.
        X = torch.fft.rfft(x, norm="forward")[..., :n_modes]
        out = torch.zeros(x.shape[0], W.shape[1], n_out // 2 + 1, dtype=X.dtype, device=x.device)
        out[..., :n_modes] = torch.einsum("bik,iok->bok", X, W)
        return torch.fft.irfft(out, n=n_out, norm="forward")


class FourierLayer(nn.Module):
    """One Fourier layer H: a spectral path plus a pointwise linear path, followed by a GELU activation.

    The linear path acts on every time sample separately, so it also carries the frequencies above max_hz.
    """

    def __init__(self, c_in, c_out, max_hz):
        super().__init__()
        self.conv = SpectralConv(c_in, c_out, max_hz)
        self.w = nn.Conv1d(c_in, c_out, 1)

    def forward(self, x, n_out, dt):
        return F.gelu(self.conv(x, n_out, dt) + resample(self.w(x), n_out))


def pointwise_mlp(c_in, c_hidden, c_out):
    """A small network applied to every time sample separately (a convolution with kernel size 1)."""
    return nn.Sequential(nn.Conv1d(c_in, c_hidden, 1), nn.GELU(), nn.Conv1d(c_hidden, c_out, 1))


def rock_pga(rock):
    """PGA of each motion in rock, shape (batch, time), in the same unit. The lower limit avoids dividing by zero."""
    return rock.abs().amax(-1, keepdim=True).clamp_min(1e-9)


class UNO(nn.Module):
    """The full model. model(rock, vs30, dt) returns the surface acceleration in m/s^2."""

    def __init__(self):
        super().__init__()
        c = LAYER_CHANNELS
        c_in = (LIFTED_CHANNELS, c[0], c[1], c[2] + c[0])       # H4 also gets the output of H1
        self.lifting = pointwise_mlp(3, HIDDEN_CHANNELS, LIFTED_CHANNELS)
        self.blocks = nn.ModuleList(FourierLayer(c_in[i], c[i], LAYER_MAX_HZ[i]) for i in range(4))
        self.skip_lift = nn.Conv1d(LIFTED_CHANNELS, LIFTED_CHANNELS, 1, bias=False)     # skip from P to Q
        self.skip_0 = nn.Conv1d(c[0], c[0], 1, bias=False)                              # skip from H1 to H4
        self.projection = pointwise_mlp(c[3] + LIFTED_CHANNELS, HIDDEN_CHANNELS, 1)
        # A buffer is saved with the weights but is not trained.
        self.register_buffer("travel_table", torch.tensor(TRAVEL_TIME))

    def travel_time(self, vs30):
        """Travel time through the soil column in seconds, interpolated from the table for each Vs30, shape (batch,).

        Outside 250 to 750 m/s it stays at the value of the nearest end.
        """
        low, high = TRAVEL_VS30
        last = len(self.travel_table) - 1
        position = ((vs30 - low) / (high - low) * last).clamp(0, last)
        left = position.floor().long().clamp(max=last - 1)
        a = position - left
        return self.travel_table[left] * (1 - a) + self.travel_table[left + 1] * a

    def forward(self, rock, vs30, dt=TRAINING_DT):
        """Surface acceleration in m/s^2, shape (batch, time).

        rock   rock outcrop acceleration in m/s^2, shape (batch, time)
        vs30   Vs30 of each site in m/s, shape (batch,)
        dt     time step of the records in seconds, the same for the whole batch
        """
        return self.normalized(rock, vs30, dt) * rock_pga(rock)

    def normalized(self, rock, vs30, dt=TRAINING_DT):
        """Surface acceleration divided by the rock PGA, which is what the training loss compares."""
        n = rock.shape[-1]
        pga = rock_pga(rock)

        # The three input channels. The second and third are constant in time.
        # ln(PGA) is shifted and scaled so that 0.005 g becomes -1 and 2 g becomes +1.
        intensity = torch.log(pga / G / 0.1) / math.log(20)
        site = vs30[:, None] ** (1 / 3)
        x = torch.stack([rock / pga, site.expand_as(rock), intensity.expand_as(rock)], 1)

        # Samples in the output of each layer. H1 to H3 keep the samples per second that they had in training, whatever
        # the rate of the record. H4 returns to the samples of the record itself.
        n_out = [int(round(n * dt / TRAINING_DT * size)) for size in LAYER_SIZES[:3]] + [n]

        x = self.lifting(x)
        lifted = self.skip_lift(x)
        for i, block in enumerate(self.blocks):
            x = block(x, n_out[i], dt * n / x.shape[-1])        # the duration n * dt is the same in every layer
            if i == 0:
                first = self.skip_0(x)
            if i == 2:
                x = torch.cat([x, resample(first, x.shape[-1])], 1)
        x = self.projection(torch.cat([x, lifted], 1))

        # The network predicts the surface motion without the travel time through the soil, which is added here.
        return delay(x, self.travel_time(vs30), dt)[:, 0]


def count_parameters(model):
    """Number of trained parameters. A complex number counts as two."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
