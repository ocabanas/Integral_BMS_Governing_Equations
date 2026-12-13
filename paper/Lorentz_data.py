#!/usr/bin/env python
"""Generate noisy Lorenz-system datasets (SNR 40, 30 and 20) as CSV files.

Reproduces the data-generation cell of ``MCMC_Lorentz.py``:
  - classic Lorenz system (sigma=10, rho=28, beta=8/3), x0=(1, 1, 1)
  - t in [0, 15], 2000 equispaced points, RK45 with rtol=atol=1e-9
  - Gaussian noise per variable, with scale eps * std(variable), eps = 10**(-SNR/20)

Output goes next to this script (``scripts/``), using the same CSV layout as the datasets in Examples/datasets/
(pandas index column + ``t,x,y,z``), e.g. ``lorentz_SNR_40_0.csv``.

Usage:  python scripts/Lorentz_data.py
"""
import os

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

SNRS = [40, 30, 20]         # signal-to-noise ratios in dB
SEED = 0                 # same seed for every SNR: only the noise amplitude differs
OUT_DIR = os.path.dirname(os.path.abspath(__file__))   # the CSVs are saved next to this script


def lorenz(t, state, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]


def make_clean():
    dt = 0.01
    x0 = [-8, 8, 27]  # initial condition
    T_full = 5
    t_eval = np.arange(0, T_full, dt)
    t_span = (t_eval[0], t_eval[-1])
    return solve_ivp(lorenz, t_span, x0, t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-9)


def add_noise(sol, snr_db, seed):
    rng = np.random.default_rng(seed)
    eps = 10 ** -(snr_db / 20)
    data = {"t": sol.t}
    for name, series in zip(["x", "y", "z"], sol.y):
        data[name] = series + eps * rng.normal(scale=np.std(series), size=series.shape)
    return pd.DataFrame(data)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    sol = make_clean()
    for snr in SNRS:
        df = add_noise(sol, snr, SEED)
        path = os.path.normpath(os.path.join(OUT_DIR, f"lorentz_SNR_{snr}_0.csv"))
        df.to_csv(path)
        print(f"SNR {snr}: wrote {len(df)} rows -> {path}")


if __name__ == "__main__":
    main()
