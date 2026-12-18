#!/usr/bin/env python
"""Two-step I-BMS search on a stored 2D Strogatz dataset. Same method and outputs as ``run_mcmc_lorentz.py``; only the
dimension and the per-system setup (true equations, step-1 trajectory, smoothing) change.

  step 1: coupled (x, y) parallel-tempering search on a short part of the trajectory (T_search time units, set per
          system in SYSTEMS below), where the search is reliable.
  step 2: a new search on the full trajectory, started from the best model of step 1: that model is placed in every
          temperature and fitted on the full data starting from its step-1 fit (a fit from scratch can fail on long
          trajectories), then the parallel-tempering search continues.

The true model of the system is fitted on both parts of the trajectory. Everything is saved under
``paper/results_strogatz/`` prefixed with the experiment identifier (default ``<system>_run_1``); the files are the same
as in run_mcmc_lorentz.py:

    <experiment>_true.pkl / .json          true model fitted on the FULL trajectory (+ its energy on the step-1 part)
    <experiment>_dl_step1.csv / _step2.csv      energy (description length) of the T=1 chain at every step
    <experiment>_trace_step1.csv / _step2.csv   T=1 chain model at every step, as strings (x, y)
    <experiment>_best_step1.pkl / .json    best model of step 1 (energy on the step-1 data)
    <experiment>_best.pkl / .json          best model of step 2 = best model for the FULL trajectory

Usage:

    python paper/run_mcmc_strogatz.py [system] [experiment] [nsteps_step1] [nsteps_step2] [snr] [step1_fraction]

snr (optional, e.g. 40 or 30) selects the dataset <system>_SNR_<snr>_0.csv instead of the SNR-20 one of SYSTEMS; use an
experiment name that says so (e.g. pred_prey_snr40_run_1). step1_fraction (optional, e.g. 0.5) sets the step-1 window to that
fraction of the trajectory instead of the T_search of SYSTEMS.

with system one of the keys of SYSTEMS. With nsteps_step1 = 0 there is NO step 1: one search of nsteps_step2 steps runs on
the full trajectory from the initial models of a new search (no warm start; the true model is fitted from the default
and the generating parameters only). A run refuses to start if its experiment already has outputs, unless
OVERWRITE = True below.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import gc
import re
import sys
import json
import time
import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ----------------------------------------------------------------------------------------
# Systems: what changes from one dataset to the next
#   dataset   csv in paper/ (columns: index, t, x, y)
#   true      true equations, one per variable, in the Tree string syntax (parameters are _a<i>_ in the x equation,
#             _b<i>_ in the y equation)
#   p0        data-generating values of those parameters: second starting point for the fit of the true model
#   T_search  length (time units) of the step-1 trajectory (run_1 used ~40% of the trajectory; bact_res, bar_mag,
#             glider and pred_prey were redone for run_2 with 60%; each JSON records the value used)
#   savgol    Savitzky-Golay smoothing of the data and of its derivative, per noise level: {snr: ((window, polyorder) of x,
#             (window, polyorder) of y)}. The SNR-20 entry is used when no snr is given; an snr without an entry stops the run.
#   true_ops  operators the true model uses that are not in the search set OPS (their prior is kept for the true model)
# ----------------------------------------------------------------------------------------
SYSTEMS = {
    # x' = 20 - x - xy/(1+0.5x^2),  y' = 10 - xy/(1+0.5x^2)
    'bact_res': dict(
        dataset='bact_res_SNR_20_0.csv',
        true=['(_a0_ + ((-1 * x) + (((-1 * x) * y) / (1 + (_a1_ * pow2(x))))))',
              '(_b0_ + (((-1 * x) * y) / (1 + (_b1_ * pow2(x)))))'],
        p0={'_a0_': 20., '_a1_': 0.5, '_b0_': 10., '_b1_': 0.5},
        T_search=18.0, savgol={40: ((11, 2), (11, 2)), 20: ((15, 2), (41, 2))}, true_ops={}),
    # x' = 0.5 sin(x-y) - sin(x),  y' = 0.5 sin(y-x) - sin(y)
    'bar_mag': dict(
        dataset='bar_mag_SNR_20_0.csv',
        true=['((_a0_ * sin((x - y))) - sin(x))',
              '((_b0_ * sin((y - x))) - sin(y))'],
        p0={'_a0_': 0.5, '_b0_': 0.5},
        T_search=9.0, savgol={40: ((11, 2), (11, 2)), 20: ((15, 2), (15, 2))}, true_ops={}),
    # x' = -0.05 x^2 - sin(y),  y' = x - cos(y)/x
    'glider': dict(
        dataset='glider_SNR_20_0.csv',
        true=['((_a0_ * pow2(x)) - sin(y))',
              '(x - (cos(y) / x))'],
        p0={'_a0_': -0.05},
        T_search=12.0, savgol={40: ((11, 2), (11, 2)), 20: ((15, 3), (15, 2))}, true_ops={}),
    # x' = x(3 - x - 2y),  y' = y(2 - x - y)
    'lotka_volterra': dict(
        dataset='lotka_volterra_SNR_20_0.csv',
        true=['((_a0_ * x) + ((_a1_ * (x * y)) + (_a2_ * pow2(x))))',
              '((_b0_ * y) + ((_b1_ * (x * y)) + (_b2_ * pow2(y))))'],
        p0={'_a0_': 3., '_a1_': -2., '_a2_': -1., '_b0_': 2., '_b1_': -1., '_b2_': -1.},
        T_search=5.0, savgol={40: ((15, 2), (15, 2)), 20: ((15, 2), (15, 2))}, true_ops={}),
    # x' = x(4 - x - y/(1+x)),  y' = y(x/(1+x) - 0.075 y)
    'pred_prey': dict(
        dataset='pred_prey_SNR_20_0.csv',
        true=['(x * (_a0_ - (x + (y / (_a1_ + x)))))',
              '(y * ((x / (_b1_ + x)) - (_b0_ * y)))'],
        p0={'_a0_': 4., '_a1_': 1., '_b0_': 0.075, '_b1_': 1.},
        T_search=9.0, savgol={40: ((11, 2), (11, 2)), 20: ((15, 2), (15, 2))}, true_ops={}),
    # x' = cos(x)/tan(y),  y' = sin(x)(cos^2(y) + 0.1 sin^2(y))
    'sh_flow': dict(
        dataset='sh_flow_SNR_20_0.csv',
        true=['(cos(x) / tan(y))',
              '(sin(x) * (pow2(cos(y)) + (_b0_ * pow2(sin(y)))))'],
        p0={'_b0_': 0.1},
        T_search=8.0, savgol={40: ((11, 2), (11, 2)), 20: ((21, 2), (21, 2))}, true_ops={'tan': 1}),
    # x' = 10(y + (x - x^3)/3),  y' = -x/10
    'vd_pol': dict(
        dataset='vd_pol_SNR_20_0.csv',
        true=['(_a0_ * (y + (_a1_ * (x - pow3(x)))))',
              '(x * _b0_)'],
        p0={'_a0_': 10., '_a1_': 1. / 3., '_b0_': -0.1},
        T_search=6.0, savgol={40: ((9, 2), (9, 2)), 20: ((5, 2), (15, 2))}, true_ops={}),
}

# ----------------------------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------------------------
system = 'bact_res'                       # key of SYSTEMS
experiment = None                         # identifier used in every output file name (default: <system>_run_1)
nsteps_1 = 3000                           # MCMC steps of step 1 (short trajectory)
nsteps_2 = 2000                           # MCMC steps of step 2 (full trajectory)
step1_fraction = None                     # None = T_search of SYSTEMS; or a fraction of the trajectory (e.g. 0.5)
snr = None                                # None = the dataset of SYSTEMS (SNR 20); or 40, 30, ... (file <system>_SNR_<snr>_0.csv)
print_every = 50                          # progress message
save_every = 500                          # checkpoint outputs every this many steps
OVERWRITE = False                         # refuse to run if this experiment already has outputs
n_params = 8                              # parameters available to each equation (must match the prior file)
prior_file = "final_prior_param_sq.named_equations.nv2.np8.2016-09-09 18:49:42.800618.dat"

if len(sys.argv) > 1:
    system = sys.argv[1]
if len(sys.argv) > 2:
    experiment = sys.argv[2]
if len(sys.argv) > 3:
    nsteps_1 = int(sys.argv[3])
if len(sys.argv) > 4:
    nsteps_2 = int(sys.argv[4])
if len(sys.argv) > 5:
    snr = int(sys.argv[5])
if len(sys.argv) > 6:
    step1_fraction = float(sys.argv[6])
if system not in SYSTEMS:
    sys.exit(f'Unknown system "{system}". Choose one of: {", ".join(SYSTEMS)}')
if experiment is None:
    experiment = f'{system}_run_1'
cfg = SYSTEMS[system]
dataset = cfg['dataset']
if snr is not None:                       # same file name with another noise level: <system>_SNR_<snr>_0.csv
    dataset = re.sub(r'SNR_\d+', f'SNR_{snr}', dataset)
T_search = cfg['T_search']

# ----------------------------------------------------------------------------------------
# Paths and imports of the I-BMS code
# ----------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, os.pardir))
SRC = os.path.join(ROOT, 'I-BMS')
RESULTS_DIR = os.path.join(HERE, 'results_strogatz')
DATASETS_DIR = HERE

sys.path.append(SRC)
sys.path.append(os.path.join(SRC, 'Prior'))
import mcmc_ode
from mcmc_ode import *
from parallel_ode import *
from fit_prior import read_prior_par

data_path = dataset if os.path.isabs(dataset) else os.path.join(DATASETS_DIR, dataset)
prefix = os.path.join(RESULTS_DIR, experiment)
OUT_FILES = [f'{prefix}_true.pkl', f'{prefix}_true.json',
             f'{prefix}_dl_step1.csv', f'{prefix}_trace_step1.csv', f'{prefix}_best_step1.pkl', f'{prefix}_best_step1.json',
             f'{prefix}_dl_step2.csv', f'{prefix}_trace_step2.csv', f'{prefix}_best.pkl', f'{prefix}_best.json']

os.makedirs(RESULTS_DIR, exist_ok=True)
existing = [f for f in OUT_FILES if os.path.exists(f)]
if existing and not OVERWRITE:
    sys.exit(f'Experiment "{experiment}" already has outputs ({", ".join(map(os.path.basename, existing))}). '
             f'Choose a new experiment name or set OVERWRITE = True.')

# ----------------------------------------------------------------------------------------
# Load data, smooth and estimate derivatives (on the full trajectory)
# ----------------------------------------------------------------------------------------
XLABS = ['x', 'y']
PREFIXES = ['a', 'b']                     # parameter names of the equation of each variable: a0, a1, ... / b0, b1, ...
data = pd.read_csv(data_path, index_col=0)
x = data[XLABS]
t = pd.Series(data['t'])
print(f'system: {system}   dataset: {data_path}  ({len(data)} points, t in [{t.iloc[0]:g}, {t.iloc[-1]:g}])')

dt = t.to_numpy()[1] - t.to_numpy()[0]
snr_used = 20 if snr is None else snr    # noise level of the dataset (the default datasets of SYSTEMS are SNR 20)
if snr_used not in cfg['savgol']:
    sys.exit(f'No smoothing setup for SNR {snr_used} of "{system}" in SYSTEMS (available: {sorted(cfg["savgol"])}).')
sg = dict(zip(XLABS, cfg['savgol'][snr_used]))   # (window, polyorder) of each variable; window must be odd and <= len(t)

x_hat = {c: savgol_filter(x[c], *sg[c], deriv=0, delta=dt, mode='interp') for c in XLABS}
x_dot = {c: savgol_filter(x[c], *sg[c], deriv=1, delta=dt, mode='interp') for c in XLABS}
dx = [pd.DataFrame(x_hat), pd.DataFrame(x_dot)]

# Step-1 part of the trajectory: the first T_search time units
if step1_fraction is not None:
    T_search = step1_fraction * (t.iloc[-1] - t.iloc[0])
n = int(round(T_search / dt))
x_red = x.iloc[:n]
t_red = t.iloc[:n]
dx_red = [pd.DataFrame(x_hat).iloc[:n], pd.DataFrame(x_dot).iloc[:n]]
print(f'step 1: first {n} points (T = {T_search:g});  step 2: all {len(x)} points')

# ----------------------------------------------------------------------------------------
# Prior, operators and temperature ladder
# ----------------------------------------------------------------------------------------
prior_full = read_prior_par(os.path.join(SRC, 'Prior', prior_file))
prior_par = dict(prior_full)

for op in ['abs', 'tan', 'sinh', 'cosh', 'tanh']:
    del prior_par[f'Nopi_{op}']
    del prior_par[f'Nopi2_{op}']

OPS = {
    "sin": 1, "cos": 1, "exp": 1, "pow2": 1, "pow3": 1, "-": 1,
    "+": 2, "*": 2, "/": 2, "**": 2,
}
# The true model may use operators outside the search set (shear flow: tan). Its description length then includes the
# cost of those operators, taken from the full prior.
OPS_TRUE = {**OPS, **cfg['true_ops']}
PRIOR_TRUE = prior_full if cfg['true_ops'] else prior_par

Ts = sorted(set(
    np.geomspace(1, 10, 60).tolist()[:-1]
    + np.geomspace(10, 100, 10).tolist()[:-1]
))
assert Ts[0] == 1.0 and len(Ts) <= 100
print(len(Ts), 'temperatures')

# Settings written into every JSON file, so that each file is self-contained
settings = {
    'system': system, 'true_equations': cfg['true'],
    'ops': OPS, 'prior_file': prior_file, 'n_params': n_params,
    'smoothing': {'snr': snr_used, **{f'savgol_{c}': {'window': w, 'polyorder': o} for c, (w, o) in sg.items()}},
    'dt': float(dt), 'T_search': T_search, 'nsteps_step1': nsteps_1, 'nsteps_step2': nsteps_2,
    'temperatures': {'n': len(Ts), 'min': Ts[0], 'max': Ts[-1]},
    'energy': 'E = EB + EP; EB = BIC/2 summed over the equations (k = 2 + number of parameters of each equation, '
              'n = number of data points); EP = prior on the operator counts',
    'integrator': 'fixed-step 4th-order Runge-Kutta, one step per sample interval of the data time grid, from x0',
}

# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def build_trees(x_, t_, dx_, ops=OPS, prior=prior_par):
    """One Tree per variable (parameters a*, b*, ...), coupled. Grow the formulas AFTER coupling."""
    trees = [Tree(ops=ops, variables=XLABS, parameters=[f"{p}{i}" for i in range(n_params)],
                  x=x_, t=t_, dx=dx_, prior_par=prior) for p in PREFIXES]
    trees[0].set_couplings(trees)
    return trees


def grow_formulas(trees, formulas):
    for tree, formula in zip(trees, formulas):
        tlist, _, _ = tree._Tree__parse_recursive(formula, vpreturn=True)
        tree._Tree__grow_tree(tree.root, tlist[0], tlist[1])


def fit_true(x_, t_, dx_, start=None, warm=None, direct=None):
    """True model fitted on the data (x_, t_, dx_), the optimiser starting from the default parameters, from `start`
    (dict of parameter values), from the fit of the models `warm` (fitted on a shorter part of the trajectory) or
    directly from `direct` (dict of parameter values; the first data point is the starting state).
    `start` only changes the parameters from which the derivative-based guess begins, so the result still depends on the
    smoothing; `direct` bypasses that guess."""
    trees = build_trees(x_, t_, dx_, OPS_TRUE, PRIOR_TRUE)
    grow_formulas(trees, cfg['true'])
    for tree in trees:
        tree.par_values['d0'].update({k: v for k, v in (start or {}).items() if k in tree.par_values['d0']})
    trees[0].fit_par.clear()         # forget what was cached while the trees were placeholders (shared dicts)
    trees[0].fit_x0.clear()
    if warm is not None:
        warm_fit(trees[0], warm)     # a fit from scratch can fail on long trajectories
    if direct is not None:
        direct_fit(trees[0], direct)
    trees[0].get_sse(fit=True)
    trees[0].get_bic(reset=True)
    trees[0].get_energy(reset=True)
    return trees


def warm_fit(tx, models, p0=None):
    """Fit the coupled system of tx starting from the fit of the previous (shorter) stage, and store it in the fit cache.
    The standard fit starts from the first data point and the derivative-based guess, and can fail on long trajectories.
    With p0 (dict of parameter values) the start is instead the first data point and p0 (`models` is then not used)."""
    n_eq = len(tx.couplings)
    ODE, pmap, pidx, _ = tx.build_vectorial_ODE()
    obs, tt = tx.x['d0'].iloc[:, :n_eq].to_numpy(float), tx.t['d0'].to_numpy(float)
    sse = lambda th: np.nan_to_num(np.sum((obs - tx.rk4(ODE, tt, th[:n_eq], th[n_eq:])) ** 2), nan=1e12, posinf=1e12)
    if p0 is None:
        start = np.r_[models[0].x0_values['d0'], [models[e].par_values['d0'][p] for e in range(n_eq) for p in pmap[e]]]
    else:
        start = np.r_[obs[0], [p0.get(p, 1.0) for e in range(n_eq) for p in pmap[e]]]
    th = mcmc_ode._fit_x0_and_params(sse, start).x
    key = tuple(str(m) for m in tx.couplings)
    tx.fit_x0[key] = {'d0': th[:n_eq]}
    tx.fit_par[key] = {'d0': [{**{p: 1.0 for p in m.parameters}, **{nm: th[n_eq + i] for nm, i in zip(pmap[e], pidx[e])}}
                              for e, m in enumerate(tx.couplings)]}


def direct_fit(tx, p0):
    """Fit the coupled system of tx starting exactly at the first data point and the parameters p0 (no derivative guess)."""
    warm_fit(tx, None, p0=p0)


def slim_copy(trees):
    """Deepcopy the coupled trees WITHOUT the fit caches.

    `fit_par`, `fit_x0` and `representative` are dicts shared by every tree of the search, keyed by
    every structure ever visited, so a plain deepcopy drags the whole run's history along (the pickle
    reached 1.7 GB in Copy3). Pre-filling deepcopy's memo replaces each of them by a dict holding only
    the entry of the current model: the copy stays coupled, and re-fitting it is still a cache hit.
    One deepcopy call keeps the copies coupled to each other.
    """
    key = tuple(str(m) for m in trees[0].couplings)
    rep_key = tuple(m.canonical() for m in trees[0].couplings)
    memo = {}
    for tree in trees:
        for attr, k in (('fit_par', key), ('fit_x0', key), ('representative', rep_key)):
            d = getattr(tree, attr)
            if id(d) not in memo:
                memo[id(d)] = {k: deepcopy(d[k])} if k in d else {}
    return deepcopy(tuple(trees), memo)


def save_json(path, trees, stage, x_, t_, step=None, **extra):
    """Write a version/platform independent description of the coupled model (one tree per variable) to a JSON file:
    equations as strings, fitted parameters (only those used by each equation), initial state, energies, SSE.
    x_, t_ is the data the model was fitted on; step is the MCMC step at which the model was found."""
    num = lambda v: float(v) if np.isfinite(v) else None
    tx = trees[0]
    eqs = [str(m) for m in trees]
    out = {
        'experiment': experiment, 'dataset': os.path.basename(data_path), 'stage': stage, 'mcmc_step': step,
        'variables': XLABS,
        'equations': dict(zip(XLABS, eqs)),                              # d<variable>/dt = equation
        'system': [f'd{v}/dt = {e}' for v, e in zip(XLABS, eqs)],
        'canonical': dict(zip(XLABS, [m.canonical() for m in trees])),   # parameter-name independent form
        'parameters': {v: {p: num(val) for p, val in m.par_values['d0'].items() if p in e}
                       for v, m, e in zip(XLABS, trees, eqs)},
        'x0': dict(zip(XLABS, [num(v) for v in tx.x0_values['d0']])),
        'E': num(tx.E), 'EB': num(tx.EB), 'EP': num(tx.EP), 'BIC': num(tx.bic),
        'sse': dict(zip(XLABS, [num(v) for v in tx.sse['d0']])),
        'data': {'n_points': len(x_), 't_start': num(t_.iloc[0]), 't_end': num(t_.iloc[-1])},
        'settings': settings,
    }
    out.update({k: num(v) for k, v in extra.items()})
    with open(path, 'w') as f:
        json.dump(out, f, indent=2, allow_nan=False)


def new_search(x_, t_, dx_):
    """One parallel-tempering object per variable, coupled."""
    pms = [Parallel(ops=OPS, Ts=Ts, variables=XLABS, parameters=[f"{p}{i}" for i in range(n_params)],
                    x=x_, t=t_, dx=dx_, prior_par=prior_par) for p in PREFIXES]
    pms[0].set_couplings(pms)
    return pms


def run_search(pms, nsteps, step_name, dl_path, trace_path, best_path, json_path, stage, x_, t_, **json_extra):
    """The parallel-tempering loop shared by both steps. Returns (best trees, best energy)."""
    mdl = float(pms[0].t1.E)
    best = slim_copy([pm.t1 for pm in pms])
    best_step = 0
    dl = []
    trace = {v: [] for v in XLABS}        # T=1 chain models as strings, one row per step
    start = time.time()
    for step in range(1, nsteps + 1):
        for pm in pms:
            pm.mcmc_step(verbose=False)
        for _ in range(len(Ts)):          # full sweep of swap attempts
            pms[0].tree_swap()

        dl.append(pms[0].t1.E)
        for v, pm in zip(XLABS, pms):
            trace[v].append(str(pm.t1))

        if pms[0].t1.E < mdl:
            mdl = float(pms[0].t1.E)
            best = slim_copy([pm.t1 for pm in pms])
            best_step = step

        if step % print_every == 0:
            print(f"[{step_name}] {step}/{nsteps} done in {time.time() - start:.1f}s, best mdl so far: {mdl:.4f}")
            print('  best:', ' | '.join(str(m) for m in best))
        if step % save_every == 0 or step == nsteps:
            pd.Series(dl, name='E').to_csv(dl_path, index_label='step')
            pd.DataFrame(trace).to_csv(trace_path, index_label='step')
            with open(best_path, 'wb') as f:
                pickle.dump({**dict(zip(XLABS, best)), 'mdl': mdl}, f)
            save_json(json_path, best, stage, x_, t_, step=best_step, **json_extra)
    print(f'Total time {step_name}: {time.time() - start:.1f} s')
    return best, mdl


# ----------------------------------------------------------------------------------------
# True model on the step-1 part of the trajectory: fit from the default start and from the data-generating
# parameters (the fit is a local optimisation), keep the better one
# ----------------------------------------------------------------------------------------
use_step1 = nsteps_1 > 0
if use_step1:
    fits1 = {'default start': fit_true(x_red, t_red, dx_red), 'generating start': fit_true(x_red, t_red, dx_red, cfg['p0']),
             'direct generating start': fit_true(x_red, t_red, dx_red, direct=cfg['p0'])}
    for label, tr in fits1.items():
        print(f'True model on the step-1 part, {label}: E = {tr[0].E:.4f}')
    true1 = min(fits1.values(), key=lambda tr: tr[0].E)
else:
    print('No step 1: the search runs on the full trajectory only')

# ----------------------------------------------------------------------------------------
# True model on the full trajectory: fit starting from the step-1 fit, or from the data-generating parameters;
# keep the better one, save
# ----------------------------------------------------------------------------------------
fits_full = {'generating start': fit_true(x, t, dx, cfg['p0']), 'direct generating start': fit_true(x, t, dx, direct=cfg['p0'])}
if use_step1:
    fits_full['from step-1 fit'] = fit_true(x, t, dx, warm=true1)
else:
    fits_full['default start'] = fit_true(x, t, dx)
for label, tr in fits_full.items():
    print(f'True model on the full trajectory, {label}: E = {tr[0].E:.4f}')
true_trees = min(fits_full.values(), key=lambda tr: tr[0].E)
true_x = true_trees[0]

print('True model:', *true_trees, sep=' | ')
print('True energy on the full trajectory:', true_x.E)
print('Fitted params:', [tr.par_values for tr in true_trees])

with open(f'{prefix}_true.pkl', 'wb') as f:
    pickle.dump({**dict(zip(XLABS, true_trees)), 'E': true_x.E, 'E_step1': true1[0].E if use_step1 else None}, f)
save_json(f'{prefix}_true.json', true_trees, 'true', x, t, **({'E_step1': true1[0].E} if use_step1 else {}))

if use_step1:
    # ----------------------------------------------------------------------------------------
    # STEP 1: coupled parallel-tempering search on the short trajectory
    # ----------------------------------------------------------------------------------------
    pms = new_search(x_red, t_red, dx_red)
    print(f'\n=== STEP 1: T = {T_search:g} ({n} points), {nsteps_1} steps ===')
    print('Energy after coupling:', pms[0].t1.E)
    print('Initial models:', *[pm.t1 for pm in pms], sep=' | ')

    models1, mdl1 = run_search(pms, nsteps_1, 'step 1', f'{prefix}_dl_step1.csv', f'{prefix}_trace_step1.csv',
                               f'{prefix}_best_step1.pkl', f'{prefix}_best_step1.json', 'step1', x_red, t_red)
    print(f'Step 1 best (E = {mdl1:.4f} on the step-1 data):', *models1, sep=' | ')

    # ----------------------------------------------------------------------------------------
    # STEP 2: new search on the full trajectory, started from the best model of step 1
    # ----------------------------------------------------------------------------------------
    del pms
    gc.collect()                              # free the step-1 fit caches

    pms = new_search(x, t, dx)                # couple first, then grow the models

    # put the best model of step 1 in every temperature
    best1 = [str(m) for m in models1]
    for T in pms[0].Ts:
        for pm, formula in zip(pms, best1):
            tree = pm.trees[T]
            tlist, _, _ = tree._Tree__parse_recursive(formula, vpreturn=True)
            tree._Tree__grow_tree(tree.root, tlist[0], tlist[1])

    # fit it on the full data starting from the step-1 fit (stored in the shared fit cache)
    warm_fit(pms[0].t1, models1)

    # every temperature picks up the cached fit
    for T in pms[0].Ts:
        pms[0].trees[T].get_sse(fit=True)
        pms[0].trees[T].get_bic(reset=True)
        pms[0].trees[T].get_energy(reset=True)

else:
    pms = new_search(x, t, dx)            # no step 1: couple first, then the search starts from its initial models

print(f'\n=== STEP 2: full trajectory ({len(x)} points), {nsteps_2} steps ===')
print('Energy of the initial model on the full data:', pms[0].t1.E, ' (true model:', true_x.E, ')')
print('Initial models:', *[pm.t1 for pm in pms], sep=' | ')

best, mdl = run_search(pms, nsteps_2, 'step 2', f'{prefix}_dl_step2.csv', f'{prefix}_trace_step2.csv',
                       f'{prefix}_best.pkl', f'{prefix}_best.json', 'step2', x, t, E_true=true_x.E)

print('\nBest model found for the full trajectory (E = %.4f, true model E = %.4f):' % (mdl, true_x.E))
for v, m in zip(XLABS, best):
    print(f' {v}:', m)
print('Outputs:', *map(os.path.basename, OUT_FILES), sep='\n  ')
