#!/usr/bin/env python
"""Two-step I-BMS search on a stored Lorenz dataset (same method as Examples/Example_Lorentz_system.ipynb).

  step 1: coupled (x, y, z) parallel-tempering search on a short part of the trajectory (T_search time units),
          where the search is reliable.
  step 2: a new search on the full trajectory, started from the best model of step 1: that model is placed in every
          temperature and fitted on the full data starting from its step-1 fit (a fit from scratch can fail on long
          trajectories), then the parallel-tempering search continues.

The true Lorenz model is fitted on both parts of the trajectory. Everything is saved under ``paper/results/`` prefixed
with the experiment identifier:

    <experiment>_true.pkl          true model fitted on the FULL trajectory (Tree objects x, y, z, energy E)
                                   and its energy on the step-1 part (E_step1)
    <experiment>_dl_step1.csv      energy (description length) of the T=1 chain at every step of step 1
    <experiment>_dl_step2.csv      same for step 2 (energies of the two steps are on different data: not comparable)
    <experiment>_trace_step1.csv   T=1 chain model at every step of step 1, as strings (x, y, z)
    <experiment>_trace_step2.csv   same for step 2
    <experiment>_best_step1.pkl    best model of step 1 (Tree objects x, y, z, energy mdl on the step-1 data)
    <experiment>_best.pkl          best model of step 2 = best model for the FULL trajectory (x, y, z, mdl)

and, next to the pickles, version/platform independent JSON files for the true model and the two best models
(<experiment>_true.json, <experiment>_best_step1.json, <experiment>_best.json) with the equations as strings, the fitted
parameters, the initial state x0, the energies (E = EB + EP, BIC), the SSE of each equation, the data window used and the
settings of the run. The JSON files are rewritten at every checkpoint.

Edit the configuration below, or pass it on the command line:

    python paper/run_mcmc_lorentz.py [dataset] [experiment] [nsteps_step1] [nsteps_step2]

To reuse a best model:  m = pickle.load(open(...)); m['x'], m['y'], m['z'] are already coupled.
A run refuses to start if its experiment already has outputs, unless OVERWRITE = True below.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import gc
import sys
import json
import time
import pickle
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ----------------------------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------------------------
dataset = 'lorentz_SNR_40_0.csv'          # file in paper/ (or an absolute path)
experiment = 'Lorentz_SNR_40_run_1'       # identifier used in every output file name
T_search = 2.0                            # length (time units) of the trajectory used in step 1
nsteps_1 = 3000                           # MCMC steps of step 1 (short trajectory)
nsteps_2 = 2000                           # MCMC steps of step 2 (full trajectory)
print_every = 50                          # progress message
save_every = 500                          # checkpoint outputs every this many steps
OVERWRITE = False                         # refuse to run if this experiment already has outputs

if len(sys.argv) > 1:
    dataset = sys.argv[1]
if len(sys.argv) > 2:
    experiment = sys.argv[2]
if len(sys.argv) > 3:
    nsteps_1 = int(sys.argv[3])
if len(sys.argv) > 4:
    nsteps_2 = int(sys.argv[4])

# ----------------------------------------------------------------------------------------
# Paths and imports of the I-BMS code
# ----------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, os.pardir))
SRC = os.path.join(ROOT, 'I-BMS')
RESULTS_DIR = os.path.join(HERE, 'results')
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
XLABS = ['x', 'y', 'z']
data = pd.read_csv(data_path, index_col=0)
x = data[XLABS]
t = pd.Series(data['t'])
print(f'dataset: {data_path}  ({len(data)} points, t in [{t.iloc[0]:g}, {t.iloc[-1]:g}])')

dt = t.to_numpy()[1] - t.to_numpy()[0]
window_length = 21   # must be odd and <= len(t)
polyorder = 3

x_hat = {c: savgol_filter(x[c], window_length, polyorder, deriv=0, delta=dt, mode='interp') for c in XLABS}
x_dot = {c: savgol_filter(x[c], window_length, polyorder, deriv=1, delta=dt, mode='interp') for c in XLABS}
dx = [pd.DataFrame(x_hat), pd.DataFrame(x_dot)]

# Step-1 part of the trajectory: the first T_search time units
n = int(round(T_search / dt))
x_red = x.iloc[:n]
t_red = t.iloc[:n]
dx_red = [pd.DataFrame(x_hat).iloc[:n], pd.DataFrame(x_dot).iloc[:n]]
print(f'step 1: first {n} points (T = {T_search:g});  step 2: all {len(x)} points')

# ----------------------------------------------------------------------------------------
# Prior, operators and temperature ladder
# ----------------------------------------------------------------------------------------
n_params = 6
prior_file = "final_prior_param_sq.named_equations.nv3.np6.maxs50.2021-12-14 09:51:44.438445.dat"
prior_par = read_prior_par(os.path.join(SRC, 'Prior', prior_file))

for op in ['abs', 'tan', 'sinh', 'cosh', 'tanh']:
    del prior_par[f'Nopi_{op}']
    del prior_par[f'Nopi2_{op}']

OPS = {
    "sin": 1, "cos": 1, "exp": 1, "pow2": 1, "pow3": 1, "-": 1,
    "+": 2, "*": 2, "/": 2, "**": 2,
}

Ts = sorted(set(
    np.geomspace(1, 10, 60).tolist()[:-1]
    + np.geomspace(10, 100, 10).tolist()[:-1]
))
assert Ts[0] == 1.0 and len(Ts) <= 100
print(len(Ts), 'temperatures')

# Settings written into every JSON file, so that each file is self-contained
settings = {
    'ops': OPS, 'prior_file': prior_file, 'n_params': n_params,
    'smoothing': {'savgol_window': window_length, 'savgol_polyorder': polyorder},
    'dt': float(dt), 'T_search': T_search, 'nsteps_step1': nsteps_1, 'nsteps_step2': nsteps_2,
    'temperatures': {'n': len(Ts), 'min': Ts[0], 'max': Ts[-1]},
    'energy': 'E = EB + EP; EB = BIC/2 summed over the three equations (k = 2 + number of parameters of each equation, '
              'n = number of data points); EP = prior on the operator counts',
    'integrator': 'fixed-step 4th-order Runge-Kutta, one step per sample interval of the data time grid, from x0',
}

# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def warm_fit(tx, models):
    """Fit the coupled system of tx starting from the fit of the previous (shorter) stage, and store it in the fit cache.
    The standard fit starts from the first data point and the derivative-based guess, and can fail on long trajectories."""
    n_eq = len(tx.couplings)
    ODE, pmap, pidx, _ = tx.build_vectorial_ODE()
    obs, tt = tx.x['d0'].iloc[:, :n_eq].to_numpy(float), tx.t['d0'].to_numpy(float)
    sse = lambda th: np.nan_to_num(np.sum((obs - tx.rk4(ODE, tt, th[:n_eq], th[n_eq:])) ** 2), nan=1e12, posinf=1e12)
    start = np.r_[models[0].x0_values['d0'], [models[e].par_values['d0'][p] for e in range(n_eq) for p in pmap[e]]]
    th = mcmc_ode._fit_x0_and_params(sse, start).x
    key = tuple(str(m) for m in tx.couplings)
    tx.fit_x0[key] = {'d0': th[:n_eq]}
    tx.fit_par[key] = {'d0': [{**{p: 1.0 for p in m.parameters}, **{nm: th[n_eq + i] for nm, i in zip(pmap[e], pidx[e])}}
                              for e, m in enumerate(tx.couplings)]}


def slim_copy(trees):
    """Deepcopy the three coupled trees WITHOUT the fit caches.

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
    """Write a version/platform independent description of the coupled model (x, y, z trees) to a JSON file:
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


# ----------------------------------------------------------------------------------------
# True model on the step-1 part of the trajectory: build, fit
# ----------------------------------------------------------------------------------------
# Build each tree with its default structure, couple them, THEN grow each into its target
# formula (build_from_string would reset the couplings).
true1_x = Tree(ops=OPS, variables=XLABS, parameters=["a%d" % i for i in range(n_params)],
               x=x_red, t=t_red, dx=dx_red, prior_par=prior_par)
true1_y = Tree(ops=OPS, variables=XLABS, parameters=["b%d" % i for i in range(n_params)],
               x=x_red, t=t_red, dx=dx_red, prior_par=prior_par)
true1_z = Tree(ops=OPS, variables=XLABS, parameters=["c%d" % i for i in range(n_params)],
               x=x_red, t=t_red, dx=dx_red, prior_par=prior_par)
couplings = [true1_x, true1_y, true1_z]
true1_x.set_couplings(couplings)
for tree, formula in zip(couplings, [
    '(_a0_ * (y - x))',
    '((x * (_b0_ - z)) - y)',
    '((x * y) - (_c0_ * z))',
]):
    tlist, _, _ = tree._Tree__parse_recursive(formula, vpreturn=True)
    tree._Tree__grow_tree(tree.root, tlist[0], tlist[1])

true1_x.get_sse(fit=True)
true1_x.get_bic(reset=True)
true1_x.get_energy(reset=True)
print(f'True model on the step-1 part: E = {true1_x.E:.4f}')

# ----------------------------------------------------------------------------------------
# True model on the full trajectory: build, fit starting from the fit on the step-1 part, save
# ----------------------------------------------------------------------------------------
true_x = Tree(ops=OPS, variables=XLABS, parameters=["a%d" % i for i in range(n_params)],
              x=x, t=t, dx=dx, prior_par=prior_par)
true_y = Tree(ops=OPS, variables=XLABS, parameters=["b%d" % i for i in range(n_params)],
              x=x, t=t, dx=dx, prior_par=prior_par)
true_z = Tree(ops=OPS, variables=XLABS, parameters=["c%d" % i for i in range(n_params)],
              x=x, t=t, dx=dx, prior_par=prior_par)
couplings = [true_x, true_y, true_z]
true_x.set_couplings(couplings)
for tree, formula in zip(couplings, [
    '(_a0_ * (y - x))',
    '((x * (_b0_ - z)) - y)',
    '((x * y) - (_c0_ * z))',
]):
    tlist, _, _ = tree._Tree__parse_recursive(formula, vpreturn=True)
    tree._Tree__grow_tree(tree.root, tlist[0], tlist[1])

warm_fit(true_x, [true1_x, true1_y, true1_z])      # fit from the step-1-part fit (a fit from scratch can fail)
true_x.get_sse(fit=True)
true_x.get_bic(reset=True)
true_x.get_energy(reset=True)

print('True model:', true_x, '|', true_y, '|', true_z)
print('True energy on the full trajectory:', true_x.E)
print('Fitted params (sigma=10, rho=28, beta=8/3):', true_x.par_values, true_y.par_values, true_z.par_values)

with open(f'{prefix}_true.pkl', 'wb') as f:
    pickle.dump({'x': true_x, 'y': true_y, 'z': true_z, 'E': true_x.E, 'E_step1': true1_x.E}, f)
save_json(f'{prefix}_true.json', [true_x, true_y, true_z], 'true', x, t, E_step1=true1_x.E)

# ----------------------------------------------------------------------------------------
# STEP 1: coupled (x, y, z) parallel-tempering search on the short trajectory
# ----------------------------------------------------------------------------------------
pms_x = Parallel(
    ops=OPS, Ts=Ts, variables=XLABS,
    parameters=["a%d" % i for i in range(n_params)],
    x=x_red, t=t_red, dx=dx_red, prior_par=prior_par,
)
pms_y = Parallel(
    ops=OPS, Ts=Ts, variables=XLABS,
    parameters=["b%d" % i for i in range(n_params)],
    x=x_red, t=t_red, dx=dx_red, prior_par=prior_par,
)
pms_z = Parallel(
    ops=OPS, Ts=Ts, variables=XLABS,
    parameters=["c%d" % i for i in range(n_params)],
    x=x_red, t=t_red, dx=dx_red, prior_par=prior_par,
)

couplings = [pms_x, pms_y, pms_z]
pms_x.set_couplings(couplings)
print(f'\n=== STEP 1: T = {T_search:g} ({n} points), {nsteps_1} steps ===')
print('Energy after coupling:', pms_x.t1.E)
print('Initial models:', pms_x.t1, '|', pms_y.t1, '|', pms_z.t1)

mdl = float(pms_x.t1.E)
best = slim_copy((pms_x.t1, pms_y.t1, pms_z.t1))
best_step = 0
dl = []
trace = {'x': [], 'y': [], 'z': []}   # T=1 chain models as strings, one row per step

start = time.time()
for step in range(1, nsteps_1 + 1):
    pms_x.mcmc_step(verbose=False)
    pms_y.mcmc_step(verbose=False)
    pms_z.mcmc_step(verbose=False)
    for _ in range(len(Ts)):      # full sweep of swap attempts
        pms_x.tree_swap()

    dl.append(pms_x.t1.E)
    trace['x'].append(str(pms_x.t1))
    trace['y'].append(str(pms_y.t1))
    trace['z'].append(str(pms_z.t1))

    if pms_x.t1.E < mdl:
        mdl = float(pms_x.t1.E)
        best = slim_copy((pms_x.t1, pms_y.t1, pms_z.t1))
        best_step = step

    if step % print_every == 0:
        print(f"[step 1] {step}/{nsteps_1} done in {time.time() - start:.1f}s, best mdl so far: {mdl:.4f}")
        print('  best:', best[0], '|', best[1], '|', best[2])
    if step % save_every == 0 or step == nsteps_1:
        pd.Series(dl, name='E').to_csv(f'{prefix}_dl_step1.csv', index_label='step')
        pd.DataFrame(trace).to_csv(f'{prefix}_trace_step1.csv', index_label='step')
        with open(f'{prefix}_best_step1.pkl', 'wb') as f:
            pickle.dump({'x': best[0], 'y': best[1], 'z': best[2], 'mdl': mdl}, f)
        save_json(f'{prefix}_best_step1.json', best, 'step1', x_red, t_red, step=best_step)

model_x, model_y, model_z = best          # best model of step 1
print(f'Step 1 best (E = {mdl:.4f} on the step-1 data):', model_x, '|', model_y, '|', model_z)

# ----------------------------------------------------------------------------------------
# STEP 2: new search on the full trajectory, started from the best model of step 1
# ----------------------------------------------------------------------------------------
del pms_x, pms_y, pms_z
gc.collect()                              # free the step-1 fit caches

pms_x = Parallel(
    ops=OPS, Ts=Ts, variables=XLABS,
    parameters=["a%d" % i for i in range(n_params)],
    x=x, t=t, dx=dx, prior_par=prior_par,
)
pms_y = Parallel(
    ops=OPS, Ts=Ts, variables=XLABS,
    parameters=["b%d" % i for i in range(n_params)],
    x=x, t=t, dx=dx, prior_par=prior_par,
)
pms_z = Parallel(
    ops=OPS, Ts=Ts, variables=XLABS,
    parameters=["c%d" % i for i in range(n_params)],
    x=x, t=t, dx=dx, prior_par=prior_par,
)

couplings = [pms_x, pms_y, pms_z]
pms_x.set_couplings(couplings)          # couple first, then grow the models

# put the best model of step 1 in every temperature
best1 = [str(model_x), str(model_y), str(model_z)]
for T in pms_x.Ts:
    for pms, formula in zip(couplings, best1):
        tree = pms.trees[T]
        tlist, _, _ = tree._Tree__parse_recursive(formula, vpreturn=True)
        tree._Tree__grow_tree(tree.root, tlist[0], tlist[1])

# fit it on the full data starting from the step-1 fit (stored in the shared fit cache)
warm_fit(pms_x.t1, [model_x, model_y, model_z])

# every temperature picks up the cached fit
for T in pms_x.Ts:
    pms_x.trees[T].get_sse(fit=True)
    pms_x.trees[T].get_bic(reset=True)
    pms_x.trees[T].get_energy(reset=True)

print(f'\n=== STEP 2: full trajectory ({len(x)} points), {nsteps_2} steps ===')
print('Energy of the step-1 best model on the full data:', pms_x.t1.E, ' (true model:', true_x.E, ')')
print('Initial models:', pms_x.t1, '|', pms_y.t1, '|', pms_z.t1)

mdl = float(pms_x.t1.E)
best = slim_copy((pms_x.t1, pms_y.t1, pms_z.t1))
best_step = 0
dl = []
trace = {'x': [], 'y': [], 'z': []}

start = time.time()
for step in range(1, nsteps_2 + 1):
    pms_x.mcmc_step(verbose=False)
    pms_y.mcmc_step(verbose=False)
    pms_z.mcmc_step(verbose=False)
    for _ in range(len(Ts)):      # full sweep of swap attempts
        pms_x.tree_swap()

    dl.append(pms_x.t1.E)
    trace['x'].append(str(pms_x.t1))
    trace['y'].append(str(pms_y.t1))
    trace['z'].append(str(pms_z.t1))

    if pms_x.t1.E < mdl:
        mdl = float(pms_x.t1.E)
        best = slim_copy((pms_x.t1, pms_y.t1, pms_z.t1))
        best_step = step

    if step % print_every == 0:
        print(f"[step 2] {step}/{nsteps_2} done in {time.time() - start:.1f}s, best mdl so far: {mdl:.4f}")
        print('  best:', best[0], '|', best[1], '|', best[2])
    if step % save_every == 0 or step == nsteps_2:
        pd.Series(dl, name='E').to_csv(f'{prefix}_dl_step2.csv', index_label='step')
        pd.DataFrame(trace).to_csv(f'{prefix}_trace_step2.csv', index_label='step')
        with open(f'{prefix}_best.pkl', 'wb') as f:
            pickle.dump({'x': best[0], 'y': best[1], 'z': best[2], 'mdl': mdl}, f)
        save_json(f'{prefix}_best.json', best, 'step2', x, t, step=best_step, E_true=true_x.E)

print('Total time step 2: %.1f s' % (time.time() - start))
print('\nBest model found for the full trajectory (E = %.4f, true model E = %.4f):' % (mdl, true_x.E))
print(' x:', best[0])
print(' y:', best[1])
print(' z:', best[2])
print('Outputs:', *map(os.path.basename, OUT_FILES), sep='\n  ')
