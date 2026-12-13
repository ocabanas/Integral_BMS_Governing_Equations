#!/usr/bin/env python
"""Exhaustive search over linear-in-terms Lorenz models, scored by the I-BMS energy (DL).

Every equation (dx/dt, dy/dt, dz/dt) is  a0 + a1*t1 + a2*t2 + ...  with up to NMAX terms taken
from TERMS (x, y, z and all degree-2 monomials). All combinations (x-eq, y-eq, z-eq) are fitted
with the same integral fit as the MCMC (``Tree.get_sse``) and the lowest-energy combo is reported.

    python scripts/exhaustive_search.py [dataset] [experiment] [nmax] [workers]

Design notes (why this is not a plain Pool-per-combo loop):
  - Memory: the 'fast' ODE backend compiles its kernel once, so evaluating a combo leaves nothing
    behind (RSS stays flat). No need for a fresh process per combo.
  - Persistent forked workers inherit the loaded data; combos are generated lazily from an integer
    index (never materialised) and handed out in chunks; each worker returns only its chunk's best few,
    so the parent keeps a small running top-K.
  - Each combo is evaluated with random.seed(index), so its energy does not depend on which worker or
    run evaluated it (Tree picks a random starting parameter, which otherwise changes the fit).
  - Progress is checkpointed; re-running the same command resumes. Ctrl-C saves and stops.

Outputs in scripts/results/:  <experiment>_exh_top.csv (top-K), <experiment>_exh_best.pkl (best
model as coupled Tree objects), <experiment>_exh_progress.pkl (checkpoint).

CAVEAT: the integral fit of a chaotic system is unreliable once an equation has several free
parameters (the true Lorenz equations written in this linear form reach E ~ 16000, not the ~ -8500 of
the 1-parameter true model). Treat the ranking as "best under this fit", not as a guaranteed recovery.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import sys
import time
import pickle
import signal
import heapq
import itertools
import multiprocessing as mp
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

# ----------------------------------------------------------------------------------------
# Run configuration
# ----------------------------------------------------------------------------------------
dataset = 'lorentz_SNR_40_0.csv'          # file in scripts/ (or an absolute path)
experiment = 'Lorentz_SNR_40'             # identifier; outputs are <experiment>_exh_top.csv etc.
NMAX = 3                                  # max number of terms per equation (3 is the minimum containing the true model)
N_WORKERS = 5
TOP_K = 20                                # best combos kept and saved
CHUNK = 40                                # combos per task (~15 s of work)
PRINT_EVERY = 60                          # seconds between progress messages
SAVE_EVERY = 300                          # seconds between checkpoints
TERMS = ['x', '(pow2(x))',
         'y', '(pow2(y))',
         'z', '(pow2(z))',
         '(x * y)', '(x * z)', '(y * z)']

if len(sys.argv) > 1:
    dataset = sys.argv[1]
if len(sys.argv) > 2:
    experiment = sys.argv[2]
if len(sys.argv) > 3:
    NMAX = int(sys.argv[3])
if len(sys.argv) > 4:
    N_WORKERS = int(sys.argv[4])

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
from mcmc_ode import *          # Tree, seed (python's random.seed), ...
from fit_prior import read_prior_par

data_path = dataset if os.path.isabs(dataset) else os.path.join(DATASETS_DIR, dataset)
prefix = os.path.join(RESULTS_DIR, experiment + '_exh')
os.makedirs(RESULTS_DIR, exist_ok=True)

# ----------------------------------------------------------------------------------------
# Data, derivatives, prior, operators (as in run_mcmc_lorentz.py)
# ----------------------------------------------------------------------------------------
XLABS = ['x', 'y', 'z']
n_params = 8
data = pd.read_csv(data_path, index_col=0)
x = data[XLABS]
t = pd.Series(data['t'])
dt = t.to_numpy()[1] - t.to_numpy()[0]
dx = [pd.DataFrame({c: savgol_filter(x[c], 21, 3, deriv=d, delta=dt, mode='interp') for c in XLABS})
      for d in (0, 1)]

prior_file = "final_prior_param_sq.named_equations.nv3.np6.maxs50.2021-12-14 09:51:44.438445.dat"
prior_par = read_prior_par(os.path.join(SRC, 'Prior', prior_file))
for op in ['abs', 'tan', 'sinh', 'cosh', 'tanh']:
    del prior_par[f'Nopi_{op}']
    del prior_par[f'Nopi2_{op}']
OPS = {"sin": 1, "cos": 1, "exp": 1, "pow2": 1, "pow3": 1, "-": 1,
       "+": 2, "*": 2, "/": 2, "**": 2}
assert NMAX + 1 <= n_params

# ----------------------------------------------------------------------------------------
# Model space: all  a0 + a1*t1 + ... + an*tn  with 0..NMAX terms, one list per equation.
# Parameters are named a*/b*/c* per equation so the three equations do not share parameters.
# ----------------------------------------------------------------------------------------
base_models = ['_a0_']
for n in range(1, NMAX + 1):
    for vs in itertools.combinations(TERMS, n):
        e = '(_a0_ + (_a1_ * %s))' % vs[0]
        for i, v in enumerate(vs[1:]):
            e = '(%s + (_a%d_ * %s))' % (e, i + 2, v)
        base_models.append(e)
MODELS = [[m.replace('_a', '_' + p) for m in base_models] for p in 'abc']
M = len(base_models)
TOTAL = M ** 3
N_CHUNKS = -(-TOTAL // CHUNK)


def evaluate(idx):
    """Fit combo number `idx`; return (energy, [tree_x, tree_y, tree_z])."""
    i, rest = divmod(idx, M * M)
    j, k = divmod(rest, M)
    strs = (MODELS[0][i], MODELS[1][j], MODELS[2][k])
    seed(idx)    # Tree() draws a random starting parameter: fix it so the energy is reproducible
    trees = [Tree(ops=OPS, variables=XLABS, parameters=["%s%d" % (p, q) for q in range(n_params)],
                  x=x, t=t, dx=dx, prior_par=prior_par) for p in 'abc']
    trees[0].set_couplings(trees)
    for tree, formula in zip(trees, strs):
        tlist, _, _ = tree._Tree__parse_recursive(formula, vpreturn=True)
        tree._Tree__grow_tree(tree.root, tlist[0], tlist[1])
    trees[0].get_sse(fit=True)
    trees[0].get_bic(reset=True)
    trees[0].get_energy(reset=True)
    return float(trees[0].E), trees


def eval_chunk(c):
    """Worker task: evaluate combos [c*CHUNK, (c+1)*CHUNK) and return only the best TOP_K."""
    out = []
    for idx in range(c * CHUNK, min((c + 1) * CHUNK, TOTAL)):
        try:
            E, _ = evaluate(idx)
        except Exception:
            E = np.inf
        out.append((E if np.isfinite(E) else np.inf, idx))
    return heapq.nsmallest(TOP_K, out)


def describe(idx):
    i, rest = divmod(idx, M * M)
    j, k = divmod(rest, M)
    return MODELS[0][i], MODELS[1][j], MODELS[2][k]


def save_top(top):
    rows = [{'rank': r + 1, 'E': E, 'index': idx, **dict(zip('xyz', describe(idx)))}
            for r, (E, idx) in enumerate(top)]
    pd.DataFrame(rows).to_csv(prefix + '_top.csv', index=False)


def main():
    signature = dict(dataset=os.path.abspath(data_path), nmax=NMAX, terms=TERMS, chunk=CHUNK, n_models=M)
    top, start_chunk = [], 0
    if os.path.exists(prefix + '_progress.pkl'):
        with open(prefix + '_progress.pkl', 'rb') as f:
            prog = pickle.load(f)
        if prog['signature'] != signature:
            sys.exit(f'{prefix}_progress.pkl belongs to a different configuration; delete it or change experiment.')
        top, start_chunk = prog['top'], prog['next_chunk']
        print(f'Resuming at chunk {start_chunk}/{N_CHUNKS}')

    print(f'dataset: {data_path}  ({len(data)} points)')
    print(f'{M} models per equation (nmax={NMAX}) -> {TOTAL:,} combos, {N_CHUNKS:,} chunks, {N_WORKERS} workers')

    def checkpoint(next_chunk):
        with open(prefix + '_progress.pkl', 'wb') as f:
            pickle.dump({'signature': signature, 'top': top, 'next_chunk': next_chunk}, f)
        save_top(top)

    if start_chunk < N_CHUNKS:
        evaluate(0)    # warm-up in the parent so the forked workers inherit the compiled kernels
        ctx = mp.get_context('fork')
        t0 = t_print = t_save = time.time()
        done0 = start_chunk
        next_chunk = start_chunk
        pool = ctx.Pool(N_WORKERS, initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN))
        try:
            for c, chunk_top in zip(range(start_chunk, N_CHUNKS),
                                    pool.imap(eval_chunk, range(start_chunk, N_CHUNKS))):
                best_before = top[0][0] if top else np.inf
                top = heapq.nsmallest(TOP_K, top + chunk_top)
                next_chunk = c + 1
                if top[0][0] < best_before:
                    print(f'Better combo  E={top[0][0]:.4f}  {describe(top[0][1])}', flush=True)
                now = time.time()
                if now - t_print > PRINT_EVERY:
                    t_print = now
                    rate = (next_chunk - done0) / (now - t0)          # chunks per second
                    eta_h = (N_CHUNKS - next_chunk) / rate / 3600
                    print(f'{next_chunk * CHUNK:,}/{TOTAL:,} combos ({100 * next_chunk / N_CHUNKS:.1f}%)  '
                          f'{rate * CHUNK:.1f} combos/s  ETA {eta_h:.1f} h  best E={top[0][0]:.4f}', flush=True)
                if now - t_save > SAVE_EVERY:
                    t_save = now
                    checkpoint(next_chunk)
            pool.close()
            pool.join()
        except KeyboardInterrupt:
            pool.terminate()
            checkpoint(next_chunk)
            sys.exit(f'Interrupted at chunk {next_chunk}/{N_CHUNKS}; progress saved. Re-run to resume.')
        checkpoint(next_chunk)

    # --- Report and save the best model ---
    print(f'\nTop {min(5, len(top))} combos (lowest DL):')
    for r, (E, idx) in enumerate(top[:5]):
        print(f' {r + 1}. E={E:.4f}  x: {describe(idx)[0]}\n               y: {describe(idx)[1]}\n               z: {describe(idx)[2]}')
    E_best, idx_best = top[0]
    E_chk, trees = evaluate(idx_best)
    print(f'\nBest combo re-evaluated: E={E_chk:.4f} (search: {E_best:.4f})')
    with open(prefix + '_best.pkl', 'wb') as f:
        pickle.dump({'x': trees[0], 'y': trees[1], 'z': trees[2], 'mdl': E_chk}, f)
    print('Saved:', *(os.path.basename(prefix + s) for s in ('_top.csv', '_best.pkl', '_progress.pkl')), sep='\n  ')


if __name__ == '__main__':
    main()
