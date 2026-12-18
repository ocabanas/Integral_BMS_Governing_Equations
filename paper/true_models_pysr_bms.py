#!/usr/bin/env python
"""True Strogatz models scored the way PySR and BMS smooth score their own models (SNR 20).

Both baselines were fitted on derivatives estimated from the data: the states smoothed and differentiated with
pynumdiff polydiff [2, 41, 41] (pynumdiff 0.2.4 reproduces the data stored in the BMS-smooth pickles exactly). The
true model of each system is fitted on that same data (smoothed states as inputs, as the baselines; the old
True_models_PYSR_BMS.ipynb used the raw states), so its numbers can be compared with the models the baselines found:

  BMS smooth   description length E = EB + EP of the true model (old machine scientist, IntegralBMS/
               rguimera-machine-scientist), one tree per variable as in ms_LV_v1_fit.py. Parameters: the tree's own
               fit, refined by least squares from the data-generating values (the lower SSE is kept).
               Learnable: the best BMS-smooth model (sum over x and y) is not more plausible than the true model,
               dDL = E_best - E_true >= 0.
  PySR         loss = MSE (PySR's default loss) of the true model with its constants fitted by least squares, and its
               complexity (one per operator, variable and constant, PySR's default). The true model is written in
               PySR's operators (+ - * / square cube exp sin cos) in its most compact form, with the constants that
               are 1 in the generating equation left out (PySR has no tan: sh_flow's cos(x)/tan(y) is written
               cos(x)*cos(y)/sin(y)). Learnable: the true model lies strictly below PySR's Pareto front, i.e. its
               loss is lower than that of every front equation with the same or lower complexity; the system is
               learnable if both equations are.

Output: results_strogatz/<system>_SNR_20_0_TRUE_PYSR_BMS.json, one per system.

Usage (from anywhere):  .venv/bin/python paper/true_models_pysr_bms.py [system ...]      (default: all 7)
"""
import ast
import json
import os
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
import sympy
from scipy.optimize import least_squares

warnings.filterwarnings('ignore')
PAPER = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(PAPER, 'results_strogatz')
MS = os.path.abspath(os.path.join(PAPER, '..', '..', 'IntegralBMS', 'rguimera-machine-scientist'))
PRIOR = os.path.join(MS, 'Prior', 'final_prior_param_sq.named_equations.nv2.np8.2016-09-09 18:49:42.800618.dat')
SNR = 20
POLYDIFF = [2, 41, 41]

sys.path[:0] = [MS, os.path.join(MS, 'Prior')]
import mcmc                                   # noqa: E402  old machine scientist (BMS smooth)
from fit_prior import read_prior_par          # noqa: E402
import pynumdiff.linear_model as pnd_lm       # noqa: E402  pynumdiff 0.2.4 (linear_model.polydiff)

# ----------------------------------------------------------------------------------------
# True models.  bms: machine-scientist tree strings (as in run_mcmc_strogatz.py; parameters _a<i>_).
#               pysr: Python expressions in PySR's operators; parameters a0, a1, ...
#               p0: data-generating values of the parameters (start of the least-squares fit), in the order
#                   _a0_, _a1_, ... (bms) and a0, a1, ... (pysr)
# ----------------------------------------------------------------------------------------
TRUE = {
    'bact_res': {   # x' = 20 - x - xy/(1+0.5x^2),  y' = 10 - xy/(1+0.5x^2)
        'x': dict(bms='(_a0_ + ((-1 * x) + (((-1 * x) * y) / (1 + (_a1_ * pow2(x))))))', bms_p0=[20., 0.5],
                  pysr='a0 - x - x*y/(1 + a1*square(x))', pysr_p0=[20., 0.5]),
        'y': dict(bms='(_a0_ + (((-1 * x) * y) / (1 + (_a1_ * pow2(x)))))', bms_p0=[10., 0.5],
                  pysr='a0 - x*y/(1 + a1*square(x))', pysr_p0=[10., 0.5])},
    'bar_mag': {    # x' = 0.5 sin(x-y) - sin(x),  y' = 0.5 sin(y-x) - sin(y)
        'x': dict(bms='((_a0_ * sin((x - y))) - sin(x))', bms_p0=[0.5],
                  pysr='a0*sin(x - y) - sin(x)', pysr_p0=[0.5]),
        'y': dict(bms='((_a0_ * sin((y - x))) - sin(y))', bms_p0=[0.5],
                  pysr='a0*sin(y - x) - sin(y)', pysr_p0=[0.5])},
    'glider': {     # x' = -0.05 x^2 - sin(y),  y' = x - cos(y)/x
        'x': dict(bms='((_a0_ * pow2(x)) - sin(y))', bms_p0=[-0.05],
                  pysr='a0*square(x) - sin(y)', pysr_p0=[-0.05]),
        'y': dict(bms='(x - (cos(y) / x))', bms_p0=[],
                  pysr='x - cos(y)/x', pysr_p0=[])},
    'lotka_volterra': {   # x' = x(3 - x - 2y),  y' = y(2 - x - y)
        'x': dict(bms='((_a0_ * x) + ((_a1_ * (x * y)) + (_a2_ * pow2(x))))', bms_p0=[3., -2., -1.],
                  pysr='x*(a0 - x - a1*y)', pysr_p0=[3., 2.]),
        'y': dict(bms='((_a0_ * y) + ((_a1_ * (x * y)) + (_a2_ * pow2(y))))', bms_p0=[2., -1., -1.],
                  pysr='y*(a0 - x - y)', pysr_p0=[2.])},
    'pred_prey': {  # x' = x(4 - x - y/(1+x)),  y' = y(x/(1+x) - 0.075 y)
        'x': dict(bms='(x * (_a0_ - (x + (y / (_a1_ + x)))))', bms_p0=[4., 1.],
                  pysr='x*(a0 - x - y/(a1 + x))', pysr_p0=[4., 1.]),
        'y': dict(bms='(y * ((x / (_a1_ + x)) - (_a0_ * y)))', bms_p0=[0.075, 1.],
                  pysr='y*(x/(a1 + x) - a0*y)', pysr_p0=[0.075, 1.])},
    'sh_flow': {    # x' = cos(x)/tan(y),  y' = sin(x)(cos^2(y) + 0.1 sin^2(y))
        'x': dict(bms='(cos(x) / tan(y))', bms_p0=[],
                  pysr='cos(x)*cos(y)/sin(y)', pysr_p0=[]),
        'y': dict(bms='(sin(x) * (pow2(cos(y)) + (_a0_ * pow2(sin(y)))))', bms_p0=[0.1],
                  pysr='sin(x)*(square(cos(y)) + a0*square(sin(y)))', pysr_p0=[0.1])},
    'vd_pol': {     # x' = 10(y + (x - x^3)/3),  y' = -x/10
        'x': dict(bms='(_a0_ * (y + (_a1_ * (x - pow3(x)))))', bms_p0=[10., 1. / 3.],
                  pysr='a0*(y + a1*(x - cube(x)))', pysr_p0=[10., 1. / 3.]),
        'y': dict(bms='(x * _a0_)', bms_p0=[-0.1],
                  pysr='a0*x', pysr_p0=[-0.1])},
}
SYSTEMS = list(TRUE)
VARS = ('x', 'y')

_NP = {'sin': np.sin, 'cos': np.cos, 'tan': np.tan, 'exp': np.exp, 'square': np.square,
       'cube': lambda a: a ** 3, 'pow2': np.square, 'pow3': lambda a: a ** 3}


# ----------------------------------------------------------------------------------------
# Data: smoothed states and derivatives, as ms_LV_v1_fit.py (BMS smooth) and PYSR_sampling.py
# ----------------------------------------------------------------------------------------
def training_data(system):
    data = pd.read_csv(os.path.join(PAPER, f'{system}_SNR_{SNR}_0.csv'))
    h = data.t.iloc[1] - data.t.iloc[0]
    x_hat, dxdt = pnd_lm.polydiff(data.x.to_numpy(), h, POLYDIFF, options=None)
    y_hat, dydt = pnd_lm.polydiff(data.y.to_numpy(), h, POLYDIFF, options=None)
    return pd.DataFrame({'x': x_hat, 'y': y_hat}), {'x': np.asarray(dxdt), 'y': np.asarray(dydt)}


class _Stub:
    def __init__(self, *a, **k):
        pass

    def __setstate__(self, state):
        self.__dict__.update(state)


class _NoPySR(pickle.Unpickler):
    """PySR pickles without PySR: we only read equations_."""
    def find_class(self, module, name):
        if module.split('.')[0] == 'pysr':
            return type(name, (_Stub,), {})
        return super().find_class(module, name)


def fit_least_squares(f, p0, target):
    """Parameters minimising sum((f(p) - target)^2) from p0; returns (params, sse)."""
    if len(p0) == 0:
        return [], float(np.sum((f([]) - target) ** 2))
    res = least_squares(lambda p: np.nan_to_num(f(p) - target, nan=1e6, posinf=1e6, neginf=-1e6),
                        np.asarray(p0, float), method='lm', max_nfev=20000)
    return [float(p) for p in res.x], float(np.sum((f(res.x) - target) ** 2))


# ----------------------------------------------------------------------------------------
# PySR
# ----------------------------------------------------------------------------------------
def pysr_complexity(expr):
    """PySR's default complexity: one per operator, variable and constant."""
    def count(node):
        if isinstance(node, ast.Expression):
            return count(node.body)
        if isinstance(node, ast.BinOp):
            return 1 + count(node.left) + count(node.right)
        if isinstance(node, ast.Call):
            return 1 + sum(count(a) for a in node.args)
        if isinstance(node, (ast.Name, ast.Constant)):
            return 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            return 1          # a negative constant
        raise ValueError(f'Unsupported node {ast.dump(node)} in {expr}')
    return count(ast.parse(expr, mode='eval'))


def pysr_eval(expr, params, X):
    env = {'__builtins__': {}, **_NP, 'x': X.x.to_numpy(), 'y': X.y.to_numpy(),
           **{f'a{i}': p for i, p in enumerate(params)}}
    with np.errstate(all='ignore'):
        return np.asarray(eval(expr, env), dtype=float) * np.ones(len(X))


def pysr_true(system, v, X, target):
    t = TRUE[system][v]
    params, sse = fit_least_squares(lambda p: pysr_eval(t['pysr'], p, X), t['pysr_p0'], target)
    loss = sse / len(target)
    complexity = pysr_complexity(t['pysr'])
    with open(os.path.join(RES, f'{system}_SNR_{SNR}_0_PYSR_{v}.pkl'), 'rb') as f:
        eqs = _NoPySR(f).load().equations_
    at_or_below = eqs[eqs.complexity <= complexity]
    front_loss = float(at_or_below.loss.min()) if len(at_or_below) else float('inf')
    ok = eqs.loss <= 1.5 * eqs.loss.min()            # PySR's 'best' model selection
    best = eqs[ok].loc[eqs[ok].score.idxmax()]
    return {
        'expression': t['pysr'], 'parameters': params, 'complexity': complexity, 'loss': loss,
        'front_min_loss_at_or_below_complexity': front_loss,
        'learnable': bool(loss < front_loss),
        'pysr_selected': {'equation': str(best.equation), 'complexity': int(best.complexity),
                          'loss': float(best.loss)},
    }


# ----------------------------------------------------------------------------------------
# BMS smooth
# ----------------------------------------------------------------------------------------
def bms_true(system, v, X, target, prior):
    t = TRUE[system][v]
    tree = mcmc.Tree(variables=list(VARS), parameters=['a%d' % i for i in range(8)], prior_par=prior,
                     x={'d0': X}, y={'d0': pd.Series(target)}, from_string=t['bms'])
    used = sorted({p.value for p in tree.ets[0] if p.value in tree.parameters}, key=lambda s: int(s[2:-1]))
    own = {p: float(tree.par_values['d0'][p]) for p in used}
    sse_own = float(tree.sse['d0'])
    # Refit from the data-generating values (the tree's own fit may stop in a local minimum)
    sx, sy = sympy.Symbol('x'), sympy.Symbol('y')
    psym = [sympy.Symbol(p) for p in used]
    expr = sympy.sympify(t['bms'], locals={'pow2': lambda a: a ** 2, 'pow3': lambda a: a ** 3,
                                           'x': sx, 'y': sy, **{str(s): s for s in psym}})
    f_num = sympy.lambdify([sx, sy] + psym, expr, 'numpy')

    def f(p):
        with np.errstate(all='ignore'):
            return np.asarray(f_num(X.x.to_numpy(), X.y.to_numpy(), *p), float) * np.ones(len(X))
    ref, sse_ref = fit_least_squares(f, t['bms_p0'], target)
    params, sse = (dict(zip(used, ref)), sse_ref) if sse_ref < sse_own else (own, sse_own)
    n, k = len(target), 1 + len(used)
    bic = (k - n) * np.log(n) + n * (np.log(2.0 * np.pi) + np.log(sse) + 1)
    EP = float(tree.EP)
    return {'expression': t['bms'], 'parameters': params, 'sse': sse, 'sse_tree_fit': sse_own, 'n': n, 'k': k,
            'EB': float(bic / 2.0), 'EP': EP, 'E': float(bic / 2.0 + EP)}


def main(systems):
    prior = read_prior_par(PRIOR)
    for system in systems:
        X, dX = training_data(system)
        with open(os.path.join(RES, f'{system}_SNR_{SNR}_0_BMS_SMOOTHED.pkl'), 'rb') as f:
            best_bms = pickle.load(f)
        out = {'system': system, 'snr': SNR, 'dataset': f'{system}_SNR_{SNR}_0.csv', 'n_points': len(X),
               'derivatives': f'pynumdiff 0.2.4 linear_model.polydiff {POLYDIFF}', 'pysr': {}, 'bms': {}}
        same_data = True
        for v in VARS:
            out['pysr'][v] = pysr_true(system, v, X, dX[v])
            out['bms'][v] = bms_true(system, v, X, dX[v], prior)
            best = best_bms[v]
            if len(best.y['d0']) != len(X) or not np.allclose(np.asarray(best.y['d0'], float), dX[v]):
                same_data = False
            out['bms'][v]['best_model'] = {'expression': str(best), 'E': float(best.E)}
        if not same_data:
            print(f'  WARNING {system}: the BMS-smooth model was fitted on other data than {out["dataset"]}')
        out['bms']['best_model_same_data'] = same_data
        E_true = sum(out['bms'][v]['E'] for v in VARS)
        E_best = sum(out['bms'][v]['best_model']['E'] for v in VARS)
        out['bms']['E_true'], out['bms']['E_best'] = E_true, E_best
        out['bms']['dDL'] = E_best - E_true
        out['bms']['learnable'] = bool(E_best - E_true >= 0)
        out['pysr']['learnable'] = all(out['pysr'][v]['learnable'] for v in VARS)
        path = os.path.join(RES, f'{system}_SNR_{SNR}_0_TRUE_PYSR_BMS.json')
        with open(path, 'w') as f:
            json.dump(out, f, indent=2)
        print(f"{system:15s} BMS: E_true {E_true:9.2f}  E_best {E_best:9.2f}  dDL {E_best - E_true:8.2f}  "
              f"learnable {out['bms']['learnable']} | PySR: " +
              '  '.join(f"{v}: c={out['pysr'][v]['complexity']} loss={out['pysr'][v]['loss']:.4g} "
                        f"(front {out['pysr'][v]['front_min_loss_at_or_below_complexity']:.4g}) "
                        f"learnable {out['pysr'][v]['learnable']}" for v in VARS))


if __name__ == '__main__':
    main(sys.argv[1:] or SYSTEMS)
