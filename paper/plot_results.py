#!/usr/bin/env python
"""One figure per noise level comparing the data with the true, MCMC and exhaustive-search models.

    .venv/bin/python paper/plot_results.py     (the project venv: unpickling the exhaustive best needs symengine)

Left:   x(t), y(t), z(t): data (dots) and the trajectory of each model, with a line at 0. Bottom-right: the same in 3D.
Right:  the symbolic equations of each model (parameter names as in the I-BMS objects, see NUMERIC_PARAMS) and its description length
        DL = E = EB + EP.

Models are read from paper/results/ and anything that is missing (runs/searches still going) is skipped, so just
re-run the script to refresh the figures:
    true        Lorentz_SNR_<snr>_run_<n>_true.json
    MCMC        Lorentz_SNR_<snr>_run_<n>_best.json        (step 2, full trajectory) -> the run with the lowest DL
    exhaustive  Lorentz_SNR_<snr>_exh_best.pkl             (written when the search ends; loaded with pickle, so
                                                           only use it on your own results)
                Lorentz_SNR_<snr>_exh_top.csv              (partial search: equation and DL only, no trajectory)

Trajectories are integrated from the fitted x0 with fixed-step RK4, one step per sample interval, as in the fit.
Output: paper/results/Lorentz_SNR_<snr>_comparison.pdf (vector, for LaTeX) and .png
"""
import ast
import glob
import json
import os
import pickle
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

# ---------------------------------------------------------------------------------------- configuration
SNRS = [40, 30, 20]
MCMC_RUN = None          # None = run with the lowest DL; or a run number, e.g. 1
NUMERIC_PARAMS = False   # False: equations with the symbolic parameters of the I-BMS objects (a_0, b_3, ...); True: fitted values
SHOW_EXHAUSTIVE = True   # list the exhaustive-search equation and DL on the right
PLOT_EXHAUSTIVE = False  # ...and also draw its integrated trajectory (off: colour still undecided)
COLORS = {               # colour of each trajectory
    "data": "grey",
    "true": "k",         # ground truth
    "mcmc": "#64B5F6",   # I-BMS
    "exhaustive": "#00b894",   # placeholder, only used if PLOT_EXHAUSTIVE
}
# line style per model: (linewidth, linestyle, alpha). Dashed MCMC on top of the solid ground truth, which it overlaps.
STYLES = {"true": (1.0, "-", 1.0), "mcmc": (1.0, "--", 1.0), "exhaustive": (1.0, ":", 1.0)}
DATA_STYLE = dict(fmt=".-", lw=0.6, ms=2.5)       # data: dots joined by a thin line

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SRC = os.path.join(os.path.normpath(os.path.join(HERE, os.pardir)), "I-BMS")   # needed to unpickle the exhaustive best
VARS = "xyz"
# figure size for a one-column page (text width ~6.5 in): the figure is NOT rescaled in LaTeX, so fonts are real sizes
FIGSIZE = (6.5, 5.6)     # inches
EQ_FS = 8                # font size of everything (pt)


# ---------------------------------------------------------------------------------------- style
def set_style():
    """Arial (also from the Windows fonts folder under WSL), black axes, no grid, mathtext in the same font."""
    for name in ("arial", "arialbd", "ariali", "arialbi"):
        path = f"/mnt/c/Windows/Fonts/{name}.ttf"
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": EQ_FS, "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.cal": "sans", "mathtext.tt": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "text.color": "black", "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.grid": False,
        "xtick.color": "black", "ytick.color": "black", "axes.linewidth": 0.8,
    })


# ---------------------------------------------------------------------------------------- loading
def model_from_json(path, key, label):
    d = json.load(open(path))
    params = {p: v for eq in d["parameters"].values() for p, v in eq.items()}
    return dict(key=key, label=label, eqs=d["equations"], params=params,
                x0=[d["x0"][v] for v in VARS], E=d["E"])


def load_true_and_mcmc(snr):
    runs = {}
    for path in glob.glob(os.path.join(RESULTS, f"Lorentz_SNR_{snr}_run_*_best.json")):
        n = int(re.search(r"_run_(\d+)_best", path).group(1))
        runs[n] = path
    true = mcmc = None
    if MCMC_RUN is not None:
        runs = {n: p for n, p in runs.items() if n == MCMC_RUN}
    if runs:
        n = min(runs, key=lambda n: json.load(open(runs[n]))["E"] or np.inf)
        mcmc = model_from_json(runs[n], "mcmc", "MCMC")
        print(f"  (MCMC = run {n})")
        true_path = runs[n].replace("_best.json", "_true.json")
        if os.path.exists(true_path):
            true = model_from_json(true_path, "true", "True model")
    if true is None:   # no MCMC yet: any true model of this noise level
        paths = sorted(glob.glob(os.path.join(RESULTS, f"Lorentz_SNR_{snr}_run_*_true.json")))
        if paths:
            true = model_from_json(paths[0], "true", "True model")
    return true, mcmc


def load_exhaustive(snr):
    pkl = os.path.join(RESULTS, f"Lorentz_SNR_{snr}_exh_best.pkl")
    top = os.path.join(RESULTS, f"Lorentz_SNR_{snr}_exh_top.csv")
    if os.path.exists(pkl):
        try:
            sys.path += [SRC, os.path.join(SRC, "Prior")]
            d = pickle.load(open(pkl, "rb"))
            trees = [d[v] for v in VARS]
            eqs = [str(t) for t in trees]
            params = {p: float(val) for t, e in zip(trees, eqs) for p, val in t.par_values["d0"].items() if p in e}
            return dict(key="exhaustive", label="Exhaustive search", eqs=dict(zip(VARS, eqs)), params=params,
                        x0=[float(v) for v in trees[0].x0_values["d0"]], E=float(d["mdl"]))
        except Exception as e:
            print(f"  exhaustive best.pkl could not be loaded ({e!r})")
    if os.path.exists(top):   # search still running: best equation so far, no fitted parameters -> no trajectory
        r = pd.read_csv(top).iloc[0]
        return dict(key="exhaustive", label="Exhaustive search", eqs={v: r[v] for v in VARS},
                    params={}, x0=None, E=float(r["E"]))
    return None


# ---------------------------------------------------------------------------------------- simulation
def simulate(m, t):
    """RK4, one step per sample interval, from x0. Returns an (n, 3) array (nan where it blows up)."""
    env = {"__builtins__": {}, "sin": np.sin, "cos": np.cos, "exp": np.exp,
           "pow2": lambda a: a ** 2, "pow3": lambda a: a ** 3, **m["params"]}
    code = [compile(m["eqs"][v], "<eq>", "eval") for v in VARS]
    f = lambda s: np.array([eval(c, env, dict(zip(VARS, s))) for c in code], float)
    out = [np.array(m["x0"], float)]
    with np.errstate(all="ignore"):
        for h in np.diff(t):
            s = out[-1]
            k1 = f(s); k2 = f(s + h / 2 * k1); k3 = f(s + h / 2 * k2); k4 = f(s + h * k3)
            out.append(s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    out = np.array(out)
    out[~np.isfinite(out).all(axis=1)] = np.nan
    return out


def with_values(eq, params):
    """Replace parameter names by their fitted value (3 significant digits)."""
    return re.sub(r"_[a-z]\d+_", lambda m: f"{params[m.group()]:.3g}" if m.group() in params else m.group(), eq)


def tex(n):
    """LaTeX (matplotlib mathtext) of an equation parsed with ast. Returns (string, precedence of its top operator):
    1 = + -, 2 = product / unary minus, 5 = atom (number, name, function, fraction, power)."""
    def paren(node, need):
        s, p = tex(node)
        if p >= need:
            return s
        return rf"\left({s}\right)" if "frac" in s else f"({s})"

    def negated(node):
        """The node with its sign flipped if it is a negative term (-c, -(a), -c*a), else None."""
        if isinstance(node, ast.Constant) and node.value < 0:
            return ast.Constant(-node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return node.operand
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for a, b in ((node.left, node.right), (node.right, node.left)):
                if isinstance(a, ast.Constant) and a.value < 0:
                    return ast.BinOp(ast.Constant(-a.value), ast.Mult(), b)
        return None

    def terms(node, sign):
        """Flatten nested sums: list of (sign, term), with negative terms turned positive (a + -b -> a - b)."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            return terms(node.left, sign) + terms(node.right, sign if isinstance(node.op, ast.Add) else -sign)
        pos = negated(node)
        return [(-sign, pos)] if pos is not None else [(sign, node)]

    if isinstance(n, ast.Constant):
        s = f"{abs(n.value):.3g}"
        if "e" in s:
            m, e = s.split("e")
            s = rf"{m}\times 10^{{{int(e)}}}"
        return ("-" + s, 2) if n.value < 0 else (s, 5)
    if isinstance(n, ast.Name):
        m = re.fullmatch(r"_([a-z])(\d+)_", n.id)
        return (f"{m.group(1)}_{{{m.group(2)}}}" if m else n.id, 5)
    if isinstance(n, ast.UnaryOp):
        return "-" + paren(n.operand, 3 if isinstance(n.operand, ast.BinOp) and isinstance(n.operand.op, ast.Mult) else 5), 2
    if isinstance(n, ast.Call):
        f, a = n.func.id, n.args[0]
        if f in ("pow2", "pow3"):
            return f"{paren(a, 5)}^{f[-1]}", 5
        return rf"\{f}\left({tex(a)[0]}\right)", 5
    if isinstance(n, ast.BinOp):
        l, r = n.left, n.right
        if isinstance(n.op, (ast.Add, ast.Sub)):
            out = ""
            for i, (sign, term) in enumerate(terms(n, 1)):
                out += ("-" if sign < 0 else "") if i == 0 else (" - " if sign < 0 else " + ")
                out += paren(term, 2)
            return out, 1
        if isinstance(n.op, ast.Mult):
            if isinstance(r, ast.Constant) and not isinstance(l, ast.Constant):
                l, r = r, l   # number first
            sep = r"\cdot " if isinstance(r, ast.Constant) else r"\,"
            rs, rp = tex(r)
            if not (rp >= 3 or (rp == 2 and isinstance(r, ast.BinOp) and not rs.startswith("-"))):
                rs = f"({rs})"
            return f"{paren(l, 2)}{sep}{rs}", 2
        if isinstance(n.op, ast.Div):
            return rf"\frac{{{tex(l)[0]}}}{{{tex(r)[0]}}}", 5
        if isinstance(n.op, ast.Pow):
            return f"{paren(l, 5)}^{{{tex(r)[0]}}}", 5
    raise ValueError(f"cannot convert {ast.dump(n)}")


class _FoldNeg(ast.NodeTransformer):
    def visit_UnaryOp(self, n):
        self.generic_visit(n)
        if isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant):
            return ast.Constant(-n.operand.value)
        return n


def equation_tex(v, eq, params):
    tree = _FoldNeg().visit(ast.parse(with_values(eq, params if NUMERIC_PARAMS else {}), mode="eval").body)
    return rf"$\dot{{{v}}} = {tex(tree)[0]}$"


# ---------------------------------------------------------------------------------------- plotting
def text_height(models):
    """Height in inches needed by draw_models."""
    n = 0
    for m in models:
        n += 3.0
        for v in VARS:
            n += 3.0 if "frac" in equation_tex(v, m["eqs"][v], m["params"]) else 2.1
    return n * EQ_FS / 72


def draw_models(ax, models, fig):
    """Equations and description length of every model, one block per model."""
    ax.axis("off")
    line = EQ_FS / 72 / (ax.get_position().height * fig.get_figheight())   # one font height, axes fraction
    y = 1.0
    for m in models:
        ax.text(0.0, y, f"{m['label']}   DL = {m['E']:.1f}".replace("-", "\u2212"), transform=ax.transAxes,
                va="top", fontsize=EQ_FS + 1, fontweight="bold")
        y -= 2.0 * line
        for v in VARS:
            s = equation_tex(v, m["eqs"][v], m["params"])
            ax.text(0.02, y, s, transform=ax.transAxes, va="top", fontsize=EQ_FS)
            y -= line * (3.0 if "frac" in s else 2.1)
        y -= 1.0 * line


def plot_snr(snr):
    print(f"SNR {snr}")
    data = pd.read_csv(os.path.join(HERE, f"lorentz_SNR_{snr}_0.csv"), index_col=0)
    t, obs = data["t"].to_numpy(), data[list(VARS)].to_numpy()

    true, mcmc = load_true_and_mcmc(snr)
    exh = load_exhaustive(snr) if SHOW_EXHAUSTIVE else None
    for name, m in zip(("true", "mcmc", "exhaustive"), (true, mcmc, exh)):
        print(f"  {name:11s}", m["label"] if m else "missing or disabled -> skipped")
    models = [m for m in (true, mcmc, exh) if m is not None]
    traj = {m["key"]: simulate(m, t) for m in models
            if m["x0"] is not None and (m["key"] != "exhaustive" or PLOT_EXHAUSTIVE)}

    fig = plt.figure(figsize=FIGSIZE, facecolor="white")
    top, bottom = 0.95, 0.09
    gs = fig.add_gridspec(3, 2, width_ratios=[1.15, 1], left=0.08, right=0.99, top=top, bottom=bottom,
                          hspace=0.12, wspace=0.05)
    th = text_height(models)                          # right column: equations on top, 3D plot gets the rest
    rest = fig.get_figheight() * (top - bottom) - th
    right = gs[:, 1].subgridspec(2, 1, height_ratios=[th, rest], hspace=0.0)
    lo, hi = obs.min(0), obs.max(0)
    pad = 0.15 * (hi - lo)

    # left: one panel per component
    for i, v in enumerate(VARS):
        ax = fig.add_subplot(gs[i, 0], sharex=None if i == 0 else fig.axes[0])
        ax.axhline(0, color="black", lw=0.8, zorder=0)
        ax.plot(t, obs[:, i], DATA_STYLE["fmt"], c=COLORS["data"], lw=DATA_STYLE["lw"], ms=DATA_STYLE["ms"],
                label="data", zorder=1)
        for key, y in traj.items():
            lw, ls, alpha = STYLES[key]
            label = next(m["label"] for m in models if m["key"] == key)
            ax.plot(t, y[:, i], color=COLORS[key], lw=lw, ls=ls, alpha=alpha, label=label, zorder=2)
        ax.set_ylim(lo[i] - pad[i], hi[i] + pad[i])
        ax.set_ylabel(f"${v}$", rotation=0, labelpad=6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if i < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("$t$")
        if i == 0:
            ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=EQ_FS)

    # right: equations on top, 3D view below
    draw_models(fig.add_subplot(right[0]), models, fig)
    ax3 = fig.add_subplot(right[1], projection="3d")
    ax3.set_box_aspect(None, zoom=1.0)
    ax3.plot(*obs.T, color=COLORS["data"], lw=DATA_STYLE["lw"])
    for key, y in traj.items():
        lw, ls, alpha = STYLES[key]
        ax3.plot(*y.T, color=COLORS[key], lw=lw, ls=ls, alpha=alpha)
    ax3.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax3.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax3.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
    ax3.set_xlabel("$x$"); ax3.set_ylabel("$y$"); ax3.set_zlabel("$z$"); ax3.view_init(elev=22, azim=-60)
    ax3.tick_params(labelsize=EQ_FS)
    ax3.grid(True)       # standard 3D panes and grid
    for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a.set_major_locator(MaxNLocator(5))

    out = os.path.join(RESULTS, f"Lorentz_SNR_{snr}_comparison")
    fig.savefig(out + ".pdf", facecolor="white")            # vector, for LaTeX
    fig.savefig(out + ".png", dpi=300, facecolor="white")
    plt.close(fig)
    print("  saved", out)


if __name__ == "__main__":
    set_style()
    for snr in SNRS:
        plot_snr(snr)
