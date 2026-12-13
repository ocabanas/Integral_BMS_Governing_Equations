"""Fast evaluation and RK4 integration of the right-hand sides of a coupled ODE system.

Each candidate model (a few sympy expressions) is translated once into a short *tape*: a list of
elementary instructions (add, multiply, power, sin, ...) over a small register file. A single numba
kernel, compiled once for the life of the process (and cached on disk), executes any tape.

A new equation is therefore new *data*, never new compiled code. That is the point: compiling fresh
machine code per candidate model (the old @njit-per-equation scheme) leaked LLVM memory without bound,
and calling SymEngine from a Python RK4 loop spends ~90% of its time in interpreter overhead.

Semantics follow numpy/IEEE, as the SymEngine path does: x/0 -> inf or nan, overflow -> inf, a negative
base with a fractional exponent -> nan; nothing raises. That is why the kernels use
error_model='numpy' (numba's default would raise ZeroDivisionError on float x/0) and leave fastmath off.
"""
import numpy as np
import sympy as sp
from numba import njit

__all__ = ["FastODE", "UnsupportedExpr", "compile_fast_ode"]


class UnsupportedExpr(Exception):
    """The expression has a node the tape cannot express; the caller should use another backend."""


# opcodes -------------------------------------------------------------------------------------------
ADD, MUL, POW, SQ, CUBE, INV, SIN, COS, TAN, EXP, LOG, SINH, COSH, TANH, ABS, SQRT = range(16)

_FUNC_OPS = {sp.sin: SIN, sp.cos: COS, sp.tan: TAN, sp.exp: EXP, sp.log: LOG,
             sp.sinh: SINH, sp.cosh: COSH, sp.tanh: TANH, sp.Abs: ABS}


# kernels -------------------------------------------------------------------------------------------
@njit(cache=True, nogil=True, error_model="numpy")
def _run_tape(op, ia, ib, base, reg):
    """Execute every instruction; instruction k writes register base+k."""
    for k in range(op.shape[0]):
        o = op[k]
        a = reg[ia[k]]
        if o == 0:        # ADD
            r = a + reg[ib[k]]
        elif o == 1:      # MUL
            r = a * reg[ib[k]]
        elif o == 2:      # POW
            r = np.power(a, reg[ib[k]])
        elif o == 3:      # SQ
            r = a * a
        elif o == 4:      # CUBE
            r = a * a * a
        elif o == 5:      # INV
            r = 1.0 / a
        elif o == 6:
            r = np.sin(a)
        elif o == 7:
            r = np.cos(a)
        elif o == 8:
            r = np.tan(a)
        elif o == 9:
            r = np.exp(a)
        elif o == 10:
            r = np.log(a)
        elif o == 11:
            r = np.sinh(a)
        elif o == 12:
            r = np.cosh(a)
        elif o == 13:
            r = np.tanh(a)
        elif o == 14:
            r = np.abs(a)
        else:             # SQRT
            r = np.sqrt(a)
        reg[base + k] = r


@njit(cache=True, nogil=True, error_model="numpy")
def _rhs_batch(op, ia, ib, consts, out_idx, Z, out):
    n_in = Z.shape[1]
    n_c = consts.shape[0]
    base = n_in + n_c
    reg = np.empty(base + op.shape[0])
    reg[n_in:base] = consts
    for r in range(Z.shape[0]):
        reg[:n_in] = Z[r]
        _run_tape(op, ia, ib, base, reg)
        for j in range(out_idx.shape[0]):
            out[r, j] = reg[out_idx[j]]


@njit(cache=True, nogil=True, error_model="numpy")
def _rk4(op, ia, ib, consts, out_idx, n_vars, params, t_eval, y0, y):
    """Classic RK4, same arithmetic as Tree.rk4. On the first non-finite row, that row and all later
    rows are set to NaN and integration stops."""
    n_steps = t_eval.shape[0]
    n_par = params.shape[0]
    n_c = consts.shape[0]
    n_in = n_vars + n_par
    base = n_in + n_c
    reg = np.empty(base + op.shape[0])
    reg[n_vars:n_in] = params
    reg[n_in:base] = consts
    k1 = np.empty(n_vars)
    k2 = np.empty(n_vars)
    k3 = np.empty(n_vars)
    k4 = np.empty(n_vars)
    for j in range(n_vars):
        y[0, j] = y0[j]
    for i in range(n_steps - 1):
        h = t_eval[i + 1] - t_eval[i]

        for j in range(n_vars):
            reg[j] = y[i, j]
        _run_tape(op, ia, ib, base, reg)
        for j in range(n_vars):
            k1[j] = reg[out_idx[j]]

        for j in range(n_vars):
            reg[j] = y[i, j] + 0.5 * h * k1[j]
        _run_tape(op, ia, ib, base, reg)
        for j in range(n_vars):
            k2[j] = reg[out_idx[j]]

        for j in range(n_vars):
            reg[j] = y[i, j] + 0.5 * h * k2[j]
        _run_tape(op, ia, ib, base, reg)
        for j in range(n_vars):
            k3[j] = reg[out_idx[j]]

        for j in range(n_vars):
            reg[j] = y[i, j] + h * k3[j]
        _run_tape(op, ia, ib, base, reg)
        for j in range(n_vars):
            k4[j] = reg[out_idx[j]]

        bad = False
        for j in range(n_vars):
            y[i + 1, j] = y[i, j] + (h / 6.0) * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
            if not np.isfinite(y[i + 1, j]):
                bad = True
        if bad:
            for ii in range(i + 1, n_steps):
                for j in range(n_vars):
                    y[ii, j] = np.nan
            break


# wrapper -------------------------------------------------------------------------------------------
class FastODE:
    """Right-hand sides of dy/dt = f(y; params) as a tape. Call it as ode(inp), with
    inp = concat([y, params]) (1-D, or a batch of rows), or integrate with ode.rk4(t_eval, y0, params)."""

    def __init__(self, op, ia, ib, consts, out_idx, n_vars, n_par):
        self.op, self.ia, self.ib = op, ia, ib
        self.consts, self.out_idx = consts, out_idx
        self.n_vars, self.n_par = int(n_vars), int(n_par)

    def __call__(self, inp):
        a = np.asarray(inp, dtype=np.float64)
        if a.shape[-1] != self.n_vars + self.n_par:
            raise ValueError("expected %d inputs (%d variables + %d parameters), got %d"
                             % (self.n_vars + self.n_par, self.n_vars, self.n_par, a.shape[-1]))
        Z = np.ascontiguousarray(a.reshape(-1, a.shape[-1]))
        out = np.empty((Z.shape[0], self.n_vars))
        _rhs_batch(self.op, self.ia, self.ib, self.consts, self.out_idx, Z, out)
        return out.reshape(a.shape[:-1] + (self.n_vars,))

    def rk4(self, t_eval, y0, params):
        t = np.ascontiguousarray(t_eval, dtype=np.float64)
        y0 = np.ascontiguousarray(y0, dtype=np.float64)
        params = np.ascontiguousarray(params, dtype=np.float64)
        if params.shape[0] != self.n_par or y0.shape[0] != self.n_vars:
            raise ValueError("expected %d initial values and %d parameters, got %d and %d"
                             % (self.n_vars, self.n_par, y0.shape[0], params.shape[0]))
        y = np.zeros((t.shape[0], self.n_vars))
        _rk4(self.op, self.ia, self.ib, self.consts, self.out_idx, self.n_vars, params, t, y0, y)
        return y


# compiler ------------------------------------------------------------------------------------------
def compile_fast_ode(exprs, var_names, par_names):
    """Translate sympy expressions (one per state variable) into a FastODE.

    Operand input registers are laid out [variables][parameters][constants][one per instruction].
    Raises UnsupportedExpr for anything the tape cannot express (complex numbers, unknown symbols,
    Piecewise, ...), so the caller can fall back to another backend."""
    n_v, n_p = len(var_names), len(par_names)
    if len(exprs) != n_v:
        raise ValueError("need one expression per variable, got %d and %d" % (len(exprs), n_v))
    n_in = n_v + n_p
    sym_reg = {sp.Symbol(n): ("r", i) for i, n in enumerate(var_names)}
    sym_reg.update({sp.Symbol(n): ("r", n_v + i) for i, n in enumerate(par_names)})

    consts, const_idx = [], {}
    instrs = []          # (opcode, operand_a, operand_b)
    memo = {}

    def const(value):
        key = float(value)
        if key != key:   # nan: dict lookups on nan are unreliable
            consts.append(key)
            return ("c", len(consts) - 1)
        if key not in const_idx:
            const_idx[key] = len(consts)
            consts.append(key)
        return ("c", const_idx[key])

    def emit(opcode, a, b=None):
        instrs.append((opcode, a, a if b is None else b))
        return ("t", len(instrs) - 1)

    def lower(e):
        if e in memo:
            return memo[e]
        if e in sym_reg:
            res = sym_reg[e]
        elif e.is_Symbol:
            raise UnsupportedExpr("unknown symbol %s" % e)
        elif e.is_number:
            try:
                res = const(float(e))
            except (TypeError, ValueError) as err:
                raise UnsupportedExpr("non-real constant %s" % e) from err
        elif e.func in _FUNC_OPS:   # before is_Pow: sympy's exp(x) is also E**x
            res = emit(_FUNC_OPS[e.func], lower(e.args[0]))
        elif e.is_Add or e.is_Mul:
            opcode = ADD if e.is_Add else MUL
            args = [lower(a) for a in e.args]
            res = args[0]
            for a in args[1:]:
                res = emit(opcode, res, a)
        elif e.is_Pow:
            base, ex = e.args
            b = lower(base)
            if ex.is_Integer and int(ex) == 1:
                res = b
            elif ex.is_Integer and int(ex) == 2:
                res = emit(SQ, b)
            elif ex.is_Integer and int(ex) == 3:
                res = emit(CUBE, b)
            elif ex.is_Integer and int(ex) == -1:
                res = emit(INV, b)
            elif ex == sp.Rational(1, 2):
                res = emit(SQRT, b)
            else:
                res = emit(POW, b, lower(ex))
        else:
            raise UnsupportedExpr("unsupported node %s" % type(e).__name__)
        memo[e] = res
        return res

    # Common sub-expression elimination, as the SymEngine path does (cse=True).
    reps, reduced = sp.cse(list(exprs), symbols=sp.numbered_symbols("_cse"))
    for sym, sub in reps:
        sym_reg[sym] = lower(sub)
    outs = [lower(r) for r in reduced]

    n_c = len(consts)

    def final(operand):
        kind, i = operand
        return i if kind == "r" else (n_in + i if kind == "c" else n_in + n_c + i)

    op = np.array([ins[0] for ins in instrs], dtype=np.int32)
    ia = np.array([final(ins[1]) for ins in instrs], dtype=np.int32)
    ib = np.array([final(ins[2]) for ins in instrs], dtype=np.int32)
    out_idx = np.array([final(o) for o in outs], dtype=np.int32)
    return FastODE(op, ia, ib, np.array(consts, dtype=np.float64), out_idx, n_v, n_p)
