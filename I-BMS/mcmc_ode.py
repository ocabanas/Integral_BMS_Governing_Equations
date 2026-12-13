import os
import sys
import json
import numpy as np
from numpy import float64
import pandas as pd
from copy import deepcopy
from sympy import *
from random import seed, random, choice  # noqa: F401  (seed re-exported for scripts that star-import this module)
from itertools import product, permutations
from scipy.optimize import minimize
from scipy.integrate import solve_ivp  # noqa: F401  (re-exported for the example scripts)
import re
import traceback
import warnings
from collections import OrderedDict
from symengine import Lambdify
from fast_rhs import FastODE, UnsupportedExpr, compile_fast_ode

# -----------------------------------------------------------------------------
# The accepted operations (key: operation; value: #offspring)
# -----------------------------------------------------------------------------
OPS = {
    "sin": 1,
    "cos": 1,
    #"tan": 1,
    "exp": 1,
    #"log": 1,
    #"sinh": 1,
    #"cosh": 1,
    #"tanh": 1,
    "pow2": 1,
    "pow3": 1,
    #"abs": 1,
    #"sqrt": 1,
    #"fac": 1,
    "-": 1,
    "+": 2,
    "*": 2,
    "/": 2,
    "**": 2,
}


# -----------------------------------------------------------------------------
def _fit_x0_and_params(sse_fun, x0, min_rel_improvement=0.01):
    """Fit via L-BFGS-B first (fast; correct whenever the starting point is in a
    well-behaved region). If it fails to make meaningful progress -- which happens
    when the starting point sits in a divergent/unstable region, where the SSE
    penalty surface is so steep that finite-difference gradients become
    numerically useless -- fall back to Powell, which is slower but isn't fooled
    by a bad gradient.

    Verified against ground-truth ODE fits (Lotka-Volterra and chaotic Lorenz):
    L-BFGS-B can report success=True while having moved 0.000 from a garbage
    starting point, so `res.success` alone is not a safe trigger for the
    fallback; only the actual relative SSE improvement is checked here.

    A non-finite L-BFGS-B result (NaN x or fun, e.g. from a NaN finite-difference
    gradient on a model like exp(x/z)*cos(y)) also triggers the fallback: NaN
    compares False against any threshold, so the plain `improvement < threshold`
    test would otherwise let it through and pass NaNs on to the caller.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        f0 = sse_fun(np.asarray(x0, dtype=float64))
        res = minimize(sse_fun, x0=x0, method='L-BFGS-B')
    rel_improvement = (f0 - res.fun) / max(abs(f0), 1e-300)
    finite = np.isfinite(res.fun) and bool(np.all(np.isfinite(res.x)))
    # `not (a >= b)` rather than `a < b` so a NaN improvement counts as a failure.
    if (not finite) or not (rel_improvement >= min_rel_improvement):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = minimize(sse_fun, x0=x0, method='Powell',
                            options={'xtol': 1e-3, 'ftol': 1e-3})
    return res


# -----------------------------------------------------------------------------
# The Node class
# -----------------------------------------------------------------------------
class Node:
    """The Node class."""

    def __init__(self, value, parent=None, offspring=None):
        self.parent = parent
        self.offspring = offspring if offspring is not None else []
        self.value = value
        self.order = len(self.offspring)
        return

    def pr(self, show_pow=False):
        if self.offspring == []:
            return "%s" % self.value
        elif len(self.offspring) == 2:
            return "(%s %s %s)" % (
                self.offspring[0].pr(show_pow=show_pow),
                self.value,
                self.offspring[1].pr(show_pow=show_pow),
            )
        else:
            if show_pow:
                return "%s(%s)" % (
                    self.value,
                    ",".join([o.pr(show_pow=show_pow) for o in self.offspring]),
                )
            else:
                if self.value == "pow2":
                    return "(%s ** 2)" % (self.offspring[0].pr(show_pow=show_pow))
                elif self.value == "pow3":
                    return "(%s ** 3)" % (self.offspring[0].pr(show_pow=show_pow))
                else:
                    return "%s(%s)" % (
                        self.value,
                        ",".join([o.pr(show_pow=show_pow) for o in self.offspring]),
                    )
# -----------------------------------------------------------------------------
# The Tree class
# -----------------------------------------------------------------------------
class Tree:
    """The Tree class."""

    # Compiled-ODE cache shared by all Tree instances (structure -> build_vectorial_ODE
    # result). Keyed by the canonical string form of the coupled system, since the
    # compiled function only depends on symbolic structure, not on parameter values
    # or which particular Tree object is asking. Bounded LRU so it doesn't grow
    # without bound over a long MCMC run (thousands of distinct structures visited).
    _ode_cache = OrderedDict()
    _ODE_CACHE_MAXSIZE = 256

    # Engine that evaluates / integrates the ODE right-hand sides:
    #   'fast'      fast_rhs.py -- each equation becomes a short instruction list run by one numba
    #               kernel that is compiled once (equations are data, not code: no per-structure
    #               JIT, no memory growth). Structures it cannot express fall back to 'symengine'.
    #   'symengine' SymEngine Lambdify called from a Python RK4 loop (slower; the reference).
    # Override per process with the IBMS_ODE_BACKEND environment variable.
    ODE_BACKEND = 'fast'

    # -------------------------------------------------------------------------
    def __init__(
        self,
        ops=OPS,
        variables=["x"],
        parameters=["a"],
        prior_par={},
        x=None,
        dx=None,
        t=None,
        initial_guess=None,
        BT=1.0,
        PT=1.0,
        max_size=50,
        root_value=None,
        from_string=None,
        fixed_term=None, fixed_term_op='*', extra_variables=[],
    ):
        # The variables and parameters
        self.variables = variables
        self.parameters = [
            p if p.startswith("_") and p.endswith("_") else "_%s_" % p
            for p in parameters
        ]
        self.couplings = None
        # The root
        if root_value == None:
            self.root = Node(
                choice(self.parameters), offspring=[], parent=None
            )
        else:
            self.root = Node(root_value, offspring=[], parent=None)
        # The poosible operations
        self.ops = ops
        # The possible orders of the operations, move types, and move
        # type probabilities
        self.op_orders = list(set([0] + [n for n in list(ops.values())]))
        self.move_types = [p for p in permutations(self.op_orders, 2)]
        # Elementary trees (including leaves), indexed by order
        self.ets = dict([(o, []) for o in self.op_orders])
        self.ets[0] = [self.root]
        # Distinct parameters used
        self.dist_par = list(
            set([n.value for n in self.ets[0] if n.value in self.parameters])
        )
        self.n_dist_par = len(self.dist_par)
        # Nodes of the tree (operations + leaves)
        self.nodes = [self.root]
        # Tree size and other properties of the model
        self.size = 1
        self.max_size = max_size
        # Space of all possible leaves and elementary trees
        # (dict. indexed by order)
        self.et_space = self.build_et_space()
        # Space of all possible root replacement trees
        self.rr_space = self.build_rr_space()
        self.num_rr = len(self.rr_space)
        # Number of operations of each type
        self.nops = dict([[o, 0] for o in ops])
        # The parameters of the prior propability (default: 5 everywhere)
        if prior_par == {}:
            self.prior_par = dict([("Nopi_%s" % t, 10.0) for t in self.ops])
        else:
            self.prior_par = prior_par
        # The datasets
        if x is None:
            self.x = {"d0": pd.DataFrame()}
            self.dx = {"d0": pd.DataFrame()}  # {'d0' : pd.Series(dtype=float64)}
            self.t = {"d0": pd.Series()}
        elif isinstance(x, pd.DataFrame):
            self.x = {"d0": x}
            self.dx = {"d0": dx}
            self.t = {"d0": t}
        elif isinstance(x, dict):
            self.x = x
            self.dx = dx
            self.t = t
        else:
            raise TypeError("x must be either a dict or a pandas.DataFrame")
        # The values of the model parameters (one set of values for each dataset)
        self.par_values = dict([(ds, deepcopy(dict([(p, 1.0) for p in self.parameters]))) for ds in self.x])
        self.x0_values = dict([(ds, []) for ds in self.x])
        # To specify a fixed-form prefactor. This must have proper BMS
        # syntax, and will be multiplied by whatever the actual tree
        # is. If necessary, extra variables can be added. These will
        # be treated as variables for parameter fitting, prediction,
        # and so on, but will not be used in the actual tree. Of
        # course, the fixed_term may include regular
        # (i.e. non-extra) variables, as well.
        self.fixed_term = fixed_term
        self.fixed_term_op = fixed_term_op
        self.extra_variables = extra_variables
        if fixed_term == None:
            self.fixed_parameters = []
        else:
            self.fixed_parameters = [
                p for p in
                fixed_term.replace('(', ' ').replace(')', ' ').split()
                if p.startswith('_') and p.endswith('_')
                and p not in self.parameters
            ]
        # BIC and prior temperature
        self.BT = float(BT)
        self.PT = float(PT)
        #Seting a symbolic coupling to self object
        self.couplings=[self]
        # Build from string
        if from_string != None:
            self.build_from_string(from_string)
        # For fast fitting, we save past successful fits to this formula
        self.fit_par ={}
        self.fit_x0 = {}
        # Goodness of fit measures
        self.sse = {}
        self.sse = self.get_sse()
        self.bic = self.get_bic()
        self.E, self.EB, self.EP = self.get_energy()
        # Clear cache if the expression was created from string
        if from_string != None:
            self.fit_par ={}
            self.fit_x0 = {}
        # To control formula degeneracy (i.e. different trees that
        # correspond to the same cannoninal formula), we store the
        # representative tree for each canonical formula
        self.representative = {}
        self.representative[tuple(m.canonical() for m in self.couplings)] = (
            tuple(str(m) for m in self.couplings), self.E, deepcopy([m.par_values for m in self.couplings])
        )
        # Done
        return

    # -------------------------------------------------------------------------
    def __repr__(self):
        if self.fixed_term == None:
            return self.root.pr()
        else:
            return '(%s %s %s)' % (self.root.pr(), self.fixed_term_op, self.fixed_term)
        
    # -------------------------------------------------------------------------
    def pr(self, show_pow=True):
        if self.fixed_term == 'None':
            return self.root.pr(show_pow=show_pow)
        else:
            return '(%s %s %s)' % (self.root.pr(show_pow=show_pow),
                                   self.fixed_term_op, self.fixed_term)
    # --------------------------------------------------------------------------
    def set_couplings(self,couplings):
        # To share: coupling trees, par_values, x0_values, fitpar,fitx0, bic,E,EP,EB,¿representative?
        self.couplings=couplings
        for coupling in couplings:
            if coupling is not self:
                coupling.couplings = self.couplings
                coupling.fit_par = self.fit_par
                coupling.fit_x0 = self.fit_x0
                coupling.representative = self.representative
        self.get_bic(reset=True,fit=True,verbose=False)
        self.get_energy(reset=True)

    # -------------------------------------------------------------------------
    # NEED TO DOUBLE CHECK THIS METHOD!!!!
    def set_par_values(self, par_values):
        if set(par_values.keys()) == set(self.x.keys()):
            # Parameter sets match the data: simply overwrite
            self.par_values.update({k:v for k,v in self.par_values.items()})
        elif (
            set(self.parameters) <= set(par_values.keys())
            and len(list(self.x.keys())) == 1
        ):
            # The par_values provided are enough to specify all model
            # parameters (self.parameters is a subset of
            # par_lavues.keys()) and there is only one dataset: use
            # the data to specify the dataset label.
            self.par_values.update({list(self.x.keys())[0]: deepcopy(par_values.copy())})
        else:
            raise ValueError("Parameter datasets do not match x/y datasets.")
        return

    # -------------------------------------------------------------------------
    def canonical(self, verbose=False):
        """Return the canonical form of a tree."""
        try:
            cansp = sympify(str(self).replace(" ", ""))
            can = str(cansp)
            ps = list([str(s) for s in cansp.free_symbols])
            positions = []
            for p in ps:
                if p.startswith("_") and p.endswith("_"):
                    positions.append((can.find(p), p))
            positions.sort()
            pcount = 1
            for pos, p in positions:
                can = can.replace(p, "c%d" % pcount)
                pcount += 1
        except Exception as e:
            if verbose:

                print(
                    "WARNING: Could not get canonical form for",
                    str(self),
                    "(using full form!)",
                    file=sys.stderr,
                )
                print(e)
            can = str(self)
        return can.replace(" ", "")

    # -------------------------------------------------------------------------
    def latex(self):
        return latex(sympify(self.canonical()))

    # -------------------------------------------------------------------------
    def __parse_recursive(
        self, string, variables=None, parameters=None, vpreturn=False
    ):
        """Parse a string obtained from Tree.__repr__() so that it can be used by build_from_string."""
        if variables == None:
            variables = []
        if parameters == None:
            parameters = []
        # Leaf
        if "(" not in string:
            if string.startswith("_"):
                if string not in parameters:
                    parameters.append(string)
            else:
                if string not in variables:
                    variables.append(string)
            rval = [string, []]
        # Not a leaf: parse the expression
        else:
            ready = False
            while not ready:
                nterm, terms, nopenpar, op, opactive = 0, [""], 0, "", True
                for c in string:
                    if opactive and c == "(":
                        opactive = False
                    if opactive and c != " ":
                        op += c
                    elif opactive and c == " ":
                        opactive = False
                        nterm += 1
                        terms.append("")
                    elif nopenpar == 1 and c == " ":
                        opactive = True
                    elif c == "(":
                        if nopenpar > 0:
                            terms[nterm] += c
                        nopenpar += 1
                    elif c == ")":
                        nopenpar -= 1
                        if nopenpar > 0:
                            terms[nterm] += c
                    else:
                        terms[nterm] += c
                if op != "":
                    ready = True
                    rval = [
                        op,
                        [
                            self.__parse_recursive(
                                t, variables=variables, parameters=parameters
                            )
                            for t in terms
                        ],
                    ]
                else:
                    if string[0] == "(" and string[-1] == ")":
                        string = string[1:-1]
                    else:
                        raise
        # Done parsing
        if vpreturn:
            return rval, parameters, variables
        else:
            return rval

    # -------------------------------------------------------------------------
    def __grow_tree(self, target, value, offspring):
        """Auxiliary function used to recursively grow a tree from an expression parsed with __parse_recursive()."""
        try:
            tmpoff = [self.variables[0] for i in range(len(offspring))]
        except IndexError:
            tmpoff = [self.parameters[0] for i in range(len(offspring))]
        self.et_replace(target, [value, tmpoff],update_gof=False, verbose=False)
        for i in range(len(offspring)):
            self.__grow_tree(target.offspring[i], offspring[i][0], offspring[i][1])
        return

    # -------------------------------------------------------------------------
    def build_from_string(self, string, verbose=False):
        """Build the tree from an expression formatted according to Tree.__repr__()."""
        tlist, parameters, variables = self.__parse_recursive(string, vpreturn=True)
        self.__init__(
            ops=self.ops,
            prior_par=self.prior_par,
            x=self.x,
            t=self.t,
            dx=self.dx,
            BT=self.BT,
            PT=self.PT,
            parameters=self.parameters,
            variables=self.variables,
            initial_guess=None,
        )
        self.__grow_tree(self.root, tlist[0], tlist[1])
        self.get_sse(verbose=verbose)
        self.get_bic(verbose=verbose)
        # Forget all values fitted so far
        self.fit_par ={}
        self.fit_x0 = {}
        return

    # -------------------------------------------------------------------------
    def set_formula(self, string):
        """Grow a freshly built tree into the expression `string` (format of Tree.__repr__()). No fit.
        Unlike build_from_string it does not re-run __init__ (couplings and the shared fit cache are kept),
        so call it only on a tree that has not been grown yet."""
        tlist, _, _ = self.__parse_recursive(string, vpreturn=True)
        self.__grow_tree(self.root, tlist[0], tlist[1])

    # -------------------------------------------------------------------------
    def build_et_space(self):
        """Build the space of possible elementary trees, which is a dictionary indexed by the order of the elementary tree."""
        et_space = dict([(o, []) for o in self.op_orders])
        et_space[0] = [[x, []] for x in self.variables + self.parameters]
        for op, noff in list(self.ops.items()):
            for vs in product(et_space[0], repeat=noff):
                et_space[noff].append([op, [v[0] for v in vs]])
        return et_space

    # -------------------------------------------------------------------------
    def build_rr_space(self):
        """Build the space of possible trees for the root replacement move."""
        rr_space = []
        for op, noff in list(self.ops.items()):
            if noff == 1:
                rr_space.append([op, []])
            else:
                for vs in product(self.et_space[0], repeat=(noff - 1)):
                    rr_space.append([op, [v[0] for v in vs]])
        return rr_space

    # -------------------------------------------------------------------------
    def replace_root(self, rr=None, update_gof=True, verbose=False):
        """Replace the root with a "root replacement" rr (if provided; otherwise choose one at random from self.rr_space). Returns the new root if the move was possible, and None if not (because the replacement would lead to a tree larger than self.max_size." """
        # If no RR is provided, randomly choose one
        if rr == None:
            rr = choice(self.rr_space)
        # Return None if the replacement is too big
        if (self.size + self.ops[rr[0]]) > self.max_size:
            return None
        # Create the new root and replace exisiting root
        newRoot = Node(rr[0], offspring=[], parent=None)
        newRoot.order = 1 + len(rr[1])
        if newRoot.order != self.ops[rr[0]]:
            raise
        newRoot.offspring.append(self.root)
        self.root.parent = newRoot
        self.root = newRoot
        self.nops[self.root.value] += 1
        self.nodes.append(self.root)
        self.size += 1
        oldRoot = self.root.offspring[0]
        for leaf in rr[1]:
            self.root.offspring.append(Node(leaf, offspring=[], parent=self.root))
            self.nodes.append(self.root.offspring[-1])
            self.ets[0].append(self.root.offspring[-1])
            self.size += 1
        # Add new root to elementary trees if necessary (that is, iff
        # the old root was a leaf)
        if oldRoot.offspring == []:
            self.ets[self.root.order].append(self.root)
        # Update list of distinct parameters
        self.dist_par = list(
            set([n.value for n in self.ets[0] if n.value in self.parameters])
        )
        self.n_dist_par = len(self.dist_par)
        # Update goodness of fit measures, if necessary
        if update_gof == True:
            self.sse = self.get_sse(verbose=verbose)
            self.bic = self.get_bic(verbose=verbose)
            self.E, self.EB, self.EP = self.get_energy(verbose=verbose)
            for m in self.couplings:
                if m is not self:
                    m.sse, m.bic, m.E, m.EB, m.EP = self.sse, self.bic, self.E, self.EB, self.EP
        return self.root

    # -------------------------------------------------------------------------
    def is_root_prunable(self):
        """Check if the root is "prunable"."""
        if self.size == 1:
            isPrunable = False
        elif self.size == 2:
            isPrunable = True
        else:
            isPrunable = True
            for o in self.root.offspring[1:]:
                if o.offspring != []:
                    isPrunable = False
                    break
        return isPrunable

    # -------------------------------------------------------------------------
    def prune_root(self, update_gof=True, verbose=False):
        """Cut the root and its rightmost leaves (provided they are, indeed, leaves), leaving the leftmost branch as the new tree. Returns the pruned root with the same format as the replacement roots in self.rr_space (or None if pruning was impossible)."""
        # Check if the root is "prunable" (and return None if not)
        if not self.is_root_prunable():
            return None
        # Let's do it!
        rr = [self.root.value, []]
        self.nodes.remove(self.root)
        try:
            self.ets[len(self.root.offspring)].remove(self.root)
        except ValueError:
            pass
        self.nops[self.root.value] -= 1
        self.size -= 1
        for o in self.root.offspring[1:]:
            rr[1].append(o.value)
            self.nodes.remove(o)
            self.size -= 1
            self.ets[0].remove(o)
        self.root = self.root.offspring[0]
        self.root.parent = None
        # Update list of distinct parameters
        self.dist_par = list(
            set([n.value for n in self.ets[0] if n.value in self.parameters])
        )
        self.n_dist_par = len(self.dist_par)
        # Update goodness of fit measures, if necessary
        if update_gof == True:
            self.sse = self.get_sse(verbose=verbose)
            self.bic = self.get_bic(verbose=verbose)
            self.E, self.EB, self.EP = self.get_energy(verbose=verbose)
            for m in self.couplings:
                if m is not self:
                    m.sse, m.bic, m.E, m.EB, m.EP = self.sse, self.bic, self.E, self.EB, self.EP
        # Done
        return rr

    # -------------------------------------------------------------------------
    def _add_et(self, node, et_order=None, et=None, update_gof=True, verbose=False):
        """Add an elementary tree replacing the node, which must be a leaf."""
        if node.offspring != []:
            raise
        # If no ET is provided, randomly choose one (of the specified
        # order if given, or totally at random otherwise)
        if et == None:
            if et_order != None:
                et = choice(self.et_space[et_order])
            else:
                all_ets = []
                for o in [o for o in self.op_orders if o > 0]:
                    all_ets += self.et_space[o]
                et = choice(all_ets)
                et_order = len(et[1])
        else:
            et_order = len(et[1])
        # Update the node and its offspring
        node.value = et[0]
        try:
            self.nops[node.value] += 1
        except KeyError:
            pass
        node.offspring = [Node(v, parent=node, offspring=[]) for v in et[1]]
        self.ets[et_order].append(node)
        try:
            self.ets[len(node.parent.offspring)].remove(node.parent)
        except ValueError:
            pass
        except AttributeError:
            pass
        # Add the offspring to the list of nodes
        for n in node.offspring:
            self.nodes.append(n)
        # Remove the node from the list of leaves and add its offspring
        self.ets[0].remove(node)
        for o in node.offspring:
            self.ets[0].append(o)
            self.size += 1
        # Update list of distinct parameters
        self.dist_par = list(
            set([n.value for n in self.ets[0] if n.value in self.parameters])
        )
        self.n_dist_par = len(self.dist_par)
        # Update goodness of fit measures, if necessary
        if update_gof == True:
            self.sse = self.get_sse(verbose=verbose)
            self.bic = self.get_bic(verbose=verbose)
            self.E, self.EB, self.EP = self.get_energy(verbose=verbose)
            for m in self.couplings:
                if m is not self:
                    m.sse, m.bic, m.E, m.EB, m.EP = self.sse, self.bic, self.E, self.EB, self.EP
        return node

    # -------------------------------------------------------------------------
    def _del_et(self, node, leaf=None, update_gof=True, verbose=False):
        """Remove an elementary tree, replacing it by a leaf."""
        if self.size == 1:
            return None
        if leaf == None:
            leaf = choice(self.et_space[0])[0]
        self.nops[node.value] -= 1
        node.value = leaf
        self.ets[len(node.offspring)].remove(node)
        self.ets[0].append(node)
        for o in node.offspring:
            self.ets[0].remove(o)
            self.nodes.remove(o)
            self.size -= 1
        node.offspring = []
        if node.parent != None:
            is_parent_et = True
            for o in node.parent.offspring:
                if o not in self.ets[0]:
                    is_parent_et = False
                    break
            if is_parent_et == True:
                self.ets[len(node.parent.offspring)].append(node.parent)
        # Update list of distinct parameters
        self.dist_par = list(
            set([n.value for n in self.ets[0] if n.value in self.parameters])
        )
        self.n_dist_par = len(self.dist_par)
        # Update goodness of fit measures, if necessary
        if update_gof == True:
            self.sse = self.get_sse(verbose=verbose)
            self.bic = self.get_bic(verbose=verbose)
            self.E, self.EB, self.EP = self.get_energy(verbose=verbose)
            for m in self.couplings:
                if m is not self:
                    m.sse, m.bic, m.E, m.EB, m.EP = self.sse, self.bic, self.E, self.EB, self.EP
        return node
    
    # -------------------------------------------------------------------------
    def et_replace(self, target, new, update_gof=True, verbose=False):
        """Replace one ET by another one, both of arbitrary order. target is a
        Node and new is a tuple [node_value, [list, of, offspring, values]]

        """
        oini, ofin = len(target.offspring), len(new[1])
        if oini == 0:
            added = self._add_et(target, et=new, update_gof=False, verbose=verbose)
        else:
            if ofin == 0:
                added = self._del_et(
                    target, leaf=new[0], update_gof=False, verbose=verbose
                )
            else:
                self._del_et(target, update_gof=False, verbose=verbose)
                added = self._add_et(target, et=new, update_gof=False, verbose=verbose)
        # Update goodness of fit measures, if necessary
        if update_gof == True:
            self.sse = self.get_sse(verbose=verbose)
            self.bic = self.get_bic(verbose=verbose)
        # Done
        return added

        # -------------------------------------------------------------------------
    @staticmethod
    def rk4(f, t_eval, y0, params):
        """
        Classic 4th-order Runge-Kutta integrator.

        Args:
            f: a FastODE (integrated by its own compiled kernel) or a SymEngine Lambdify
               callback, called as f.unsafe_real(inp, out) where inp = concatenate([y, params])
               and out is filled with dydt.
            t_eval: array of time points
            y0: initial condition vector
            params: parameters for the ODE function

        Returns:
            y: array of shape (len(t_eval), len(y0)) with solution
        """
        if isinstance(f, FastODE):
            return f.rk4(t_eval, y0, params)

        n_steps = len(t_eval)
        n_vars = len(y0)
        n_par = len(params)
        y = np.zeros((n_steps, n_vars), dtype=np.float64)
        y[0] = y0

        # Reused buffers: SymEngine's unsafe_real writes into a preallocated
        # array instead of allocating a new one per call (this loop calls it
        # 4x per step, so that allocation would otherwise dominate).
        inp = np.empty(n_vars + n_par, dtype=np.float64)
        inp[n_vars:] = params
        k1 = np.empty(n_vars, dtype=np.float64)
        k2 = np.empty(n_vars, dtype=np.float64)
        k3 = np.empty(n_vars, dtype=np.float64)
        k4 = np.empty(n_vars, dtype=np.float64)

        # A diverging trajectory overflows these float64 operations before the
        # isfinite check below stops it. That is the expected way a bad candidate
        # model is detected (and penalized by the caller), not an error worth a
        # RuntimeWarning per step -- silenced here, at the source, so that every
        # caller (sse_fun, predict, integrate, direct calls) is quiet, not only
        # those that happen to be wrapped in warnings.catch_warnings.
        with np.errstate(over='ignore', invalid='ignore'):
            for i in range(n_steps - 1):
                h = t_eval[i+1] - t_eval[i]

                inp[:n_vars] = y[i]
                f.unsafe_real(inp, k1)

                inp[:n_vars] = y[i] + 0.5*h*k1
                f.unsafe_real(inp, k2)

                inp[:n_vars] = y[i] + 0.5*h*k2
                f.unsafe_real(inp, k3)

                inp[:n_vars] = y[i] + h*k3
                f.unsafe_real(inp, k4)

                y[i+1] = y[i] + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4)
                if not np.all(np.isfinite(y[i+1])):
                    y[i+1:] = np.nan
                    break

        return y
    
    # -------------------------------------------------------------------------
    def build_vectorial_ODE(self, verbose=False):
        """
        trees: list of Tree objects [tree_x, tree_y, tree_z]
        variable_names: e.g. ['x', 'y', 'z']
    
        Returns:
            ODE(v, p) → np.ndarray
            param_map: {i: [param_names_for_eq_i]}
            param_indices: {i: [indices_in_p]}
            flat_params: [p1, p2, ...]
        """
        # The compiled ODE only depends on the symbolic structure of the coupled
        # system, not on parameter values, so a structurally identical proposal
        # (a rejected move reverting, a replica-tempering swap, a formula that
        # simply recurs) can reuse a previously compiled function instead of
        # paying sympify + compile_fast_ode (or Lambdify) again.
        model_key = tuple(str(t) for t in self.couplings)
        backend = os.environ.get("IBMS_ODE_BACKEND", Tree.ODE_BACKEND)
        cache_key = (backend, model_key)
        cached = Tree._ode_cache.get(cache_key)
        if cached is not None:
            Tree._ode_cache.move_to_end(cache_key)
            if verbose:
                print("Reusing cached compiled ODE for", model_key)
            return cached

        exprs = []
        param_sets = []
        all_params = []
        param_map = {}
        param_indices = {}

        # Extract expressions and parameters for each equation
        for i, tree in enumerate(self.couplings):
            expr = sympify(str(tree))
            atoms = [a for a in expr.atoms() if a.is_Symbol]
            params = [a for a in atoms if a.name not in self.variables]
            exprs.append(expr)
            param_sets.append(params)
            for p in params:
                if p not in all_params:
                    all_params.append(p)
            param_map[i] = [str(p) for p in params]
    
        # Assign global indices to parameters
        flat_params = [str(p) for p in all_params]
        for i, params in enumerate(param_sets):
            param_indices[i] = [flat_params.index(str(p)) for p in params]
    
        # Fallback evaluator (used when backend='symengine', or when FastODE cannot express
        # the structure). backend='lambda' is not optional here:
        # SymEngine's *other* backend ('llvm') JIT-compiles through LLVM just
        # like Numba did, and leaks native code the same way -- confirmed by a
        # stress test (500 distinct expressions: +1000 memory mappings and
        # +246MB RSS with backend='llvm', vs +0 mappings with backend='lambda').
        # cse=True runs common-subexpression elimination, which helps since
        # mutated/grafted subtrees often repeat structure.
        var_names = self.variables[:len(self.couplings)]
        par_names = flat_params

        ODE = None
        if backend == 'fast':
            try:
                ODE = compile_fast_ode(exprs, var_names, par_names)
            except UnsupportedExpr as e:
                # A node FastODE cannot express (complex constant, unknown symbol, ...):
                # use SymEngine for this structure, which handles or rejects it as before.
                if verbose:
                    print("Fast backend unavailable for", model_key, "->", e)
        if ODE is None:
            var_syms = [Symbol(v) for v in var_names]
            par_syms = [Symbol(p) for p in par_names]
            ODE = Lambdify(var_syms + par_syms, exprs, backend='lambda', cse=True)

        if verbose:
            print("Built ODE (%s) for" % type(ODE).__name__, var_names, par_names)

        result = (ODE, param_map, param_indices, flat_params)
        Tree._ode_cache[cache_key] = result
        if len(Tree._ode_cache) > Tree._ODE_CACHE_MAXSIZE:
            Tree._ode_cache.popitem(last=False)
        return result
    # -------------------------------------------------------------------------
    def get_sse(self, fit=True, verbose=False):
        """Get the sum of squared errors, fitting the expression represented by the Tree to the existing data, if specified (by default, yes)."""
        
        
        ODE, param_map, param_indices, flat_params = self.build_vectorial_ODE(verbose)

        if verbose:
            print('ODE',ODE)
            print('param map',param_map)
            print('param indeces',param_indices)
            print('flat_params',flat_params)
        
        def make_sse_function_from_ode(ode_func, t_eval, x0_fixed=None, param_fixed=None,
                                   optimize_x0=False, optimize_params=False, observed=None,per_component=False, verbose=False):
            """
            Constructor of the Integral SSE function
            
            Parameters
            ----------
            ode_func : callable
                FastODE (or Lambdify fallback), as returned by build_vectorial_ODE. It is only
                ever passed to Tree.rk4, together with x0 and params.
            t_eval : array-like
                Time points for integration.
            x0_fixed : array-like, optional
                Initial conditions (used if optimize_x0=False)
            param_fixed : array-like, optional
                Parameters (used if optimize_params=False)
            optimize_x0 : bool
                Whether to optimize initial conditions.
            optimize_params : bool
                Whether to optimize parameters.
            observed : ndarray
                Observed data to compute SSE against. Shape (len(t_eval), n_vars)
            verbose : bool
                Print debug info.
            
            Returns
            -------
            sse_fun : callable
                Function compatible with scipy.optimize.minimize that takes a flat 1D array of optimization variables and returns SSE.
            """
            
            x0_len = len(x0_fixed) if x0_fixed is not None else 0
            param_len = len(param_fixed) if param_fixed is not None else 0
            def sse_fun(x):
                idx = 0
                if optimize_x0:
                    x0 = x[idx:idx + x0_len]
                    idx += x0_len
                else:
                    x0 = x0_fixed
            
                if optimize_params:
                    params = x[idx:idx + param_len]
                else:
                    params = param_fixed
                x0,params = np.asarray(x0, dtype=float64) ,np.asarray(params, dtype=float64)
                try:
                    sol = self.rk4(ode_func, t_eval, x0, params)
                except Exception as e:
                    if verbose:
                        print("Integration error:", e)
                    # Large but finite (never inf/nan): scipy.optimize's Powell does
                    # unguarded arithmetic (e.g. fx2 - fval) on the objective value,
                    # which raises RuntimeWarnings and floods stdout whenever it sees
                    # a non-finite value -- a finite penalty still discourages this
                    # region just as effectively, without triggering that.
                    if per_component:
                        return np.full(observed.shape[1], 1e6)
                    else:
                        return 1e6 * observed.shape[1]

                try:
                    residuals = observed - sol  # shape (n_timepoints, n_vars)
                    residuals[np.isnan(residuals)] = 1e6

                    # A divergent-but-still-finite trajectory (huge values just
                    # before rk4's early-exit trips) can overflow numpy on
                    # squaring; that's an expected outcome for a rejected region,
                    # not a bug, so silence it locally rather than let numpy warn.
                    with np.errstate(over="ignore", invalid="ignore"):
                        if per_component:
                            # SSE per column/variable
                            sse_per_var = np.sum(residuals**2, axis=0)
                            return np.where(np.isfinite(sse_per_var), sse_per_var, 1e6)
                        else:
                            # total SSE
                            total = np.sum(residuals**2)
                            return total if np.isfinite(total) else 1e6 * observed.shape[1]

                except Exception as e:
                    if verbose:
                        print("Residual computation failed:", e)
                    if per_component:
                        return np.full(observed.shape[1], 1e6)
                    else:
                        return 1e6 * observed.shape[1]
            
            return sse_fun

        

        # fit=True
        if fit:
            model_key = tuple(str(m) for m in self.couplings)
            n_eq = len(self.couplings)
            # Direct dict lookups: `in list(d.keys())` copies the whole cache on every call, and these
            # caches (shared by all trees, never pruned) grow with every structure visited.
            if model_key in self.fit_par and model_key in self.fit_x0:
                if verbose:
                    print("Fit results for this system already exist in self.fit_par and self.fit_x0")
                for eq, m in enumerate(self.couplings):
                    for ds in self.x:
                        m.par_values[ds] = deepcopy(self.fit_par[model_key][ds][eq])
                        m.x0_values[ds] = deepcopy(self.fit_x0[model_key][ds])
            elif len(flat_params) == 0:  # Fit initial values (no params in ODE)
                # Create key to store fits:
                self.fit_par[model_key] = {}
                self.fit_x0[model_key] = {}
                for ds in self.x:
                    # Get data
                    this_x = self.x[ds].iloc[:, :n_eq]
                    xmat = this_x.to_numpy(dtype=np.float64)
                    this_t = self.t[ds].to_numpy(dtype=float64)
                    # Get x0 gess from data
                    cols = this_x.columns[:n_eq]  # take first n_equations columns
                    x0 = this_x.loc[0, cols].to_numpy(dtype=float64)
                    # Generate SSE to minimize only x0 (no params in ODE)
                    sse_fun = make_sse_function_from_ode(ODE, t_eval = this_t, x0_fixed=x0, param_fixed=np.asarray([], dtype=float64),
                                                    optimize_x0=True, optimize_params=False, observed=xmat, verbose=verbose)
                    try:
                        # L-BFGS-B first (fast), Powell fallback only if it fails to make
                        # real progress -- see _fit_x0_and_params for why res.success alone
                        # isn't a safe signal (it can be True after moving 0 from a garbage
                        # start), and why Powell is worth keeping as the fallback (its
                        # derivative-free search isn't fooled by the unusable finite-difference
                        # gradients that show up in divergent/unstable parameter regions.
                        res = _fit_x0_and_params(sse_fun, x0)
                    except Exception as e:
                        if verbose:
                            print(f"Fit no pars failed. Error: {e}")
                            print('x0 (ode fit no pars)',x0)
                        res = None
                    # Assign par values, fit_par, x0_values, and fit_x0
                    success = False
                    if res is not None or hasattr(res, "x"):
                        if verbose:
                            print(f"\n Best result: fun={res.fun:.4g}, x={res.x}")
                        
                        # If optimization is a success save parameters and continue final SSE
                        x_opt = np.asarray(res.x, dtype=float64)
                        if np.all(np.isfinite(x_opt)):
                            self.fit_x0[model_key][ds]=deepcopy(x_opt)
                            self.fit_par[model_key][ds]=[]
                            for m in self.couplings:
                                m.x0_values[ds]= deepcopy(x_opt)
                                for p in m.parameters:
                                    if p not in m.par_values[ds]:
                                        m.par_values[ds][p] = 1.0
                                # Save this successful fit:
                                self.fit_par[model_key][ds].append(deepcopy(m.par_values[ds]))
                            success = True
                    if not success:
                        # Everithing falied, set all to 1. (SSE will be inf)
                        self.fit_x0[model_key][ds]=deepcopy(x0)
                        self.fit_par[model_key][ds]=[]
                        for m in self.couplings:
                            m.x0_values[ds]= deepcopy(x0)
                            for p in self.parameters:
                                    if p not in self.par_values[ds]:
                                        m.par_values[ds][p] = 1.0
                            self.fit_par[model_key][ds].append(deepcopy(m.par_values[ds]))
                    
                del xmat, this_x, this_t,res,sse_fun
            else:
                # I have parameters in the model. Optimize x0 and params.
                # Create key to store fits:
                self.fit_par[model_key] = {}
                self.fit_x0[model_key] = {}
                for ds in self.x:
                    # Get sample data
                    this_x = self.x[ds].iloc[:, :n_eq]
                    xmat = this_x.to_numpy(dtype=float64)
                    
                    this_xhat = self.dx[ds][0].iloc[:, :n_eq]
                    xhatmat = this_xhat.to_numpy(dtype=float64)
                    
                    this_dx = self.dx[ds][1].iloc[:, :n_eq]
                    dxmat = this_dx.to_numpy(dtype=float64)
                    
                    this_t = self.t[ds].to_numpy(dtype=float64)
                    cols = this_x.columns[:n_eq]  # take first n_equations columns
                    # Initial x0 and parameter guess
                    x0 = this_x.loc[0, cols].to_numpy(dtype=float64)
                    p0=[]
                    for eq, m in enumerate(self.couplings):
                        p0 += [m.par_values[ds][p] for p in param_map[eq]]
                    p0 = np.array(p0, dtype=np.float64)
                    # Obtain initial guess from numerical diff:
                    try:
                        def sse_deriv(params, ODE_func, X, dX_dt):
                            # One batched call over all rows (columns: state, then parameters)
                            # instead of a Python loop with one call per data row.
                            params = np.asarray(params, dtype=np.float64)
                            Z = np.empty((len(X), X.shape[1] + len(params)))
                            Z[:, :X.shape[1]] = X
                            Z[:, X.shape[1]:] = params
                            model_dx = np.asarray(ODE_func(Z)).reshape(len(X), -1)
                            return np.sum((dX_dt - model_dx)**2.)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            df_fit_par = minimize(
                                    sse_deriv,
                                    x0=np.asarray(p0, dtype=float64),
                                    args=(ODE, xhatmat, dxmat),
                                    method='Powell'  # or 'Nelder-Mead' if you want derivative-free
                                ).x
                        
                    except Exception as e:
                        if verbose:
                            print('Derivative fit failed:',e)
                            print('p0(residual deriv)', p0)
                        # If fit fails, set parametter guess to 1.
                        df_fit_par = np.asarray([1. for p in p0], dtype=float64)
                    # Build initial guess from dx/dt fit
                    # struct: (x0,params)
                    guess = np.asarray(list(x0) + list(df_fit_par), dtype=float64)
                    if verbose:
                        print('List of guess:',guess)
                    # Build SSE integral function
                    sse_fun = make_sse_function_from_ode(ODE, t_eval = this_t, x0_fixed=x0, param_fixed=p0,
                                                    optimize_x0=True, optimize_params=True, observed=xmat, verbose=verbose)
                    # Optimize free parameters with initial guess
                    try:
                        # See _fit_x0_and_params for the L-BFGS-B / Powell fallback logic.
                        res = _fit_x0_and_params(sse_fun, guess)
                    except Exception as e:
                        #Fit failed
                        if verbose:
                            print('SSE Integral fit of x0 and params failed',e)
                        res = None
                    success = False
                    if res is not None or hasattr(res, "x"):
                        if verbose:
                            print(f"\n Best result: fun={res.fun:.4g}, x={res.x}")
                        
                        # If optimization is a success save parameters and goto final SSE
                        x_opt = np.asarray(res.x, dtype=float64)
                        # x_opt = [x0 (n_eq values), params (len(p0) values)]; a wrong
                        # length would make the slicing below index out of bounds.
                        if x_opt.shape == (n_eq + len(p0),) and np.all(np.isfinite(x_opt)):
                            pars = x_opt[n_eq:]
                            self.fit_x0[model_key][ds]=deepcopy(x_opt[:n_eq])
                            self.fit_par[model_key][ds]=[]
                            for eq,m in enumerate(self.couplings):
                                m.x0_values[ds]= deepcopy(x_opt[:n_eq])
                                m.par_values[ds]= deepcopy({ p_name : pars[p_index] for p_name,p_index in zip(param_map[eq],param_indices[eq])})
                                for p in m.parameters:
                                    if p not in m.par_values[ds]:
                                        m.par_values[ds][p] = 1.0
                                # Save this successful fit:
                                self.fit_par[model_key][ds].append(deepcopy(m.par_values[ds]))
                            success = True
                    if not success:
                        # If fit is not succesful, fit only parameters and keep x0 constant.
                        guess = np.asarray(df_fit_par, dtype=float64)
                        # Build SSE integral function
                        sse_fun = make_sse_function_from_ode(ODE, t_eval = this_t, x0_fixed=x0, param_fixed=p0,
                                                        optimize_x0=False, optimize_params=True, observed=xmat, verbose=verbose)
                        # Optimize free parameters for init guess
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore", RuntimeWarning)
                                res = minimize(sse_fun, x0=guess, method='L-BFGS-B')
                        except Exception as e:
                            if verbose:
                                print(f"Fit failed. Error: {e}")
                                print('guess (not success)', guess)
                            res = None
                        success = False
                        if res is not None or hasattr(res, "x"):
                            if verbose:
                                print(f"\n Best result: fun={res.fun:.4g}, x={res.x}")
                            
                            # If optimization is a success save parameters and goto final SSE
                            x_opt = np.asarray(res.x, dtype=float64)
                            # Here x0 is held fixed (optimize_x0=False), so x_opt holds
                            # ONLY the parameters. Slicing it as [x0, params] (as the branch
                            # above correctly does) drops parameters -- an IndexError when
                            # there are fewer parameters than equations, and otherwise a
                            # silent mix-up of parameters and initial conditions.
                            if x_opt.shape == (len(p0),) and np.all(np.isfinite(x_opt)):
                                pars = x_opt
                                self.fit_x0[model_key][ds]=deepcopy(x0)
                                self.fit_par[model_key][ds]=[]
                                for eq,m in enumerate(self.couplings):
                                    m.x0_values[ds]= deepcopy(x0)
                                    m.par_values[ds]= deepcopy({ p_name : pars[p_index] for p_name,p_index in zip(param_map[eq],param_indices[eq])})
                                    for p in m.parameters:
                                        if p not in m.par_values[ds]:
                                            m.par_values[ds][p] = 1.0
                                    # Save this successful fit:
                                    self.fit_par[model_key][ds].append(deepcopy(m.par_values[ds]))
                                success = True
                        if not success:
                            # Everithing falied
                            self.fit_x0[model_key][ds]=deepcopy(self.x0_values[ds])
                            self.fit_par[model_key][ds]=[]
                            for eq,m in enumerate(self.couplings):
                                self.fit_par[model_key][ds].append(deepcopy(m.par_values[ds]))
                                for p in m.parameters:
                                    m.par_values[ds][p] = 1.0
                del xmat, this_x, this_t,dxmat,this_dx,this_xhat,xhatmat,df_fit_par,res,sse_fun

        # Sum of squared errors
        self.sse = {}
        n_eq = len(self.couplings)
        for ds in self.x:
            try:
                this_x = self.x[ds].iloc[:, :n_eq]
                xmat = this_x.to_numpy(dtype=float64)
                this_t = self.t[ds].to_numpy(dtype=float64)
                if len(flat_params) > 0:
                    pars=[]
                    for eq, m in enumerate(self.couplings):
                        pars += [m.par_values[ds][p] for p in param_map[eq]]
                    pars = np.array(pars, dtype=np.float64)
                else:
                    pars = np.asarray([], dtype=float64)
    
                # Build SSE with x0 and params fixed to fitted values.
                sse_fun = make_sse_function_from_ode(ODE, t_eval = this_t, x0_fixed=self.x0_values[ds], param_fixed=pars,
                                                        optimize_x0=False, optimize_params=False, observed=xmat, per_component=True, verbose=verbose)
                
                sse = sse_fun(None)
                if np.all(np.isfinite(sse)):
                    self.sse[ds] = sse
                else:
                    if verbose:
                        print("> Cannot calculate SSE for %s(1): inf" % self)
                    self.sse[ds] = np.full(n_eq, np.inf)
            except Exception as e:
                if True:
                    print("> Cannot calculate SSE for %s(2): inf" % self)
                    print(e)
                    print(traceback.format_exc())
                self.sse[ds] = np.full(n_eq, np.inf)
        # Done
        del ODE, xmat, this_x, this_t, param_map,param_indices,flat_params
        return self.sse

    # -------------------------------------------------------------------------
    def get_bic(self, reset=False, fit=True, verbose=False):
        """Calculate the Bayesian information criterion (BIC) of the current expression, given the data. If reset==False, the value of self.bic will not be updated (by default, it will)."""
        sse = self.get_sse(fit=fit, verbose=verbose)
        if not (isinstance(sse, dict) and 'd0' in sse):
            print(sse,self.sse)
            raise KeyError(f"Expected a dictionary containing key 'd0'. sse:{sse}")
        

        # Calculate the BIC
        BIC = 0.0
        for eq,m in enumerate(self.couplings):
            parameters = set([p.value for p in m.ets[0] if p.value in m.parameters])
            k = 2 + len(parameters)
            for ds in self.x:
                n = len(self.x[ds])
                BIC += (k - n) * np.log(n) + n * (np.log(2.0 * np.pi) + np.log(sse[ds][eq]) + 1)
        if reset == True:
            for tree in self.couplings:
                tree.bic = BIC
        if verbose:
            print("BIC", BIC, sse, parameters)
        return BIC

    # -------------------------------------------------------------------------
    def get_energy(self, bic=False, reset=False, verbose=False):
        """Calculate the "energy" of a given formula, that is, approximate minus log-posterior of the formula given the data (the approximation coming from the use of the BIC instead of the exactly integrated likelihood)."""
        # Contribtution of the data (recalculating BIC if necessary)
        if bic == True:
            EB = self.get_bic(reset=reset, verbose=verbose) / 2.0
        else:
            EB = self.bic / 2.0
        # Contribution from the prior
        EP = 0.0
        # Here I add the Prior of the couples equations
        for coupling in self.couplings:
            for op, nop in list(coupling.nops.items()):
                try:
                    EP += self.prior_par["Nopi_%s" % op] * nop
                except KeyError:
                    pass
                try:
                    EP += self.prior_par["Nopi2_%s" % op] * nop**2
                except KeyError:
                    pass
        # Reset the value, if necessary
        if reset:
            for tree in self.couplings:
                tree.EB = EB
                tree.EP = EP
                tree.E = EB + EP
        # Done
        if verbose:
            print("GEner", EB + EP, EB, EP)
        return EB + EP, EB, EP

    # -------------------------------------------------------------------------
    def update_representative(self, verbose=False):
        """Check if we've seen this formula before, either in its current form
        or in another form.

        *If we haven't seen it, save it and return 1.

        *If we have seen it and this IS the representative, just return 0.

        *If we have seen it and this is not the representative, return -1. The
        representative is never replaced once set, even by a lower-energy variant.

        """
        # Check for canonical representative
        canonical = []
        for tree in self.couplings:
            canonical.append(tree.canonical(verbose=verbose))
        canonical = tuple(canonical)
        # Check that the canonical don't contain infinity or complex (zoo) or NaN
        pattern = re.compile(r'\b(zoo|oo|-oo|nan)\b')
        if any(pattern.search(s) for s in canonical):
            print('Warning: Invalid model ',canonical)
            return -1 # Discard this expression
        try:  # We've seen this canonical before!
            rep, rep_energy, rep_par_values = self.representative[canonical]
        except KeyError:  # Never seen this canonical formula before:
            # save it and return 1
            self.get_bic(reset=True, fit=True, verbose=verbose)
            new_energy = self.get_energy(bic=False, verbose=verbose) #CHECK THIS! reset=True?
            if canonical not in list(self.representative.keys()):
                self.representative[canonical] = {}
            self.representative[canonical] = (
                tuple(str(m) for m in self.couplings),
                new_energy,
                deepcopy(self.par_values.copy()),
            )
            return 1

        # If we've seen this canonical before, check if the
        # representative needs to be updated
        if rep == tuple(str(m) for m in self.couplings):  # This IS the representative: return 0
            return 0
        else:
            # A structure whose canonical form has been seen before is never promoted to
            # representative, even if its energy is lower: return -1.
            return -1

    # -------------------------------------------------------------------------
    def dE_et(self, target, new, verbose=False):
        """Calculate the energy change associated to the replacement of one ET
        by another, both of arbitrary order. "target" is a Node() and "new" is
        a tuple [node_value, [list, of, offspring, values]].

        """
        dEB, dEP = 0.0, 0.0

        # Some terms of the acceptance (number of possible move types
        # from initial and final configurations), as well as checking
        # if the tree is canonically acceptable.

        # number of possible move types from initial
        nif = sum(
            [
                int(len(self.ets[oi]) > 0 and (self.size + of - oi) <= self.max_size)
                for oi, of in self.move_types
            ]
        )
        # replace
        old = [target.value, [o.value for o in target.offspring]]
        old_bic, old_sse, old_energy = self.bic, deepcopy(self.sse), self.E
        old_par_values = deepcopy([m.par_values for m in self.couplings])
        old_x0_values = deepcopy(self.x0_values)
        #
        added = self.et_replace(target, new, update_gof=False, verbose=verbose)
        # number of possible move types from final
        nfi = sum(
            [
                int(len(self.ets[oi]) > 0 and (self.size + of - oi) <= self.max_size)
                for oi, of in self.move_types
            ]
        )
        # check/update canonical representative
        rep_res = self.update_representative(verbose=verbose)
        if rep_res == -1:
            # this formula is forbidden
            self.et_replace(added, old, update_gof=False, verbose=verbose)
            for eq,m in enumerate(self.couplings):
                m.bic = old_bic
                m.E = old_energy
                m.sse = old_sse
                m.par_values = old_par_values[eq]
                m.x0_values = old_x0_values
            return (
                np.inf,
                np.inf,
                np.inf,
                deepcopy(self.par_values.copy()),
                deepcopy(self.x0_values.copy()),
                nif,
                nfi,
            )
        # leave the whole thing as it was before the back & fore
        self.et_replace(added, old, update_gof=False, verbose=verbose)
        for eq,m in enumerate(self.couplings):
            m.bic = old_bic
            m.E = old_energy
            m.sse = old_sse
            m.par_values = old_par_values[eq]
            m.x0_values = old_x0_values
        # Prior: change due to the numbers of each operation
        try:
            dEP -= self.prior_par["Nopi_%s" % target.value]
        except KeyError:
            pass
        try:
            dEP += self.prior_par["Nopi_%s" % new[0]]
        except KeyError:
            pass
        try:
            dEP += self.prior_par["Nopi2_%s" % target.value] * (
                (self.nops[target.value] - 1) ** 2 - (self.nops[target.value]) ** 2
            )
        except KeyError:
            pass
        try:
            dEP += self.prior_par["Nopi2_%s" % new[0]] * (
                (self.nops[new[0]] + 1) ** 2 - (self.nops[new[0]]) ** 2
            )
        except KeyError:
            pass

        # Data
        if not list(self.x.values())[0].empty:
            bicOld = self.bic
            EOld = self.E
            sseOld = deepcopy(self.sse)
            par_valuesOld = deepcopy([m.par_values for m in self.couplings])
            x0_valuesOld = deepcopy(self.x0_values)
            #
            old = [target.value, [o.value for o in target.offspring]]
            # replace
            added = self.et_replace(target, new, update_gof=True, verbose=verbose)
            bicNew = self.bic
            par_valuesNew = deepcopy([m.par_values for m in self.couplings])
            x0_valuesNew = deepcopy(self.x0_values)
            if verbose:
                print('Model update',(bicNew - bicOld) / 2.0)
                print([str(c) for c in self.couplings])
            # leave the whole thing as it was before the back & fore
            self.et_replace(added, old, update_gof=False, verbose=verbose)
            for eq,m in enumerate(self.couplings):
                m.bic = bicOld
                m.E = EOld
                m.sse = deepcopy(sseOld)
                m.par_values = par_valuesOld[eq]
                m.x0_values = x0_valuesOld
            #
            dEB += (bicNew - bicOld) / 2.0
        else:
            par_valuesNew = deepcopy([m.par_values for m in self.couplings])
            x0_valuesNew = deepcopy(self.x0_values)
        # Done
        if not np.isfinite(self.E):
            print('de_et inf energy (2)',self.E,self.bic)
        try:
            dEB = float(dEB)
            dEP = float(dEP)
            dE = dEB + dEP
        except Exception as e:
            if verbose:
                print("dE_et", e)
            dEB, dEP, dE = np.inf, np.inf, np.inf
        return dE, dEB, dEP, par_valuesNew, x0_valuesNew, nif, nfi

    # -------------------------------------------------------------------------
    def dE_lr(self, target, new, verbose=False):
        """Calculate the energy change associated to a long-range move (the replacement of the value of a node. "target" is a Node() and "new" is a node_value."""
        dEB, dEP = 0.0, 0.0
        par_valuesNew = deepcopy([m.par_values for m in self.couplings])
        x0_valuesNew = deepcopy(self.x0_values.copy())

        if target.value != new:

            # Check if the new tree is canonically acceptable.
            old = target.value
            old_bic, old_sse, old_energy = self.bic, deepcopy(self.sse), self.E
            old_par_values = deepcopy([m.par_values for m in self.couplings])
            old_x0_values = deepcopy(self.x0_values)
            #
            target.value = new
            try:
                self.nops[old] -= 1
                self.nops[new] += 1
            except KeyError:
                pass
            # check/update canonical representative
            rep_res = self.update_representative(verbose=verbose)
            if rep_res == -1:
                # this formula is forbidden
                target.value = old
                try:
                    self.nops[old] += 1
                    self.nops[new] -= 1
                except KeyError:
                    pass
                for eq,m in enumerate(self.couplings):
                    m.bic = old_bic
                    m.E = old_energy
                    m.sse = old_sse
                    m.par_values = old_par_values[eq]
                    m.x0_values = old_x0_values
                #
                return np.inf, np.inf, np.inf, None, None
            # leave the whole thing as it was before the back & fore
            target.value = old
            try:
                self.nops[old] += 1
                self.nops[new] -= 1
            except KeyError:
                pass
            for eq,m in enumerate(self.couplings):
                m.bic = old_bic
                m.E = old_energy
                m.sse = old_sse
                m.par_values = old_par_values[eq]
                m.x0_values = old_x0_values
            
            # Prior: change due to the numbers of each operation
            try:
                dEP -= self.prior_par["Nopi_%s" % target.value]
            except KeyError:
                pass
            try:
                dEP += self.prior_par["Nopi_%s" % new]
            except KeyError:
                pass
            try:
                dEP += self.prior_par["Nopi2_%s" % target.value] * (
                    (self.nops[target.value] - 1) ** 2 - (self.nops[target.value]) ** 2
                )
            except KeyError:
                pass
            try:
                dEP += self.prior_par["Nopi2_%s" % new] * (
                    (self.nops[new] + 1) ** 2 - (self.nops[new]) ** 2
                )
            except KeyError:
                pass

            # Data
            if not list(self.x.values())[0].empty:
                bicOld = self.bic
                sseOld = deepcopy(self.sse)
                par_valuesOld = deepcopy([m.par_values for m in self.couplings])
                x0_valuesOld = deepcopy(self.x0_values)
                #
                old = target.value
                target.value = new
                bicNew = self.get_bic(reset=True, fit=True, verbose=verbose)
                par_valuesNew = deepcopy([m.par_values for m in self.couplings])
                x0_valuesNew = deepcopy(self.x0_values)
                if verbose:
                    print('Model update',(bicNew - bicOld) / 2.0)
                    print([str(c) for c in self.couplings])
                # leave the whole thing as it was before the back & fore
                target.value = old
                for eq,m in enumerate(self.couplings):
                    m.bic = bicOld
                    m.sse = deepcopy(sseOld)
                    m.par_values = par_valuesOld[eq]
                    m.x0_values = x0_valuesOld
                #
                dEB += (bicNew - bicOld) / 2.0
            else:
                par_valuesNew = deepcopy([m.par_values for m in self.couplings])
                x0_valuesNew = deepcopy(self.x0_values)
        #else:
        # Done
        if not np.isfinite(self.E):
            print('de_lr inf energy (2)',self.E,self.bic)
        try:
            dEB = float(dEB)
            dEP = float(dEP)
            dE = dEB + dEP
            return dE, dEB, dEP, par_valuesNew, x0_valuesNew
        except Exception as e:
            if verbose:
                print("dE_lr", e)
            return np.inf, np.inf, np.inf, None, None

    # -------------------------------------------------------------------------
    def dE_rr(self, rr=None, verbose=False):
        """Calculate the energy change associated to a root replacement move. If rr==None, then it returns the energy change associated to pruning the root; otherwise, it returns the dE associated to adding the root replacement "rr"."""
        dEB, dEP = 0.0, 0.0

        # Root pruning
        if rr == None:
            if not self.is_root_prunable():
                return (
                    np.inf,
                    np.inf,
                    np.inf,
                    deepcopy(self.par_values.copy()),
                    deepcopy(self.x0_values.copy()),
                )

            # Check if the new tree is canonically acceptable.
            # replace
            old_bic, old_sse, old_energy = self.bic, deepcopy(self.sse), self.E
            old_par_values = deepcopy([m.par_values for m in self.couplings])
            old_x0_values = deepcopy(self.x0_values)
            #
            oldrr = [self.root.value, [o.value for o in self.root.offspring[1:]]]
            self.prune_root(update_gof=False, verbose=verbose)
            # check/update canonical representative
            rep_res = self.update_representative(verbose=verbose)
            if rep_res == -1:
                # this formula is forbidden
                self.replace_root(rr=oldrr, update_gof=False, verbose=verbose)
                for eq,m in enumerate(self.couplings):
                    m.bic = old_bic
                    m.E = old_energy
                    m.sse = old_sse
                    m.par_values = old_par_values[eq]
                    m.x0_values = old_x0_values
                #
                return (
                    np.inf,
                    np.inf,
                    np.inf,
                    deepcopy(self.par_values.copy()),
                    deepcopy(self.x0_values.copy()),
                )
            # leave the whole thing as it was before the back & fore
            self.replace_root(rr=oldrr, update_gof=False, verbose=verbose)
            for eq,m in enumerate(self.couplings):
                m.bic = old_bic
                m.E = old_energy
                m.sse = old_sse
                m.par_values = old_par_values[eq]
                m.x0_values = old_x0_values
            #
            # Prior: change due to the numbers of each operation
            dEP -= self.prior_par["Nopi_%s" % self.root.value]
            try:
                dEP += self.prior_par["Nopi2_%s" % self.root.value] * (
                    (self.nops[self.root.value] - 1) ** 2
                    - (self.nops[self.root.value]) ** 2
                )
            except KeyError:
                pass

            # Data correction
            if not list(self.x.values())[0].empty:
                bicOld = self.bic
                sseOld = deepcopy(self.sse)
                par_valuesOld = deepcopy([m.par_values for m in self.couplings])
                x0_valuesOld = deepcopy(self.x0_values)
                #
                oldrr = [self.root.value, [o.value for o in self.root.offspring[1:]]]
                # replace
                self.prune_root(update_gof=False, verbose=verbose)
                bicNew = self.get_bic(reset=True, fit=True, verbose=verbose)
                par_valuesNew = deepcopy([m.par_values for m in self.couplings])
                x0_valuesNew = deepcopy(self.x0_values)
                if verbose:
                    print('Model update',(bicNew - bicOld) / 2.0)
                    print([str(c) for c in self.couplings])
                # leave the whole thing as it was before the back & fore
                self.replace_root(rr=oldrr, update_gof=False, verbose=verbose)
                for eq,m in enumerate(self.couplings):
                    m.bic = bicOld
                    m.sse = deepcopy(sseOld)
                    m.par_values = par_valuesOld[eq]
                    m.x0_values = x0_valuesOld
                #
                dEB += (bicNew - bicOld) / 2.0
            else:
                par_valuesNew = deepcopy([m.par_values for m in self.couplings])
                x0_valuesNew = deepcopy(self.x0_values)
            # Done
            if not np.isfinite(self.E):
                print('de_rr inf energy (1)',self.E,self.bic)
            try:
                dEB = float(dEB)
                dEP = float(dEP)
                dE = dEB + dEP
            except Exception as e:
                if verbose:
                    print("dE_rr", e)
                dEB, dEP, dE = np.inf, np.inf, np.inf
            return dE, dEB, dEP, par_valuesNew, x0_valuesNew

        # Root replacement
        else:
            # Check if the new tree is canonically acceptable.
            # replace
            old_bic, old_sse, old_energy = self.bic, deepcopy(self.sse), self.E
            old_par_values = deepcopy([m.par_values for m in self.couplings])
            old_x0_values = deepcopy(self.x0_values)
            #
            newroot = self.replace_root(rr=rr, update_gof=False, verbose=verbose)
            if newroot == None:  # Root cannot be replaced (due to max_size)
                return (
                    np.inf,
                    np.inf,
                    np.inf,
                    deepcopy(self.par_values.copy()),
                    deepcopy(self.x0_values.copy()),
                )
            # check/update canonical representative
            rep_res = self.update_representative(verbose=verbose)
            if rep_res == -1:
                # this formula is forbidden
                self.prune_root(update_gof=False, verbose=verbose)
                for eq,m in enumerate(self.couplings):
                    m.bic = old_bic
                    m.E = old_energy
                    m.sse = old_sse
                    m.par_values = old_par_values[eq]
                    m.x0_values = old_x0_values
                #
                return (
                    np.inf,
                    np.inf,
                    np.inf,
                    deepcopy(self.par_values.copy()),
                    deepcopy(self.x0_values.copy()),
                )
            # leave the whole thing as it was before the back & fore
            self.prune_root(update_gof=False, verbose=verbose)
            for eq,m in enumerate(self.couplings):
                m.bic = old_bic
                m.E = old_energy
                m.sse = old_sse
                m.par_values = old_par_values[eq]
                m.x0_values = old_x0_values
            #
            # Prior: change due to the numbers of each operation
            dEP += self.prior_par["Nopi_%s" % rr[0]]
            try:
                dEP += self.prior_par["Nopi2_%s" % rr[0]] * (
                    (self.nops[rr[0]] + 1) ** 2 - (self.nops[rr[0]]) ** 2
                )
            except KeyError:
                pass

            # Data
            if not list(self.x.values())[0].empty:
                bicOld = self.bic
                sseOld = deepcopy(self.sse)
                par_valuesOld = deepcopy([m.par_values for m in self.couplings])
                x0_valuesOld = deepcopy(self.x0_values)
                # replace
                newroot = self.replace_root(rr=rr, update_gof=False, verbose=verbose)
                if newroot == None:
                    return np.inf, np.inf, np.inf, self.par_values.copy(), self.x0_values.copy()
                bicNew = self.get_bic(reset=True, fit=True, verbose=verbose)
                par_valuesNew = deepcopy([m.par_values for m in self.couplings])
                x0_valuesNew = deepcopy(self.x0_values)
                if verbose:
                    print('Model update',(bicNew - bicOld) / 2.0)
                    print([str(c) for c in self.couplings])
                # leave the whole thing as it was before the back & fore
                self.prune_root(update_gof=False, verbose=verbose)
                for eq,m in enumerate(self.couplings):
                    m.bic = bicOld
                    m.sse = deepcopy(sseOld)
                    m.par_values = par_valuesOld[eq]
                    m.x0_values = x0_valuesOld
                #
                dEB += (bicNew - bicOld) / 2.0
            else:
                par_valuesNew = deepcopy([m.par_values for m in self.couplings])
                x0_valuesNew = deepcopy(self.x0_values)
            # Done
            if not np.isfinite(self.E):
                print('de_rr inf energy (2)',self.E,self.bic)
            try:
                dEB = float(dEB)
                dEP = float(dEP)
                dE = dEB + dEP
            except Exception as e:
                if verbose:
                    print("dE_rr", e)
                dEB, dEP, dE = np.inf, np.inf, np.inf
            return dE, dEB, dEP, par_valuesNew, x0_valuesNew

    # -------------------------------------------------------------------------
    def mcmc_step(self, verbose=False, p_rr=0.05, p_long=0.45):
        """Make a single MCMC step."""
        verbose = False
        if not np.isfinite(self.E):
            print("#" * 20)
            print("Debug before MCMC step",self.BT)
            print([str(c) for c in self.couplings])
            print("E", self.E, "EB", self.EB, "EP", self.EP)
            print("BIC", self.bic)
            print(self.par_values)
            print("%")
        elif verbose == True:
            print('Initial model')
            print([str(c) for c in self.couplings])
        topDice = random()
        # Root replacement move
        if topDice < p_rr:
            if random() < 0.5:
                if verbose:
                    print("p_pr")
                # Try to prune the root
                dE, dEB, dEP, par_valuesNew, x0_valuesNew = self.dE_rr(
                    rr=None, verbose=verbose
                )
                if -dEB / self.BT - dEP / self.PT > 300:
                    paccept = 1
                else:
                    paccept = np.exp(-dEB / self.BT - dEP / self.PT) / float(
                        self.num_rr
                    )
                dice = random()
                if dice < paccept:
                    # Accept move
                    self.prune_root(update_gof=False, verbose=verbose)
                    for eq,m in enumerate(self.couplings):
                        m.par_values = par_valuesNew[eq]
                        m.x0_values = x0_valuesNew
                    self.get_bic(reset=True, fit=False, verbose=verbose)
                    self.get_energy(reset=True)
                    if verbose:
                        print("Accepted move (pr)")
                        print("dE", dE, "dEB", dEB, "dEP", dEP)
                        print(self.par_values)
                    if not np.isfinite(dE) or not np.isfinite(dEB) or not np.isfinite(dEP):
                        print("#" * 20)
                        print("Debug p_pr")
                        print([str(c) for c in self.couplings])
                        print("E", self.E, "EB", self.EB, "EP", self.EP)
                        print("dE", dE, "dEB", dEB, "dEP", dEP)
                        print("BIC", self.bic)
                        print(paccept)
                        print("#" * 20)
                    if not np.isfinite(self.E):
                        print('accepted p_pr E inf',self.E,self.bic)
                        
            else:
                # Try to replace the root
                if verbose:
                    print("p_rr")
                newrr = choice(self.rr_space)
                dE, dEB, dEP, par_valuesNew, x0_valuesNew = self.dE_rr(
                    rr=newrr, verbose=verbose
                )
                if self.num_rr > 0 and -dEB / self.BT - dEP / self.PT > 0:
                    paccept = 1.0
                elif self.num_rr == 0:
                    paccept = 0.0
                else:
                    paccept = self.num_rr * np.exp(-dEB / self.BT - dEP / self.PT)
                dice = random()
                if dice < paccept:
                    # Accept move
                    self.replace_root(rr=newrr, update_gof=False, verbose=verbose)
                    for eq,m in enumerate(self.couplings):
                        m.par_values = par_valuesNew[eq]
                        m.x0_values = x0_valuesNew
                    self.get_bic(reset=True, fit=False, verbose=verbose)
                    self.get_energy(reset=True)
                    if verbose:
                        print("Accepted move (rr)")
                        print("dE", dE, "dEB", dEB, "dEP", dEP)
                        print(self.par_values)
                    if not np.isfinite(dE) or not np.isfinite(dEB) or not np.isfinite(dEP):
                        print("#" * 20)
                        print("Debug p_rr")
                        print([str(c) for c in self.couplings])
                        print("E", self.E, "EB", self.EB, "EP", self.EP)
                        print("dE", dE, "dEB", dEB, "dEP", dEP)
                        print("BIC", self.bic)
                        print(paccept)
                        print("#" * 20)
                    if not np.isfinite(self.E):
                        print('accepted p_rr E inf',self.E,self.bic)

        # Long-range move
        elif topDice < (p_rr + p_long):
            if verbose:
                print("p_lr")
            # Choose a random node in the tree, and a random new operation
            target = choice(self.nodes)
            nready = False
            while not nready:
                if len(target.offspring) == 0:
                    new = choice(self.variables + self.parameters)
                    nready = True
                else:
                    new = choice(list(self.ops.keys()))
                    if self.ops[new] == self.ops[target.value]:
                        nready = True
            dE, dEB, dEP, par_valuesNew, x0_valuesNew = self.dE_lr(
                target, new, verbose=verbose
            )
            try:
                paccept = np.exp(-dEB / self.BT - dEP / self.PT)
            except Exception as e:
                if verbose:
                    print("mcmc step", e)
                if (dEB / self.BT + dEP / self.PT) < 0:
                    paccept = 1.0
            # Accept move, if necessary
            dice = random()
            if dice < paccept:
                # update number of operations
                if target.offspring != []:
                    self.nops[target.value] -= 1
                    self.nops[new] += 1
                # move
                target.value = new
                # recalculate distinct parameters
                self.dist_par = list(
                    set([n.value for n in self.ets[0] if n.value in self.parameters])
                )
                self.n_dist_par = len(self.dist_par)
                # update others
                for eq,m in enumerate(self.couplings):
                    m.par_values = par_valuesNew[eq]
                    m.x0_values = x0_valuesNew
                self.get_bic(reset=True, fit=False, verbose=verbose)
                self.get_energy(reset=True)
                if verbose:
                    print("Accepted move (lr)")
                    print("dE", dE, "dEB", dEB, "dEP", dEP)
                    print(self.par_values)
                if not np.isfinite(dE) or not np.isfinite(dEB) or not np.isfinite(dEP):
                        print("#" * 20)
                        print("Debug p_lr")
                        print([str(c) for c in self.couplings])
                        print("E", self.E, "EB", self.EB, "EP", self.EP)
                        print("dE", dE, "dEB", dEB, "dEP", dEP)
                        print("BIC", self.bic)
                        print(paccept)
                        print("#" * 20)
                if not np.isfinite(self.E):
                        print('accepted p_lr E inf',self.E,self.bic)
                        for eq,m in enumerate(self.couplings):
                            print(m.par_values)
                            print(m.x0_values)
                        self.get_bic(reset=True, fit=True, verbose=True)
                        self.get_energy(reset=True)
                        print(self.E,self.bic,self.EB,self.EP)
                        for eq,m in enumerate(self.couplings):
                            print(m.par_values)
                            print(m.x0_values)
        # Elementary tree (short-range) move
        else:
            if verbose:
                print("p_sr")
                print("initial pars", self.par_values)
            # Choose a feasible move (doable and keeping size<=max_size)
            while True:
                oini, ofin = choice(self.move_types)
                if len(self.ets[oini]) > 0 and (
                    self.size - oini + ofin <= self.max_size
                ):
                    break
            # target and new ETs
            target = choice(self.ets[oini])
            new = choice(self.et_space[ofin])
            # omegai and omegaf
            omegai = len(self.ets[oini])
            omegaf = len(self.ets[ofin]) + 1
            if ofin == 0:
                omegaf -= oini
            if oini == 0 and target.parent in self.ets[ofin]:
                omegaf -= 1
            # size of et_space of each type
            si = len(self.et_space[oini])
            sf = len(self.et_space[ofin])
            # Probability of acceptance
            dE, dEB, dEP, par_valuesNew, x0_valuesNew, nif, nfi = self.dE_et(
                target, new, verbose=verbose
            )
            if verbose:
                print("after dE pars", self.par_values)
            try:
                paccept = (
                    float(nif) * omegai * sf * np.exp(-dEB / self.BT - dEP / self.PT)
                ) / (float(nfi) * omegaf * si)
            except Exception as e:
                if verbose:
                    print("mcmc step", e)
                if (dEB / self.BT + dEP / self.PT) < -200:
                    paccept = 1.0
            # Accept / reject
            dice = random()
            if dice < paccept:
                # Accept move
                self.et_replace(target, new, update_gof=False, verbose=verbose)
                for eq,m in enumerate(self.couplings):
                    m.par_values = par_valuesNew[eq]
                    m.x0_values = x0_valuesNew
                self.get_bic(reset=True, fit=False, verbose=verbose)
                self.get_energy(reset=True)
                if verbose:
                    print("Accepted move (sr)")
                    print("dE", dE, "dEB", dEB, "dEP", dEP)
                    print(self.par_values)
                if not np.isfinite(dE) or not np.isfinite(dEB) or not np.isfinite(dEP):
                        print("#" * 20)
                        print("Debug p_sr")
                        print([str(c) for c in self.couplings])
                        print("E", self.E, "EB", self.EB, "EP", self.EP)
                        print("dE", dE, "dEB", dEB, "dEP", dEP)
                        print("BIC", self.bic)
                        print(paccept)
                        print("#" * 20)
                if not np.isfinite(self.E):
                        print('accepted p_et E inf',self.E,self.bic)
        
        # Done
        if not np.isfinite(self.E):
            print("%")
            print("Debug after MCMC step",self.BT)
            print([str(c) for c in self.couplings])
            print("E", self.E, "EB", self.EB, "EP", self.EP)
            print("dE", dE, "dEB", dEB, "dEP", dEP)
            print("BIC", self.bic)
            print(self.par_values)
            self.get_bic(reset=True, fit=True, verbose=verbose)
            self.get_energy(reset=True)
            print("Refit: E", self.E, "EB", self.EB, "EP", self.EP)
            print("#" * 20)
        elif verbose == True:
            print('Final model')
            print([str(c) for c in self.couplings])
        return

    # -------------------------------------------------------------------------
    def mcmc(
        self,
        tracefn="trace.dat",
        progressfn="progress.dat",
        write_files=True,
        reset_files=True,
        burnin=2000,
        thin=10,
        samples=10000,
        verbose=False,
        progress=True,
    ):
        """Sample the space of formula trees using MCMC, and write the trace and some progress information to files (unless write_files is False)."""
        self.get_energy(reset=True, verbose=verbose)

        # Burnin
        if progress:
            sys.stdout.write("# Burning in\t")
            sys.stdout.write("[%s]" % (" " * 50))
            sys.stdout.flush()
            sys.stdout.write("\b" * (50 + 1))
        for i in range(burnin):
            self.mcmc_step(verbose=verbose)
            if progress and (i % (burnin / 50) == 0):
                sys.stdout.write("=")
                sys.stdout.flush()
        # Sample
        if write_files:
            if reset_files:
                tracef = open(tracefn, "w")
                progressf = open(progressfn, "w")
            else:
                tracef = open(tracefn, "a")
                progressf = open(progressfn, "a")
        if progress:
            sys.stdout.write("\n# Sampling\t")
            sys.stdout.write("[%s]" % (" " * 50))
            sys.stdout.flush()
            sys.stdout.write("\b" * (50 + 1))
        for s in range(samples):
            for i in range(thin):
                self.mcmc_step(verbose=verbose)
            if progress and (s % (samples / 50) == 0):
                sys.stdout.write("=")
                sys.stdout.flush()
            if write_files:
                json.dump(
                    [
                        s,
                        float(self.bic),
                        float(self.E),
                        str(self.get_energy(verbose=verbose)),
                        str(self),
                        self.par_values,
                    ],
                    tracef,
                )
                tracef.write("\n")
                tracef.flush()
                progressf.write("%d %lf %lf\n" % (s, self.E, self.bic))
                progressf.flush()
        # Done
        if progress:
            sys.stdout.write("\n")
        return

    # -------------------------------------------------------------------------
    def predict(self, x,verbose = False):
        """Calculate the value of the formula at the given data x. The data x
        must have the same format as the training data and, in particular, it
        it must specify to which dataset the test data belongs, if multiple
        datasets where used for training.

        """
        if isinstance(x, pd.DataFrame):
            this_x = {"d0": x}
            input_type = "df"
        elif isinstance(x, dict):
            this_x = x
            input_type = "dict"
        else:
            raise TypeError("x must be either a dict or a pandas.DataFrame")

        ODE, param_map, param_indices, flat_params = self.build_vectorial_ODE(verbose)
        # Loop over datasets
        predictions = {}
        for ds in this_x:
            # Prepare variables and parameters
            xmat = this_x[ds].iloc[:, :len(self.couplings)].to_numpy(dtype=float64)
            if len(flat_params) > 0:
                pars=[]
                for eq, m in enumerate(self.couplings):
                    pars += [m.par_values[ds][p] for p in param_map[eq]]
                pars = np.array(pars, dtype=np.float64)
            else:
                pars = np.asarray([], dtype=float64)
            # Predict
            try:
                prediction = np.array([ODE(np.concatenate([xmat[i], pars])) for i in range(len(xmat))])
            except Exception as e:
                print("Error predict", e)
                # Do it point by point
                prediction = [np.nan for i in range(len(xmat))]
            predictions[ds] = pd.DataFrame(prediction,columns=this_x[ds].columns[:len(self.couplings)])

        if input_type == "df":
            return predictions["d0"]
        else:
            return predictions

    def integrate(self, t,verbose = False):
        """Calculate the value of the formula at the given data x. The data x
        must have the same format as the training data and, in particular, it
        it must specify to which dataset the test data belongs, if multiple
        datasets where used for training.

        """
        if isinstance(t, pd.Series):
            this_t = t
            input_type = "s"
        else:
            raise TypeError("x must be pandas.Series")

        ODE, param_map, param_indices, flat_params = self.build_vectorial_ODE(verbose)
        # Loop over datasets
        predictions = {}
        for ds in self.x:
            # Prepare variables and parameters
            tmat = this_t.to_numpy()
            if len(flat_params) > 0:
                pars=[]
                for eq, m in enumerate(self.couplings):
                    pars += [m.par_values[ds][p] for p in param_map[eq]]
                pars = np.array(pars, dtype=np.float64)
            else:
                pars = np.asarray([], dtype=float64)
            # Predict
            try:
                prediction = self.rk4(ODE, tmat, self.x0_values[ds],pars)
                
            except Exception as e:
                print("Integrate error:", e)
                # Do it point by point
                prediction = [[np.nan for j in range(len(self.couplings))] for i in range(len(tmat))]
            predictions[ds] = pd.DataFrame(prediction,columns=self.x[ds].columns[:len(self.couplings)])
        if input_type == "df":
            return predictions["d0"]
        else:
            return predictions

    # -------------------------------------------------------------------------
    def trace_predict(
        self,
        x,
        burnin=1000,
        thin=2000,
        samples=1000,
        tracefn="trace.dat",
        progressfn="progress.dat",
        write_files=True,
        reset_files=True,
        verbose=False,
        progress=True,
    ):
        """Sample the space of formula trees using MCMC, and predict y(x) for each of the sampled formula trees."""
        ypred = {}
        # Burnin
        if progress:
            sys.stdout.write("# Burning in\t")
            sys.stdout.write("[%s]" % (" " * 50))
            sys.stdout.flush()
            sys.stdout.write("\b" * (50 + 1))
        for i in range(burnin):
            self.mcmc_step(verbose=verbose)
            if progress and (i % (burnin / 50) == 0):
                sys.stdout.write("=")
                sys.stdout.flush()
        # Sample
        if write_files:
            if reset_files:
                tracef = open(tracefn, "w")
                progressf = open(progressfn, "w")
            else:
                tracef = open(tracefn, "a")
                progressf = open(progressfn, "a")
        if progress:
            sys.stdout.write("\n# Sampling\t")
            sys.stdout.write("[%s]" % (" " * 50))
            sys.stdout.flush()
            sys.stdout.write("\b" * (50 + 1))

        for s in range(samples):
            for kk in range(thin):
                self.mcmc_step(verbose=verbose)
            # Make prediction
            ypred[s] = self.predict(x)
            # Output
            if progress and (s % (samples / 50) == 0):
                sys.stdout.write("=")
                sys.stdout.flush()
            if write_files:
                json.dump(
                    [
                        s,
                        float(self.bic),
                        float(self.E),
                        float(self.get_energy(verbose=verbose)),
                        str(self),
                        self.par_values,
                    ],
                    tracef,
                )
                tracef.write("\n")
                tracef.flush()
                progressf.write("%d %lf %lf\n" % (s, self.E, self.bic))
                progressf.flush()
        # Done
        if progress:
            sys.stdout.write("\n")
        return pd.DataFrame.from_dict(ypred)

