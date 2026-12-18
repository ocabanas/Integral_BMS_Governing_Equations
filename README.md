# I-BMS: Integral Bayesian Machine Scientist

Code for the paper:

**"Integral Bayesian symbolic regression for optimal discovery of governing equations from scarce and noisy data"**

I-BMS learns systems of ordinary differential equations from time-series data. It builds on the
[Bayesian Machine Scientist](http://dx.doi.org/10.1126/sciadv.aav6971) (BMS), but scores each candidate model
by integrating it and comparing the trajectory to the data.

## Repository structure

```
I-BMS/          Source code
  mcmc_ode.py       Tree class: expression, ODE fit, energy, MCMC moves
  parallel_ode.py   Parallel class: parallel tempering over several temperatures
  fast_rhs.py       Fast evaluation of the ODE right-hand side (numba)
  Prior/            Prior hyperparameters (files by number of variables nv and parameters np)
Examples/       Example notebooks (Lotka-Volterra, Lorenz, Rossler, Van der Pol, ...)
paper/          Scripts and datasets used for the paper results
Tutorial.ipynb  Step-by-step tutorial
```

## Installation

Python 3.12 was used.

```bash
git clone <repository-url>
cd I-BMS
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start

```python
import sys
sys.path += ['I-BMS', 'I-BMS/Prior']
from parallel_ode import Parallel
from fit_prior import read_prior_par

# x: pandas DataFrame with one column per variable
# t: pandas Series with the time points
# dx: [x_smooth, x_dot] smoothed data and derivatives (DataFrames), used as initial guess

pms = Parallel(Ts=Ts, ops=OPS, variables=['x'], parameters=['a0', 'a1', 'a2', 'a3'],
               x=x, t=t, dx=dx, prior_par=prior_par)

for step in range(nsteps):
    pms.mcmc_step()
    for _ in Ts:
        pms.tree_swap()

print(pms.t1, pms.t1.E)
```

For systems with several equations, create one `Parallel` object per equation and link them with
`set_couplings`. See `Tutorial.ipynb` for the full workflow.

## Steps to run

1. Prepare the data: `x` (DataFrame), `t` (Series).
2. Smooth the data and estimate derivatives (e.g. Savitzky-Golay) to get `dx`.
3. Load the prior for your number of variables and parameters from `I-BMS/Prior/`.
4. Define the operators and the temperatures for parallel tempering.
5. Create the `Parallel` objects (one per equation) and couple them.
6. Run the MCMC (`mcmc_step` + `tree_swap`) and keep the model with lowest energy `E`.
7. Integrate the best model and compare it with the data.

## Citation

If you use this code, please cite the paper above and:

Guimera, R. et al. A Bayesian machine scientist to aid in the solution of challenging scientific problems.
Sci. Adv. 6 (5), eaav6971 (2020).

## License

See [LICENSE](LICENSE).
