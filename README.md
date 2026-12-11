# CBOED

## Computational Bayesian Optimal Experimental Design

A Python library for Bayesian optimal experimental design (BOED) in high-dimensional settings, with a focus on sensor placement for ocean models and large-scale inverse problems.

Developed as part of a PhD thesis at [AIRSEA](https://team.inria.fr/airsea/), Inria Grenoble — Université Grenoble Alpes.

---

## Overview

CBOED addresses the problem of finding optimal sensor configurations to maximize information gain about unknown parameters in geophysical models. Given a forward model $G$ and prior uncertainty on parameters $\theta$, the library finds the design $\xi$ that maximizes the **Expected Information Gain (EIG)**:

$$\text{EIG}(\xi) = H(\theta) - \mathbb{E}_y\left[H(\theta \mid y, \xi)\right]$$

The library is built to handle:

- **Linear and nonlinear forward models** — exact analytical solutions for the linear Gaussian case, Monte Carlo estimators for the nonlinear case
- **Goal-oriented design** — when only a quantity of interest $\theta = h(\eta)$ needs to be reconstructed
- **High-dimensional settings** — randomized linear algebra, low-rank representations, and matrix-free operators
- **EIG certification** — certified bounds $\text{EIG}_\text{low} \leq \text{EIG} \leq \text{EIG}_\text{up}$ instead of costly exact computation

---

## Status

Early development — `0.x` means the API is unstable and may change.

|Module|Status|
|---|---|
|`core/` — abstract interfaces, forward models (advection-diffusion, Burgers)|implemented|
|`priors/` — Gaussian process priors, kernels|implemented|
|`likelihood/` — Gaussian likelihood|implemented|
|`inference/` — linear posterior, goal-oriented (QoI) posterior|implemented|
|`criteria/` — EIG, D-optimal, A-optimal|implemented|
|`bounds/` — certified EIG bounds (incremental, conservative), quasi-optimality spectrum|implemented — original contribution|
|`optim/` — greedy design selection (Schur-complement based)|implemented|
|`estimators/` — Laplace, nested Monte Carlo (standard + goal-oriented), VNMC, PCE|implemented|
|`viz/` — reconstruction, spectrum, bounds, design plots|implemented|
|`randomized_nla/` — Rademacher and standard Gaussian probe vectors|foundation|
|`surrogates/` — neural forward surrogates|planned (optional deps only, no code yet)|

---

## Installation

This project uses [pixi](https://pixi.sh) for environment management.

```bash
git clone https://github.com/mohamed495/CBOED.git
cd CBOED
pixi install
```

**Run the test suite:**

```bash
pixi run test-unit    # fast unit tests
pixi run test-all     # full test suite
```

**Check code quality:**

```bash
pixi run lint         # static analysis with ruff
pixi run format       # auto-format with ruff
```

**Build the documentation:**

```bash
pixi run docs
xdg-open docs/_build/index.html
```

---

## Reference case

The library is validated on **Burgers 1D** with a nonlinearity parameter $\lambda \in [0, 1]$:

$$\partial_t u + \lambda\, u\, \partial_x u = \nu\, \partial_{xx} u$$

- $\lambda = 0$ — linear transport, EIG bounds are exact (no gap)
- $\lambda = 1$ — full Burgers, large gap, Monte Carlo estimators required

This provides a continuous control of nonlinearity and serves as the reference benchmark for the entire library.

---

## Requirements

- Python 3.11+
- JAX (CPU by default, GPU via CUDA on cluster)
- See `pyproject.toml` for the full dependency list

Optional (neural surrogates):

```bash
pixi install --environment surrogates
```

### GPU (CUDA cluster, e.g. GRICAD)

No line in `cboed` forces `jax` onto the CPU (`jax_enable_x64` is the only
global config, in `cboed/__init__.py`): installing `jaxlib`'s CUDA build is
enough, no code change needed.

**The GPU setup is committed and shared.** The same `pyproject.toml` and
`pixi.lock` are used on the laptop and on the cluster -- do not edit them
locally on the cluster, or the two copies diverge.

How it works (`pyproject.toml`):

- two named platforms, both `linux-64`: `linux-64-cpu` (no requirement) and
  `linux-64-cuda` (declares `cuda = "12.9"`);
- every CPU environment (`default`, `test`, `dev`, `surrogates`) carries the
  `cpu` feature, restricted to `linux-64-cpu`;
- the `gpu` environment carries the `gpu` feature, restricted to
  `linux-64-cuda`, with `jaxlib==0.10.2` built for CUDA 12.9.

Why it is done this way (tested with pixi 0.71.1):

- As soon as one platform declares CUDA, pixi requires `__cuda` for **every**
  environment that is not explicitly restricted to a CUDA-free platform --
  hence the `cpu` feature. Without it, `pixi install -e test` fails on any
  machine without a GPU.
- The older `system-requirements = { cuda = ... }` table had the same
  platform-wide effect, which is why the GPU setup used to be kept local to
  the cluster. Do not reintroduce it.
- CUDA **12.9**, not 13: CUDA 13 dropped Volta GPUs (Tesla V100, the GPUs of
  GRICAD/Bigfoot). A driver reporting `CUDA Version: 13.0` in `nvidia-smi`
  runs CUDA 12.9 builds fine.

Usage:

```bash
# any machine: CPU environments, as usual
pixi install -e test

# on a GPU node only (the login node has no GPU: pixi refuses with
# "the environment 'gpu' does not support 'linux-64' on this machine")
oarsub -I -l /nodes=1/gpu=1,walltime=01:00:00 --project <your_project>
cd ~/CBOED
pixi install -e gpu
pixi run -e gpu python -c "import jax; print(jax.devices())"   # expect CudaDevice(id=0)
```

On a machine without a GPU, `pixi install -e gpu` failing is expected. To
change the CUDA build, edit both the `cuda = "..."` of `linux-64-cuda` and
the `jaxlib` build string, then run `pixi lock` and commit
(`pixi search -c conda-forge "jaxlib=0.10.2=*cuda*"` lists the builds).

#### Troubleshooting pixi on GRICAD

**`pixi: command not found`.** Check `ls ~/.pixi/bin/pixi`.

- If the file exists, pixi is installed but not on the `PATH`. This is typical
  inside an OAR job, which does not always read `~/.bashrc`. Add
  `export PATH="$HOME/.pixi/bin:$PATH"` to `~/.bashrc` **and** at the top of
  every OAR job script.
- If the file does not exist, install the same version as on the dev machine:
  `curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=v0.71.1 bash`. If the
  login node has no internet access, copy `~/.pixi/bin/pixi` from another
  machine with `scp`.

**`unknown environment 'gpu'`.** The checkout is out of date (older
`pyproject.toml` without the `gpu` environment): update it with `git pull`.

**`The environment directory seems to have moved!`.** pixi environments
store the absolute path they were created in. The same home directory can
appear under different paths depending on the cluster you log in from (for
example `/home/<login>` on Bigfoot and `/home-bigfoot/<login>` seen from
Dahu). Switching between them makes pixi reinstall the environments every
time.

- Always use the checkout from the same cluster and the same path (check
  with `realpath ~/CBOED`), in the terminal **and** in OAR scripts.
- To clean up once, reinstall the environments from the lock file:

  ```bash
  cd ~/CBOED
  rm -rf .pixi/envs        # installed environments only -- keep pixi.lock
  pixi install -e test
  pixi install -e dev
  ```

**`WARN cache ... is on a network/parallel filesystem`.** Harmless: the home
is on a network filesystem, so pixi moves its download cache to `/tmp` for
the run.

**`git status` shows `ahead N` with `Merge branch 'main'` commits.** Commits
were made on the cluster and then merged by `git pull`, so the cluster copy
diverged from GitHub. Avoid committing on the cluster; make changes on the
laptop, push, then `git pull` on the cluster. To realign a diverged cluster
copy, keep a backup branch first, then reset to GitHub (this discards local
commits and uncommitted changes):

```bash
git branch backup-$(date +%F)
git fetch origin
git reset --hard origin/main
```

Example OAR job script:

```bash
#!/bin/bash
#OAR -n cboed
#OAR -l /nodes=1/gpu=1,walltime=04:00:00
#OAR --project <your_project>

export PATH="$HOME/.pixi/bin:$PATH"
cd ~/CBOED
pixi run -e gpu python tutorials/paper_protocol.py --format pdf
```

---

## Project structure

```text
cboed/
├── core/          Forward models (advection-diffusion, Burgers), abstract interfaces
├── priors/        Gaussian process priors, kernels
├── likelihood/    Gaussian likelihood
├── inference/     Linear posterior, goal-oriented (QoI) posterior
├── criteria/      EIG, D-optimal, A-optimal
├── bounds/        Certified EIG bounds (incremental, conservative), quasi-optimality — original contribution
├── optim/         Greedy design selection (Schur-complement based)
├── estimators/    Laplace, nested Monte Carlo (standard + goal-oriented), VNMC, PCE
└── viz/           Reconstruction, spectrum, bounds, design plots
```

`tutorials/` holds the scripts that produce the paper's figures — `paper_protocol.py` is the
main entry point: it sweeps $\lambda$ and the standard/goal-oriented cases, compares the three
diagnostic methods (gradient, affine, affine+NN), and writes the reconstruction, spectrum, and
bound figures used in the manuscript.

### Matrix-free linear operators

`cboed.core.linear_operator.LinearizedOperator` represents a real linear map
with shape `(n_out, n_in)`. Its `matvec(v)` accepts a vector of shape
`(n_in,)`, and `rmatvec(w)` applies the transpose to a vector of shape
`(n_out,)`. The free functions `matmat(operator, V)` and
`rmatmat(operator, W)` apply the map or its transpose to column-stored
vectors: `V` has shape `(n_in, k)` and the result has shape `(n_out, k)`;
`W` has shape `(n_out, k)` and the result has shape `(n_in, k)`. They are
available from `cboed.core.linear_operator`; `cboed.core` does not re-export
its submodule APIs.

`compose(outer, inner)` combines two operators into the map
`outer(inner(v))` and requires `outer.shape[1] == inner.shape[0]`.
`matmat` instead applies one operator to several vector columns; it does not
compose operators.

The current operator API is real-valued and does not support complex-valued
operators. `LinearizedOperator` is not a JAX pytree, so do not pass it as a
dynamic argument to `jax.jit`. It can be captured in a transformed function's
closure or constructed inside that function.

---

## Related work

- Alexanderian et al. (2016) — *A-optimal design for infinite-dimensional Bayesian linear inverse problems*, SIAM
- Halko, Martinsson, Tropp (2011) — *Finding Structure with Randomness*, SIAM Review
- Foster et al. (2019) — *Variational Bayesian Optimal Experimental Design*, NeurIPS
- Spantini et al. (2015) — *Optimal low-rank approximations of Bayesian linear inverse problems*, SIAM

---

## License

To be determined.

---

PhD thesis — AIRSEA, Inria Grenoble · Université Grenoble Alpes
