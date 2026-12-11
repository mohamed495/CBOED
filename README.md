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

(Currently broken -- see "Troubleshooting pixi on GRICAD" below.)

### GPU (CUDA cluster, e.g. GRICAD)

No line in `cboed` forces `jax` onto the CPU (`jax_enable_x64` is the only
global config, in `cboed/__init__.py`) -- placing `jaxlib`'s CUDA build in the
environment is enough, no code change needed. `jax`/`jaxlib` 0.10.2 has a
matching `cuda129` build on `conda-forge`.

**Do this directly on the cluster, not on a machine without a GPU.** pixi
0.71.1 ties CUDA-capable virtual packages (`__cuda`) to the *platform*
(`linux-64`), not to an individual feature or environment: adding a `gpu`
feature with `system-requirements = { cuda = "12.9" }` to this repo's
`pyproject.toml` makes **every** environment on `linux-64` -- including
`test`, used for local dev -- require a CUDA-capable machine to install,
even if that environment never touches `jaxlib-cuda`. Tested and confirmed on
this dev machine (no GPU): `test` stopped installing as soon as that feature
was added, before any GPU-specific dependency was even requested.

Practical consequence: keep the GPU setup **local to the cluster checkout**
(uncommitted change, or a dedicated branch never merged back) rather than in
the shared `pyproject.toml` this laptop also uses:

```bash
# on the cluster, in your checkout
pixi add --feature gpu "jaxlib=0.10.2=cuda129*"
pixi run --environment gpu python -c "import jax; print(jax.devices())"
```

If `nvidia-smi` reports a different driver version than 12.9, adjust the
version constraint (`pixi search -c conda-forge "jaxlib=0.10.2=*cuda*"` lists
the available builds).

The `gpu` environment can only be installed **from a GPU node**, not from the
login node (pixi prints `Skipping environment(s) that do not support the
current platform: gpu` there). Open an interactive job first:

```bash
oarsub -I -l /nodes=1/gpu=1,walltime=01:00:00 --project <your_project>
cd /home-bigfoot/<login>/CBOED
pixi install -e gpu
```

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

**`The environment directory seems to have moved!`.** The home directory is
reachable through two paths (`/home/<login>` and `/home-bigfoot/<login>`), and
pixi environments store the absolute path they were created in. Switching
between the two makes pixi reinstall the environments every time.

- Always work from the same, real path (check with `pwd -P` or
  `realpath ~/CBOED`), in the terminal **and** in OAR scripts.
- To clean up once, reinstall every environment from the lock file:

  ```bash
  cd /home-bigfoot/<login>/CBOED
  rm -rf .pixi/envs        # installed environments only -- keep pixi.lock
  pixi install -e test
  pixi install -e dev
  ```

  Install environments one by one rather than with `pixi install --all`: see
  the `surrogates` issue below.

**`WARN cache ... is on a network/parallel filesystem`.** Harmless: the home
is on a network filesystem, so pixi moves its download cache to `/tmp` for
the run.

**`[system-requirements]` table is deprecated.** Harmless warning about the
cluster-local `gpu` feature. Leave it as long as the GPU environment works.

**`Failed to build pytorch==1.0.2` (environment `surrogates`).** Known bug in
`pyproject.toml`: the `surrogates` dependency group lists `"pytorch"`, but on
PyPI the package is named `torch` (`pytorch` is a placeholder that refuses to
install). The conda-forge dependency `pytorch = "*"` is correct. The
`surrogates` environment is not needed for the paper; until the group is
fixed, do not install it (avoid `pixi install --all`).

Example OAR job script:

```bash
#!/bin/bash
#OAR -n cboed
#OAR -l /nodes=1/gpu=1,walltime=04:00:00
#OAR --project <your_project>

export PATH="$HOME/.pixi/bin:$PATH"
cd /home-bigfoot/<login>/CBOED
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
