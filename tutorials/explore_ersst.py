r"""Explore NOAA ERSST v5 before applying the denoiser route (step 1).

Read-only exploration, nothing from ``cboed`` is used. It answers three
questions that decide how to apply the bounds to ERSST:

1. **How many dimensions matter?** EOF spectrum of the tropical Pacific SST
   anomaly maps: how many modes explain 80 / 90 / 95 % of the variance.
2. **How much independent data is there?** 624 monthly maps are strongly
   correlated in time; the effective sample size of Nino3.4 is
   ``n_eff ~ n (1 - rho) / (1 + rho)`` with ``rho`` the lag-1 autocorrelation.
3. **Is there something to learn?** How well does the map at ``T`` predict
   Nino3.4 at ``T + DeltaT``: correlation maps, and out-of-sample R^2 of a
   linear regression on the first ``k`` principal components, trained on
   1900-2010 and tested on 2011-2026 (contiguous time blocks).

Setup (decided 2026-12-08): ``eta = T`` a random month, ``G(T)`` the SST
anomaly map over 30S-30N, 120E-290E (ocean points only), ``theta`` = Nino3.4
(5S-5N, 170W-120W) at ``T + DeltaT``.

Conventions
-----------
- Anomaly = SST minus the monthly climatology (mean of each calendar month
  over the **training** years only, so the test period is not used).
- Optional linear-trend removal (``--detrend``), also fitted on training only.
- EOFs are computed with ``sqrt(cos(lat))`` area weights (standard), on the
  training period.

Usage::

    pixi run -e test python tutorials/explore_ersst.py
    pixi run -e test python tutorials/explore_ersst.py --detrend --format pdf
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

REGION = {"lat": (-30.0, 30.0), "lon": (120.0, 290.0)}
NINO34 = {"lat": (-5.0, 5.0), "lon": (190.0, 240.0)}
LEADS = (0, 3, 6)
KS = (1, 2, 3, 5, 10, 20, 50, 100)

log = logging.getLogger("explore_ersst")


# ---------------------------------------------------------------- data


def box(da: xr.DataArray, b: dict) -> xr.DataArray:
    """Select a lat/lon box (works whatever the latitude ordering)."""
    lat = da.lat.values
    lo, hi = b["lat"]
    lat_slice = slice(hi, lo) if lat[0] > lat[-1] else slice(lo, hi)
    return da.sel(lat=lat_slice, lon=slice(*b["lon"]))


def load(path: Path, train_end: str, detrend: bool, start: str | None = None):
    """Return anomalies of the region (time, lat, lon) and the train mask."""
    sst = xr.open_dataset(path)["sst"]
    sst = box(sst, REGION)
    if start is not None:
        sst = sst.sel(time=slice(start, None))
    train = sst.time <= np.datetime64(train_end)
    clim = sst.sel(time=train).groupby("time.month").mean("time")
    anom = sst.groupby("time.month") - clim
    if detrend:
        t = (anom.time - anom.time[0]).dt.days.values / 365.25
        x = anom.values.reshape(len(t), -1)
        tr = train.values
        ok = np.all(np.isfinite(x), axis=0)
        coef = np.zeros((2, x.shape[1]))
        A = np.column_stack([np.ones(tr.sum()), t[tr]])
        coef[:, ok] = np.linalg.lstsq(A, x[tr][:, ok], rcond=None)[0]
        x = x - np.column_stack([np.ones_like(t), t]) @ coef
        anom = anom.copy(data=x.reshape(anom.shape))
    return anom.drop_vars("month"), train.values


def nino34(anom: xr.DataArray) -> np.ndarray:
    """Area-weighted mean anomaly over the Nino3.4 box."""
    b = box(anom, NINO34)
    w = np.cos(np.deg2rad(b.lat))
    return b.weighted(w).mean(("lat", "lon"), skipna=True).values


def to_matrix(anom: xr.DataArray):
    """Flatten to (time, ocean points); keep points finite at every time."""
    x = anom.values.reshape(anom.shape[0], -1)
    ocean = np.all(np.isfinite(x), axis=0)
    lat2d = np.broadcast_to(anom.lat.values[:, None], anom.shape[1:]).ravel()
    return x[:, ocean], ocean, lat2d[ocean]


# ---------------------------------------------------------------- analyses


def eofs(X: np.ndarray, lat: np.ndarray, train: np.ndarray):
    """EOFs on the training period. Returns (variance fractions, EOFs, PCs)."""
    w = np.sqrt(np.cos(np.deg2rad(lat)))
    Xtr = X[train] - X[train].mean(0)
    _, s, Vt = np.linalg.svd(Xtr * w, full_matrices=False)
    frac = s**2 / np.sum(s**2)
    pcs = ((X - X[train].mean(0)) * w) @ Vt.T  # all times, training EOFs
    return frac, Vt / w, pcs


def n_effective(x: np.ndarray) -> tuple[float, float]:
    x = x - x.mean()
    rho = float(np.sum(x[1:] * x[:-1]) / np.sum(x * x))
    return rho, len(x) * (1 - rho) / (1 + rho)


def lagged(X: np.ndarray, nino: np.ndarray, lead: int):
    """Pairs (map at T, Nino3.4 at T + lead)."""
    if lead == 0:
        return X, nino, np.arange(len(nino))
    return X[:-lead], nino[lead:], np.arange(len(nino) - lead)


def r2_by_k(pcs, nino, train, lead):
    """Out-of-sample R^2 of OLS Nino3.4(T+lead) ~ first k PCs at T."""
    P, y, idx = lagged(pcs, nino, lead)
    # a pair is "train" only if its target month is also in the training period
    tr = train[idx + lead]
    te = ~train[idx]
    out = {}
    for k in KS:
        A = np.column_stack([np.ones(len(y)), P[:, :k]])
        beta = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        res = y[te] - A[te] @ beta
        out[k] = 1 - np.sum(res**2) / np.sum((y[te] - y[tr].mean()) ** 2)
    return out


def corr_map(X, nino, lead):
    G, y, _ = lagged(X, nino, lead)
    G = G - G.mean(0)
    y = y - y.mean()
    return (G.T @ y) / (np.linalg.norm(G, axis=0) * np.linalg.norm(y))


# ---------------------------------------------------------------- figures


def unflatten(v, ocean, shape):
    full = np.full(ocean.size, np.nan)
    full[ocean] = v
    return full.reshape(shape)


def plot_map(ax, field, anom, title, vlim=None):
    vlim = vlim or np.nanmax(np.abs(field))
    im = ax.pcolormesh(
        anom.lon, anom.lat, field, cmap="RdBu_r", vmin=-vlim, vmax=vlim, shading="auto"
    )
    lo, hi = NINO34["lon"]
    la, lb = NINO34["lat"]
    ax.plot([lo, hi, hi, lo, lo], [la, la, lb, lb, la], "k--", lw=0.8)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/sst.mnmean.nc"))
    ap.add_argument("--train-end", default="2010-12-01")
    ap.add_argument("--start", default="1900-01-01", help="first month kept")
    ap.add_argument("--detrend", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("figures_ersst_explore"))
    ap.add_argument("--format", choices=("png", "pdf"), default="png")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(args.out / "run.log", "w")],
    )
    ext = args.format

    anom, train = load(args.data, args.train_end, args.detrend, args.start)
    nino = nino34(anom)
    X, ocean, lat = to_matrix(anom)
    shape = anom.shape[1:]
    n, p = X.shape
    log.info(f"months n = {n} (train {train.sum()}, test {(~train).sum()}), ocean points p = {p}")

    # 1. EOF spectrum
    frac, E, pcs = eofs(X, lat, train)
    cum = np.cumsum(frac)
    for q in (0.8, 0.9, 0.95, 0.99):
        log.info(f"EOFs for {q:.0%} of variance: {int(np.searchsorted(cum, q)) + 1}")
    log.info("first 10 variance fractions: " + " ".join(f"{f:.3f}" for f in frac[:10]))

    # 2. effective sample size
    rho, neff = n_effective(nino[train])
    log.info(f"Nino3.4 lag-1 autocorrelation {rho:.3f} -> n_eff ~ {neff:.0f} (of {train.sum()})")
    rho1, neff1 = n_effective(pcs[train, 0])
    log.info(f"PC1 lag-1 autocorrelation {rho1:.3f} -> n_eff ~ {neff1:.0f}")

    # 3. predictability
    r2 = {lead: r2_by_k(pcs, nino, train, lead) for lead in LEADS}
    for lead in LEADS:
        log.info(
            f"lead {lead} months, test R^2 by k: "
            + " ".join(f"k={k}:{v:.2f}" for k, v in r2[lead].items())
        )

    # --- figures
    fig, ax = plt.subplots(figsize=(10, 3))
    t = anom.time.values
    ax.plot(t, nino, "k", lw=0.8)
    ax.axvline(np.datetime64(args.train_end), color="r", ls="--", lw=1, label="train | test")
    ax.axhline(0.5, color="gray", ls=":", lw=0.8)
    ax.axhline(-0.5, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("Nino3.4 anomaly (°C)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out / f"01_nino34.{ext}")

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    kk = np.arange(1, len(frac) + 1)
    axs[0].semilogy(kk, frac, ".-", ms=3)
    axs[0].set_xlim(0, 100)
    axs[0].set_xlabel("EOF index")
    axs[0].set_ylabel("variance fraction")
    axs[1].plot(kk, cum, ".-", ms=3)
    for q in (0.8, 0.9, 0.95):
        axs[1].axhline(q, color="gray", ls=":", lw=0.8)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("number of EOFs k")
    axs[1].set_ylabel("cumulative variance")
    fig.tight_layout()
    fig.savefig(args.out / f"02_eof_spectrum.{ext}")

    fig, axs = plt.subplots(2, 2, figsize=(12, 5))
    for i, ax in enumerate(axs.ravel()):
        im = plot_map(ax, unflatten(E[i], ocean, shape), anom, f"EOF {i + 1} ({frac[i]:.1%})")
    fig.colorbar(im, ax=axs, shrink=0.7)
    fig.savefig(args.out / f"03_eofs.{ext}")

    fig, axs = plt.subplots(len(LEADS), 1, figsize=(7, 2.6 * len(LEADS)))
    for ax, lead in zip(axs, LEADS, strict=True):
        c = corr_map(X[train], nino[train], lead)
        im = plot_map(
            ax,
            unflatten(c, ocean, shape),
            anom,
            rf"corr(SST at $T$, Nino3.4 at $T+{lead}$)",
            vlim=1.0,
        )
    fig.colorbar(im, ax=axs, shrink=0.7)
    fig.savefig(args.out / f"04_lagged_corr.{ext}")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for lead in LEADS:
        ax.plot(KS, list(r2[lead].values()), "o-", label=rf"$\Delta T = {lead}$")
    ax.set_xscale("log")
    ax.set_xlabel("number of PCs k")
    ax.set_ylabel(r"test $R^2$ (2011-2021)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylim(-0.5, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out / f"05_r2_vs_k.{ext}")
    log.info(f"figures in {args.out}")


if __name__ == "__main__":
    main()
