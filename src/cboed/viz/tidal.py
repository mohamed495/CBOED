r"""Plot the tidal benchmark: sediment map with sensors, parameter reconstruction, selection maps.

Same rule as the rest of :mod:`cboed.viz`: arrays in, ``Figure`` out.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from cboed.viz.style import COLORS

REGION_COLORS = ("#2c5d8f", "#c0392b", "#d6eaf8", "#f7dc6f", "#e67e22")


def _region_image(ax, wet, regions, region_names, legend=True):
    img = np.where(wet, regions, np.nan).astype(float)
    cmap = ListedColormap(REGION_COLORS[: len(region_names)])
    cmap.set_bad("#bfb7a6")  # land
    ax.imshow(
        img,
        origin="lower",
        cmap=cmap,
        vmin=-0.5,
        vmax=len(region_names) - 0.5,
        interpolation="nearest",
    )
    if not legend:
        ax.set_xticks([])
        ax.set_yticks([])
        return
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in REGION_COLORS[: len(region_names)]]
    ax.legend(
        handles,
        region_names,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=8,
        frameon=False,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _bathymetry_contours(ax, bathymetry, wet):
    b = np.where(wet, bathymetry, np.nan)
    cs = ax.contour(
        b, levels=[100, 200, 2000], colors="k", linewidths=0.5, alpha=0.5, origin="lower"
    )
    ax.clabel(cs, fmt="%d m", fontsize=6)


def plot_design_map(
    bathymetry,
    wet,
    regions,
    region_names,
    sites,
    design_sites,
    n_records,
    design_records=None,
    title="",
):
    """Sediment regions, candidate sites, and the selected ``(site, record)`` entries.

    Parameters
    ----------
    bathymetry, wet, regions : array_like, shape (ny, nx)
        Depth at rest, ocean mask, sediment region index.
    region_names : sequence of str
        Legend labels for the regions.
    sites : array_like, shape (n_sites, 2)
        ``(j, i)`` of the candidate sites.
    design_sites : array_like of int, shape (m,)
        Site index of each selected observation, in selection order.
    n_records : int
        Number of snapshots per site (annotation only).
    design_records : array_like of int, shape (m,), optional
        Record index of each selected observation, appended to the label.
    title : str, optional
        Figure title.
    """
    sites = np.asarray(sites)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    _region_image(ax, np.asarray(wet), np.asarray(regions), region_names)
    _bathymetry_contours(ax, np.asarray(bathymetry), np.asarray(wet))
    ax.scatter(sites[:, 1], sites[:, 0], s=6, c="k", alpha=0.35, label="candidate sites")
    labels: dict[int, list[str]] = {}
    for order, s in enumerate(np.asarray(design_sites), start=1):
        tag = (
            str(order)
            if design_records is None
            else f"{order}$_{{t{int(design_records[order - 1]) + 1}}}$"
        )
        labels.setdefault(int(s), []).append(tag)
    for s, tags in labels.items():
        j, i = sites[s]
        ax.scatter(i, j, s=60, facecolor="none", edgecolor=COLORS["sensors"], linewidth=1.8)
        ax.annotate(
            ",".join(tags), (i, j), xytext=(4, 4), textcoords="offset points", fontsize=7, color="k"
        )
    ax.set_title(title or f"selected observations ({n_records} snapshots per site)")
    ax.text(
        0.0,
        -0.04,
        "open boundary (tide) on the west edge",
        transform=ax.transAxes,
        fontsize=7,
        va="top",
    )
    return fig


def plot_parameter_reconstruction(
    names, prior_mean, prior_std, post_mean, post_std, truth, n_qoi=None, title=""
):
    """Prior and posterior ``mean +/- 2 std`` per parameter, with the truth.

    Parameters
    ----------
    names : sequence of str
        Parameter labels.
    prior_mean, prior_std, post_mean, post_std, truth : array_like, shape (n_param,)
        Marginal moments and true value.
    n_qoi : int, optional
        If given, the first ``n_qoi`` parameters are shaded as the QoI.
    title : str, optional
        Figure title.
    """
    n = len(names)
    x = np.arange(n)
    fig, ax = plt.subplots(figsize=(max(6.0, 0.62 * n + 1.5), 3.6))
    if n_qoi is not None:
        ax.axvspan(-0.5, n_qoi - 0.5, color=COLORS["sensors"], alpha=0.08, label="QoI")
    ax.errorbar(
        x - 0.12,
        prior_mean,
        yerr=2 * np.asarray(prior_std),
        fmt="o",
        ms=4,
        capsize=3,
        color=COLORS["prior"],
        label=r"prior $\pm 2\sigma$",
    )
    ax.errorbar(
        x + 0.12,
        post_mean,
        yerr=2 * np.asarray(post_std),
        fmt="o",
        ms=4,
        capsize=3,
        color=COLORS["posterior"],
        label=r"posterior $\pm 2\sigma$",
    )
    ax.scatter(x, truth, marker="x", s=50, color=COLORS["truth"], zorder=5, label="truth")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylabel("parameter value")
    ax.legend(fontsize=8, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    if title:
        ax.set_title(title, pad=24)
    return fig


def plot_site_selection_frequency(wet, regions, region_names, sites, frequency, labels, title=""):
    """One map per strategy: how often each site is selected (any snapshot).

    Parameters
    ----------
    wet, regions : array_like, shape (ny, nx)
        Ocean mask and sediment region index (background).
    region_names : sequence of str
        Legend labels for the regions.
    sites : array_like, shape (n_sites, 2)
        ``(j, i)`` of the candidate sites.
    frequency : array_like, shape (n_strategies, n_sites)
        Mean number of selected snapshots per site and per repetition.
    labels : sequence of str
        One panel title per strategy.
    title : str, optional
        Figure title.
    """
    sites = np.asarray(sites)
    frequency = np.asarray(frequency)
    fig, axes = plt.subplots(1, len(labels), figsize=(5.2 * len(labels) + 1.5, 4.0))
    axes = np.atleast_1d(axes)
    vmax = max(float(frequency.max()), 1e-12)
    for ax, freq, label in zip(axes, frequency, labels, strict=True):
        _region_image(ax, np.asarray(wet), np.asarray(regions), region_names, legend=False)
        sel = freq > 0
        ax.scatter(sites[~sel, 1], sites[~sel, 0], s=5, c="k", alpha=0.25)
        sc = ax.scatter(
            sites[sel, 1],
            sites[sel, 0],
            s=20 + 120 * freq[sel] / vmax,
            c=freq[sel],
            cmap="cividis",
            vmin=0,
            vmax=vmax,
            edgecolor="k",
            linewidth=0.4,
        )
        ax.set_title(label)
    fig.colorbar(sc, ax=axes, shrink=0.8, label="selected snapshots per repetition")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in REGION_COLORS[: len(region_names)]]
    fig.legend(
        handles,
        region_names,
        loc="lower center",
        ncols=len(region_names),
        fontsize=8,
        frameon=False,
        bbox_to_anchor=(0.45, -0.02),
    )
    if title:
        fig.suptitle(title)
    return fig
