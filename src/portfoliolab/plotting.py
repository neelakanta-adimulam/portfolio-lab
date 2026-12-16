"""Dark chart theme and the standard charts used in the README.

Every function returns a matplotlib ``Figure`` and accepts an optional
``note`` that is printed as a small footnote (charts built from the sample
data pass ``SIMULATED_NOTE``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from .metrics import drawdown_series, max_drawdown, wealth_index  # noqa: E402
from .risk_parity import risk_contributions  # noqa: E402

__all__ = [
    "COLORS",
    "SERIES",
    "SIMULATED_NOTE",
    "apply_theme",
    "add_footnote",
    "plot_efficient_frontier",
    "plot_correlation_heatmap",
    "plot_risk_contributions",
    "plot_drawdown",
    "plot_monte_carlo_fan",
    "plot_kelly_growth",
]

COLORS = {
    "bg": "#0b0f14",
    "panel": "#121821",
    "grid": "#1f2a37",
    "text": "#f3efe4",
    "muted": "#8b95a5",
    "saffron": "#F5A524",
    "green": "#2eb961",
    "red": "#e25151",
    "blue": "#5a8cf2",
    "purple": "#9068ea",
}
SERIES = [COLORS["saffron"], COLORS["blue"], COLORS["green"], COLORS["purple"]]
SIMULATED_NOTE = "Simulated data · for illustration"
FONT = "DejaVu Sans Mono"

# Sequential ramp for "more is better" values and a diverging ramp for correlations.
SEQ_CMAP = LinearSegmentedColormap.from_list("pl_seq", ["#1c2633", "#2f4a78", COLORS["blue"], "#a9c2f7"])
DIV_CMAP = LinearSegmentedColormap.from_list(
    "pl_div", [COLORS["blue"], "#2a3442", "#3a3f47", "#7a5a2a", COLORS["saffron"]]
)


def apply_theme() -> None:
    """Set matplotlib rcParams to the site's dark theme."""
    plt.rcParams.update(
        {
            "figure.facecolor": COLORS["bg"],
            "axes.facecolor": COLORS["panel"],
            "savefig.facecolor": COLORS["bg"],
            "axes.edgecolor": COLORS["grid"],
            "axes.linewidth": 0.8,
            "axes.labelcolor": COLORS["text"],
            "axes.titlecolor": COLORS["text"],
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.9,
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "text.color": COLORS["text"],
            "font.family": FONT,
            "font.size": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.labelcolor": COLORS["text"],
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "figure.dpi": 100,
            "savefig.dpi": 100,
        }
    )


def add_footnote(fig: Figure, note: str | None) -> None:
    """Small muted footnote in the bottom-right corner."""
    if note:
        fig.text(0.99, 0.012, note, ha="right", va="bottom", fontsize=7.5, color=COLORS["muted"])


def _pct(ax, axis: str = "both", decimals: int = 0) -> None:
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=8.5, color=COLORS["muted"], va="bottom")


# --------------------------------------------------------------------------- charts


def plot_efficient_frontier(
    frontier: pd.DataFrame,
    cloud: pd.DataFrame | None = None,
    asset_points: pd.DataFrame | None = None,
    max_sharpe_point: tuple[float, float] | None = None,
    min_var_point: tuple[float, float] | None = None,
    risk_free: float | None = None,
    title: str = "Efficient frontier",
    note: str | None = None,
    figsize=(8.8, 5.2),
) -> Figure:
    """Frontier line over a cloud of random portfolios.

    ``frontier`` and ``cloud`` need ``return`` and ``volatility`` columns
    (``cloud`` also ``sharpe``). ``asset_points`` has one row per asset with
    ``return`` and ``volatility``. Points are ``(volatility, return)``.
    """
    apply_theme()
    fig, ax = plt.subplots(figsize=figsize)
    if cloud is not None:
        sc = ax.scatter(
            cloud["volatility"], cloud["return"], c=cloud["sharpe"], cmap=SEQ_CMAP,
            s=6, alpha=0.55, linewidths=0, zorder=1,
        )
        cb = fig.colorbar(sc, ax=ax, pad=0.015, fraction=0.035)
        cb.set_label("Sharpe ratio", color=COLORS["muted"])
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=COLORS["muted"], labelsize=8)
    if risk_free is not None and max_sharpe_point is not None:
        v, r = max_sharpe_point
        slope = (r - risk_free) / v
        xs = np.array([0.0, frontier["volatility"].max() * 1.05])
        ax.plot(xs, risk_free + slope * xs, ls="--", lw=1.2, color=COLORS["muted"],
                zorder=2, label="Capital market line")
    ax.plot(frontier["volatility"], frontier["return"], color=COLORS["saffron"], lw=2.4,
            zorder=3, label="Efficient frontier")
    if asset_points is not None:
        ax.scatter(asset_points["volatility"], asset_points["return"], s=42,
                   color=COLORS["text"], edgecolor=COLORS["bg"], linewidth=1.5, zorder=4)
        for name, row in asset_points.iterrows():
            ax.annotate(str(name), (row["volatility"], row["return"]), xytext=(6, 4),
                        textcoords="offset points", fontsize=8, color=COLORS["text"])
    if min_var_point is not None:
        ax.scatter(*min_var_point, marker="D", s=70, color=COLORS["green"],
                   edgecolor=COLORS["bg"], linewidth=1.5, zorder=5, label="Min variance")
    if max_sharpe_point is not None:
        ax.scatter(*max_sharpe_point, marker="*", s=260, color=COLORS["saffron"],
                   edgecolor=COLORS["bg"], linewidth=1.2, zorder=6, label="Max Sharpe")
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Expected annual return")
    ax.set_xlim(left=0)
    _pct(ax)
    ax.set_title(title)
    ax.legend(loc="lower right")
    add_footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_correlation_heatmap(
    corr: pd.DataFrame, title: str = "Correlation matrix", note: str | None = None, figsize=(7.4, 6.0)
) -> Figure:
    """Annotated correlation heatmap on a blue (negative) to saffron (positive) scale."""
    apply_theme()
    fig, ax = plt.subplots(figsize=figsize)
    n = corr.shape[0]
    im = ax.imshow(corr.to_numpy(), cmap=DIV_CMAP, vmin=-1, vmax=1)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(range(n), corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(n), corr.index)
    ax.tick_params(length=0, colors=COLORS["text"])
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color=COLORS["text"] if i != j else COLORS["bg"])
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color=COLORS["bg"], linewidth=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=COLORS["muted"], labelsize=8)
    ax.set_title(title)
    add_footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_risk_contributions(
    portfolios: Mapping[str, pd.Series],
    cov: pd.DataFrame,
    title: str = "Weights vs share of risk",
    note: str | None = None,
    figsize=(10.0, 4.8),
) -> Figure:
    """Side-by-side grouped bars: capital weights (left) and share of portfolio
    risk (right) for up to four portfolios."""
    apply_theme()
    names = list(portfolios)[:4]
    assets = list(cov.columns)
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    x = np.arange(len(assets))
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        w = pd.Series(np.asarray(portfolios[name], float), index=assets)
        rc = risk_contributions(w, cov, relative=True)
        for ax, vals in zip(axes, (w, rc)):
            ax.bar(x + (k - (len(names) - 1) / 2) * width, vals.to_numpy(), width * 0.86,
                   color=SERIES[k], label=name, zorder=2)
    for ax, sub in zip(axes, ("Capital weight", "Share of portfolio volatility")):
        ax.set_xticks(x, assets, rotation=25, ha="right")
        ax.axhline(0, color=COLORS["muted"], lw=0.8)
        ax.grid(axis="x", visible=False)
        _pct(ax, "y")
        ax.set_title(sub, fontsize=10.5)
    axes[0].legend(loc="upper left", ncols=2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=COLORS["text"])
    add_footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_drawdown(
    returns: pd.Series | Mapping[str, pd.Series],
    title: str = "Growth of 1 and drawdowns",
    note: str | None = None,
    figsize=(9.0, 5.6),
) -> Figure:
    """Wealth (log scale) on top and the underwater curve below, for one or a
    few return series. The deepest drawdown of the first series is marked."""
    apply_theme()
    series = {"Portfolio": returns} if isinstance(returns, pd.Series) else dict(returns)
    fig, (top, bot) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1]})
    for k, (name, r) in enumerate(list(series.items())[:4]):
        color = SERIES[k]
        top.plot(wealth_index(r), color=color, lw=1.6, label=name)
        dd = drawdown_series(r)
        if k == 0:
            bot.fill_between(dd.index, dd.to_numpy(), 0, color=color, alpha=0.25, lw=0)
            bot.plot(dd, color=color, lw=1.2, zorder=3)
            m = max_drawdown(r)
            bot.scatter([m.trough], [m.depth], s=36, color=color, zorder=4, edgecolor=COLORS["bg"])
            bot.annotate(f"{name} max drawdown {m.depth:.1%}", (m.trough, m.depth), xytext=(10, -4),
                         textcoords="offset points", fontsize=8.5, color=COLORS["text"], zorder=5,
                         bbox=dict(boxstyle="round,pad=0.25", fc=COLORS["panel"], ec="none", alpha=0.9))
        else:
            bot.plot(dd, color=color, lw=0.9, alpha=0.8, zorder=2)
    top.set_yscale("log")
    lo, hi = top.get_ylim()
    ticks = [t for t in (0.75, 1, 1.25, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if lo <= t <= hi]
    top.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    top.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    top.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    top.set_title(title)
    if len(series) > 1:
        top.legend(loc="upper left")
    bot.set_ylabel("Drawdown")
    _pct(bot, "y")
    add_footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_monte_carlo_fan(
    paths: np.ndarray,
    periods_per_year: int = 252,
    n_sample_paths: int = 30,
    title: str = "Monte Carlo wealth fan",
    subtitle: str | None = None,
    note: str | None = None,
    seed: int = 1,
    figsize=(9.0, 5.0),
) -> Figure:
    """Percentile bands (5-95, 25-75), median and a few sample paths."""
    apply_theme()
    fig, ax = plt.subplots(figsize=figsize)
    t = np.arange(paths.shape[0]) / periods_per_year
    q = np.percentile(paths, [5, 25, 50, 75, 95], axis=1)
    rng = np.random.default_rng(seed)
    for j in rng.choice(paths.shape[1], size=min(n_sample_paths, paths.shape[1]), replace=False):
        ax.plot(t, paths[:, j], color=COLORS["muted"], lw=0.5, alpha=0.25, zorder=1)
    ax.fill_between(t, q[0], q[4], color=COLORS["blue"], alpha=0.18, lw=0, label="5th to 95th pct")
    ax.fill_between(t, q[1], q[3], color=COLORS["blue"], alpha=0.38, lw=0, label="25th to 75th pct")
    ax.plot(t, q[2], color=COLORS["saffron"], lw=2.2, label="Median", zorder=3)
    ax.axhline(paths[0, 0], color=COLORS["muted"], lw=0.8, ls="--")
    for val, lab in ((q[0, -1], "p5"), (q[2, -1], "median"), (q[4, -1], "p95")):
        ax.annotate(f"{lab} {val:.2f}x", (t[-1], val), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=COLORS["text"])
    ax.set_xlim(0, t[-1] * 1.13)
    ax.set_xlabel("Years")
    ax.set_ylabel("Wealth (start = 1)")
    ax.set_title(title, pad=22 if subtitle else 10)
    if subtitle:
        _subtitle(ax, subtitle)
    ax.legend(loc="upper left")
    add_footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_kelly_growth(
    curves: Mapping[str, pd.DataFrame],
    f_stars: Sequence[float] | None = None,
    title: str = "Kelly growth curve",
    subtitle: str | None = None,
    note: str | None = None,
    figsize=(9.0, 5.0),
) -> Figure:
    """Expected log growth per bet against bet fraction, with ``f*`` and half
    Kelly marked for each curve."""
    apply_theme()
    fig, ax = plt.subplots(figsize=figsize)
    for k, (name, df) in enumerate(list(curves.items())[:4]):
        color = SERIES[k]
        g = df["growth"].replace(-np.inf, np.nan)
        label = name
        if f_stars is not None:
            fs = f_stars[k]
            gs = np.interp(fs, df["fraction"], g)
            gh = np.interp(fs / 2, df["fraction"], g)
            label = f"{name}  f* {fs:.0%}, half keeps {gh / gs:.0%}"
            ax.scatter([fs], [gs], s=64, color=color, edgecolor=COLORS["bg"], linewidth=1.2, zorder=4)
            ax.scatter([fs / 2], [gh], s=40, marker="s", color=color, edgecolor=COLORS["bg"],
                       linewidth=1.2, zorder=4)
        ax.plot(df["fraction"], g, color=color, lw=2.2, label=label, zorder=3)
    if f_stars is not None:
        ax.text(0.99, 0.97, "\u25cf full Kelly   \u25a0 half Kelly", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.5, color=COLORS["muted"])
    ax.axhline(0, color=COLORS["muted"], lw=0.8)
    ax.set_xlabel("Fraction of wealth per bet")
    ax.set_ylabel("Expected log growth per bet")
    _pct(ax, "x")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
    ax.set_title(title, pad=22 if subtitle else 10)
    if subtitle:
        _subtitle(ax, subtitle)
    ax.legend(loc="lower right")
    add_footnote(fig, note)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
