"""Regenerate every image and the GIF used in the README.

    python examples/make_readme_assets.py

Reads the simulated sample prices in data/sample/prices.csv and writes PNGs
and assets/hero.gif. Takes about half a minute.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from portfoliolab import kelly, montecarlo, optimize, risk_parity
from portfoliolab.plotting import (
    COLORS,
    SEQ_CMAP,
    SIMULATED_NOTE,
    add_footnote,
    apply_theme,
    plot_correlation_heatmap,
    plot_drawdown,
    plot_efficient_frontier,
    plot_kelly_growth,
    plot_monte_carlo_fan,
    plot_risk_contributions,
)
from portfoliolab.returns import (
    annualise_mean,
    annualise_vol,
    cov_to_corr,
    load_prices,
    shrunk_covariance,
    simple_returns,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
RF = 0.065  # assumed risk-free rate (roughly an Indian T-bill yield), annual


def save(fig, name: str) -> None:
    path = ASSETS / name
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"  {name:28s} {path.stat().st_size / 1024:7.1f} KB")


def frontier_inputs(rets: pd.DataFrame):
    mu = annualise_mean(rets)
    cov = shrunk_covariance(rets)
    frontier = optimize.efficient_frontier(mu, cov, n_points=60, risk_free=RF)
    cloud = optimize.random_portfolios(mu, cov, n=4000, risk_free=RF, seed=7)
    w_ms = optimize.max_sharpe(mu, cov, RF)
    w_mv = optimize.min_variance(cov)
    ms = optimize.portfolio_performance(w_ms, mu, cov, RF)
    mv = optimize.portfolio_performance(w_mv, mu, cov, RF)
    assets = pd.DataFrame({"return": mu, "volatility": np.sqrt(np.diag(cov))}, index=mu.index)
    return mu, cov, frontier, cloud, (ms.volatility, ms.expected_return), (mv.volatility, mv.expected_return), assets


def make_hero_gif(frontier, cloud, ms_pt, mv_pt, assets, ms_weights, path: Path, n_frames: int = 50) -> None:
    """Cloud fades in, the frontier draws itself, then max Sharpe and the CML appear."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(8.6, 5.0))
    xmax = max(cloud["volatility"].max(), assets["volatility"].max()) * 1.08
    ymin = min(cloud["return"].min(), assets["return"].min(), RF) - 0.006
    ymax = max(cloud["return"].max(), assets["return"].max()) + 0.01
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Annualised volatility")
    ax.set_ylabel("Expected annual return")
    ax.set_title("Tracing the efficient frontier · 6 Indian asset buckets")
    add_footnote(fig, SIMULATED_NOTE + " · portfoliolab")

    order = np.random.default_rng(0).permutation(len(cloud))
    cl = cloud.iloc[order]
    norm = plt.Normalize(cl["sharpe"].quantile(0.02), cl["sharpe"].max())
    base_rgba = SEQ_CMAP(norm(cl["sharpe"].to_numpy()))
    sc = ax.scatter(cl["volatility"], cl["return"], s=6, linewidths=0, zorder=1)
    ax.scatter(assets["volatility"], assets["return"], s=40, color=COLORS["text"],
               edgecolor=COLORS["bg"], linewidth=1.4, zorder=4)
    for name, row in assets.iterrows():
        ax.annotate(str(name), (row["volatility"], row["return"]), xytext=(6, 4),
                    textcoords="offset points", fontsize=8, color=COLORS["text"])
    (line,) = ax.plot([], [], color=COLORS["saffron"], lw=2.6, zorder=3)
    (cml,) = ax.plot([], [], ls="--", lw=1.3, color=COLORS["muted"], zorder=2)
    star = ax.scatter([], [], marker="*", s=300, color=COLORS["saffron"],
                      edgecolor=COLORS["bg"], linewidth=1.2, zorder=6)
    dia = ax.scatter([], [], marker="D", s=70, color=COLORS["green"],
                     edgecolor=COLORS["bg"], linewidth=1.4, zorder=5)
    label = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=9.5, color=COLORS["text"], va="top")
    sub = ax.text(0.02, 0.89, "", transform=ax.transAxes, fontsize=8.5, color=COLORS["muted"], va="top")
    top = ms_weights[ms_weights > 0.005].sort_values(ascending=False)
    weight_lines = ["max-Sharpe weights"] + [f"{n:<10s}{w:>5.0%}" for n, w in top.items()]
    wtext = ax.text(0.97, 0.05, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                    color=COLORS["text"], linespacing=1.4, zorder=7, multialignment="left",
                    bbox=dict(boxstyle="round,pad=0.5", fc=COLORS["bg"], ec=COLORS["grid"], alpha=0.92))
    wtext.set_visible(False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    f_cloud, f_line, f_star = 14, 32, 40
    slope = (ms_pt[1] - RF) / ms_pt[0]
    frames: list[Image.Image] = []
    for i in range(n_frames):
        if i <= f_cloud:  # cloud: points appear and brighten
            frac = (i + 1) / (f_cloud + 1)
            shown = int(len(cl) * frac)
            rgba = base_rgba.copy()
            rgba[:, 3] = 0.0
            rgba[:shown, 3] = 0.55 * min(1.0, 0.35 + frac)
            sc.set_facecolors(rgba)
            label.set_text("4,000 random long-only portfolios")
            sub.set_text("colour = Sharpe ratio")
        elif i <= f_line:  # frontier draws from min variance upward
            frac = (i - f_cloud) / (f_line - f_cloud)
            k = max(2, int(len(frontier) * frac))
            line.set_data(frontier["volatility"].iloc[:k], frontier["return"].iloc[:k])
            dia.set_offsets([mv_pt])
            label.set_text("Efficient frontier: least risk for each return")
            sub.set_text(f"min variance  vol {mv_pt[0]:.1%}  return {mv_pt[1]:.1%}")
        else:
            frac = min(1.0, (i - f_line) / (f_star - f_line))
            x_end = xmax * frac
            cml.set_data([0, x_end], [RF, RF + slope * x_end])
            if i >= f_line + 2:
                star.set_offsets([ms_pt])
                star.set_sizes([300 * min(1.0, (i - f_line - 1) / 4) + 1])
            label.set_text(f"Max Sharpe: return {ms_pt[1]:.1%}, vol {ms_pt[0]:.1%}")
            sub.set_text(f"Sharpe {slope:.2f} at rf {RF:.1%} · dashed = capital market line")
            if i > f_star:  # weights box fills in one line per frame
                shown = min(len(weight_lines), 1 + (i - f_star))
                wtext.set_text("\n".join(weight_lines[:shown]))
                wtext.set_visible(True)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    plt.close(fig)

    # One shared palette (taken from the busiest frame) keeps colours steady.
    # Brand colours are painted into a strip so small markers keep their hue.
    w, h = frames[-1].size
    swatch = Image.new("RGB", (w, h + 40), COLORS["bg"])
    swatch.paste(frames[-1], (0, 0))
    for j, key in enumerate(("saffron", "green", "blue", "purple", "red", "text", "muted", "grid", "panel")):
        swatch.paste(Image.new("RGB", (w // 9, 40), COLORS[key]), (j * (w // 9), h))
    palette_src = swatch.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    pal_frames = [f.quantize(palette=palette_src, dither=Image.Dither.NONE) for f in frames]
    durations = [70] * n_frames
    durations[f_cloud] = 500
    durations[f_line] = 700
    durations[-1] = 3500
    pal_frames[0].save(path, save_all=True, append_images=pal_frames[1:], duration=durations,
                       loop=0, optimize=True, disposal=1)
    print(f"  {path.name:28s} {path.stat().st_size / 1024:7.1f} KB  ({n_frames} frames, "
          f"{frames[0].size[0]}x{frames[0].size[1]})")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    prices = load_prices(ROOT / "data" / "sample" / "prices.csv")
    rets = simple_returns(prices)
    mu, cov, frontier, cloud, ms_pt, mv_pt, assets = frontier_inputs(rets)
    print("Writing README assets:")

    w_ms = optimize.max_sharpe(mu, cov, RF)
    make_hero_gif(frontier, cloud, ms_pt, mv_pt, assets, w_ms, ASSETS / "hero.gif")

    save(plot_efficient_frontier(frontier, cloud, assets, ms_pt, mv_pt, RF,
                                 title="Efficient frontier, long only", note=SIMULATED_NOTE),
         "efficient_frontier.png")

    save(plot_correlation_heatmap(cov_to_corr(rets.cov()), title="Daily return correlations",
                                  note=SIMULATED_NOTE), "correlation_heatmap.png")

    ports = {
        "Min variance": optimize.min_variance(cov),
        "Max Sharpe": optimize.max_sharpe(mu, cov, RF),
        "Risk parity": risk_parity.equal_risk_contribution(cov),
        "Inverse vol": risk_parity.inverse_volatility(cov),
    }
    save(plot_risk_contributions(ports, cov, title="Where the risk really sits",
                                 note=SIMULATED_NOTE), "risk_contributions.png")

    series = {
        "Risk parity": rets @ ports["Risk parity"],
        "Max Sharpe": rets @ ports["Max Sharpe"],
        "Large Cap only": rets["Large Cap"],
    }
    save(plot_drawdown(series, title="Growth of 1 and drawdowns",
                       note=SIMULATED_NOTE), "drawdown.png")

    w = ports["Risk parity"]
    years = 5
    gbm = montecarlo.simulate_gbm(mu, cov, w, n_steps=252 * years, n_paths=5000, seed=42)
    boot = montecarlo.block_bootstrap(rets, w, n_steps=252 * years, n_paths=5000, block_size=21, seed=42)
    p_gbm = montecarlo.prob_drawdown_breach(gbm, -0.10)
    p_boot = montecarlo.prob_drawdown_breach(boot, -0.10)
    save(plot_monte_carlo_fan(boot, title="Risk parity portfolio, 5-year block bootstrap",
                              subtitle=f"P(wealth ever 10% below start): bootstrap {p_boot:.1%}, GBM {p_gbm:.1%}",
                              note=SIMULATED_NOTE), "monte_carlo_fan.png")

    bets = {
        "A: p=60%, win 1x, lose 1x": (0.60, 1.0, 1.0),
        "B: p=40%, win 2.5x, lose 1x": (0.40, 2.5, 1.0),
        "C: p=50%, win 1x, lose 0.5x": (0.50, 1.0, 0.5),
    }
    grid = np.linspace(0, 1.0, 801)
    curves = {k: kelly.growth_curve(*v, fractions=grid) for k, v in bets.items()}
    f_stars = [kelly.kelly_fraction(*v) for v in bets.values()]
    textbook_c = kelly.kelly_risk_fraction(*bets["C: p=50%, win 1x, lose 0.5x"])
    fig = plot_kelly_growth(curves, f_stars, title="Kelly growth curves",
                            subtitle=f"Bet C: f* = {f_stars[2]:.0%}; the b-form p-(1-p)/b gives "
                                     f"{textbook_c:.0%}, the amount at risk, not the stake",
                            note="Hypothetical bets · for illustration")
    ax = fig.axes[0]
    ax.set_ylim(-0.03, max(kelly.growth_rate(f, *v) for f, v in zip(f_stars, bets.values())) * 1.3)
    ax.set_xlim(0, 1.0)
    save(fig, "kelly_growth.png")

    vols = annualise_vol(rets)
    print("\nSample stats (simulated):")
    print(pd.DataFrame({"mu": mu, "vol": vols}).round(3).to_string())


if __name__ == "__main__":
    main()
