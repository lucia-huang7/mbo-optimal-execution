"""Research charts and replay diagram for the README. No vendor files or network access."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.text import Text

BG, INK, FADE, GRID = "#ffffff", "#14191e", "#34414b", "#dbe1e6"
TEAL, GOLD, BLUE = "#006e65", "#a54b0a", "#305f9a"
FONT = "Times New Roman"
plt.rcParams.update(
    {
        "font.family": FONT,
        "savefig.facecolor": BG,
        "savefig.transparent": False,
        "text.color": INK,
        "axes.facecolor": BG,
        "axes.edgecolor": GRID,
        "figure.facecolor": BG,
        "axes.labelcolor": FADE,
        "ytick.color": FADE,
        "xtick.color": FADE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.axisbelow": True,
        "font.size": 11,
        "text.parse_math": False,
    }
)


def line(fig, x, y, x1, y1, c=GRID, w=1):
    fig.add_artist(Line2D([x, x1], [y, y1], color=c, lw=w, transform=fig.transFigure))


def tag(fig, x, y, text, color=FADE, align="left", size=12):
    fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center")


def sheet(num, title, sample, note):
    fig = plt.figure(figsize=(12, 5.95))
    tag(fig, 0.5, 0.927, f"Figure {num}.  {title}", INK, "center", 19)
    tag(fig, 0.5, 0.851, sample, FADE, "center", 13)
    line(fig, 0.043, 0.796, 0.957, 0.796)
    line(fig, 0.043, 0.096, 0.957, 0.096)
    tag(fig, 0.043, 0.049, note, FADE, size=11.6)
    return fig


def area(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.tick_params(axis="both", length=0, pad=8, labelsize=11.8)
    ax.grid(axis="y", color=GRID, linewidth=0.85)
    return ax


def label(ax, x, y, text, c, align="left", size=12.3):
    ax.text(x, y, text, ha=align, va="center", color=c, fontsize=size)


def dot(ax, x, y, c, size=60):
    ax.scatter(x, y, s=size, color=c, edgecolors=BG, lw=1.5, zorder=6, clip_on=False)


def save(fig, path):
    # Pin the installed face on every artist, including automatically generated ticks.
    props = font_manager.FontProperties(family=FONT, weight="normal")
    font_file = font_manager.findfont(props, fallback_to_default=False)
    if font_manager.get_font(font_file).family_name != FONT:
        raise RuntimeError(f"Expected {FONT}, found {font_file}")
    fig.canvas.draw()
    for artist in fig.findobj(match=Text):
        font = artist.get_fontproperties().copy()
        font.set_file(font_file)
        artist.set_fontproperties(font)
    fig.savefig(path, dpi=180, metadata={"Software": "optimal_execution", "Font": FONT})
    plt.close(fig)


def discounts(folder):
    d = pd.read_csv(folder / "discounts.csv", parse_dates=["date"])
    x = np.arange(len(d))
    k = int(d.index[d.date.dt.day == 19][0])
    fig = sheet(
        8,
        "Closing premiums and discounts of LQD and HYG relative to NAV",
        "Daily closing prices and net asset values for 22 trading sessions in March 2020",
        "The premium equals 100 × (closing price / NAV − 1). The shaded band marks 19 March 2020.",
    )
    ax = area(fig, [0.084, 0.19, 0.602, 0.54])
    ax.set(xlim=(-0.1, len(d) - 0.9), ylim=(-6.1, 6.2), yticks=np.arange(-6, 7, 2))
    ticks = [0, 4, 8, 12, 15, 18, 21]
    ax.set_xticks(ticks, d.date.dt.strftime("%b %d").iloc[ticks])
    ax.set_ylabel("Premium or discount (%)", color=INK, fontsize=12.5)
    ax.axhline(0, color=FADE, lw=0.9)
    ax.axvspan(k - 0.42, k + 0.42, color=INK, alpha=0.07, lw=0)
    ax.axvline(k, color=FADE, ls=(0, (3, 4)), lw=1.1)
    for t, c in [("LQD", TEAL), ("HYG", GOLD)]:
        ax.fill_between(x, 0, d[t], color=c, alpha=0.065)
        ax.plot(x, d[t], lw=2.5, color=c, marker="o", ms=4.2, markeredgewidth=0)
        dot(ax, k, d[t][k], c, 103)
    label(ax, 0.1, 5.15, "Premium", FADE, size=11)
    label(ax, 0.1, -5.25, "Discount", FADE, size=11)
    label(ax, k - 0.5, 5.1, "19 Mar", INK, "right", 11)
    line(fig, 0.725, 0.165, 0.725, 0.745)
    tag(fig, 0.759, 0.688, "19 March 2020", INK, size=14)
    for t, c, y, caption in [
        ("LQD", TEAL, 0.530, "Investment grade"),
        ("HYG", GOLD, 0.334, "High yield"),
    ]:
        fig.text(
            0.757,
            y,
            f"{d[t][k]:+.2f}%".replace("-", "−"),
            size=24,
            color=c,
            weight="normal",
        )
        fig.text(0.76, y - 0.049, f"{t} ({caption.lower()})", color=c, fontsize=12.1)
    line(fig, 0.76, 0.245, 0.95, 0.245)
    tag(
        fig,
        0.76,
        0.195,
        f"Difference of {d.HYG[k] - d.LQD[k]:.2f} percentage points",
        size=11.2,
    )
    save(fig, folder / "discounts.png")


def attribution(folder):
    d = pd.read_csv(folder / "residuals.csv", parse_dates=["date"])
    s = json.loads((folder / "study.json").read_text())["metrics"]["test"]["combined"]
    fig = sheet(
        9,
        "Portfolio volatility and residual returns by valuation method",
        "60% LQD and 40% HYG, 91 matched return intervals from 2 January to 14 May 2025",
        "Treasury and credit sensitivities are estimated from 2024 NAV returns. Both valuations use the same factor offsets.",
    )
    tag(fig, 0.228, 0.728, "(a) Return volatility (bp)", INK, "center", 14.3)
    tag(
        fig,
        0.716,
        0.728,
        "(b) Residual returns after both hedges (bp)",
        INK,
        "center",
        14.3,
    )
    line(fig, 0.413, 0.15, 0.413, 0.745)
    a = area(fig, [0.08, 0.218, 0.290, 0.435])
    b = area(fig, [0.492, 0.218, 0.459, 0.435])
    a.set(xlim=(-0.12, 2.22), ylim=(0, 60), yticks=[0, 15, 30, 45, 60])
    a.set_xticks([0, 1, 2], ["Unhedged", "Rates", "+ credit"])
    b.set(xlim=(-1, len(d)), ylim=(-170, 300), yticks=[-150, -75, 0, 75, 150, 225, 300])
    b.axhline(0, color=FADE, lw=0.85)
    ix = d.groupby(d.date.dt.month).head(1).index
    b.set_xticks(ix, d.date.dt.strftime("%b").iloc[ix])
    k = d.basis_bp.abs().idxmax()
    b.axvline(k, color=FADE, ls=(0, (2, 4)), lw=0.9)
    for key, c in [("close", GOLD), ("nav", TEAL)]:
        a.plot(
            [0, 1, 2],
            [s[key][i] for i in ["unhedged", "rates", "rates_credit"]],
            color=c,
            lw=2.8,
        )
        for j, field in enumerate(["unhedged", "rates", "rates_credit"]):
            v = s[key][field]
            dot(a, j, v, c, 83)
            label(a, j, v + (4.6 if key == "close" else -4.6), f"{v:.1f}", c, "center")
        y = d[key + "_residual_bp"]
        b.plot(d.index, y, color=c, lw=1.65, alpha=0.98)
        dot(b, k, y[k], c, 72)
    label(a, 1.34, 56, "Close", GOLD)
    label(a, 1.34, 9, "NAV", TEAL)
    label(b, 2, 257, "9 April", INK, size=11)
    label(b, 2, 197, f"Difference of {abs(d.basis_bp[k]):.1f} bp", INK, size=15)
    b.plot(
        [k - 5, k - 5],
        [d.nav_residual_bp[k], d.close_residual_bp[k]],
        lw=1,
        color=INK,
        marker="_",
        ms=8,
    )
    save(fig, folder / "attribution.png")


def schedule(folder):
    s = json.loads((folder / "study.json").read_text())["execution"]
    trades = np.array(s["replan"]["trades"]).T * 100
    fig = sheet(
        7,
        "Hedge execution under a temporary increase in credit trading costs",
        "Simulated allocation of six hedge targets across twelve five-minute intervals",
        "Each cell reports the percentage of the target traded in that interval. Credit impact coefficients quadruple from minute 20 to 35.",
    )
    a = fig.add_axes([0.146, 0.266, 0.806, 0.396])
    cmap = LinearSegmentedColormap.from_list(
        "water", [BG, "#e7f5f2", "#bce6dc", "#76c8bb", "#25897f", "#004941"]
    )
    a.imshow(trades, cmap=cmap, norm=PowerNorm(0.55, vmin=0, vmax=60), aspect="auto")
    a.tick_params(axis="both", length=0, pad=10, labelsize=12)
    a.set_yticks(range(6), ["2Y", "5Y", "10Y", "30Y", "CDX IG", "CDX HY"])
    a.set_xticks(range(12), [str(i * 5) for i in range(12)])
    for y in range(6):
        for x in range(12):
            v = trades[y, x]
            a.text(
                x,
                y,
                f"{v:.1f}" if v >= 0.05 else "·",
                ha="center",
                va="center",
                fontsize=12.0,
                color=BG if v >= 31 else INK if v >= 0.05 else FADE,
            )
    for x in np.arange(0.5, 11.6):
        a.axvline(x, color=BG, lw=2)
    for y in np.arange(0.5, 5.6):
        a.axhline(y, color=BG, lw=5 if y == 3.5 else 2)
    a.add_patch(
        Rectangle(
            (3.5, 3.5), 3, 2, fill=False, ec=GOLD, lw=2.6, clip_on=False, zorder=5
        )
    )
    for x, w, txt, c in [
        (0, 4, "Initial schedule", FADE),
        (4, 3, "Credit liquidity shock", GOLD),
        (7, 5, "Recovery", TEAL),
    ]:
        l = 0.146 + x * 0.806 / 12
        r = l + w * 0.806 / 12
        line(fig, l + 0.003, 0.68, r - 0.003, 0.68, c, 1.3)
        tag(fig, (l + r) / 2, 0.726, txt, c, "center", 13.8)
    tag(fig, 0.049, 0.214, "Minute", size=12)
    old = np.asarray(s["joint"]["trades"])[4:7, 4:].sum(0).mean() * 100
    new = trades[4:, 4:7].sum(1).mean()
    fig.text(
        0.046,
        0.132,
        f"Mean share of the credit targets traded during the shock was {old:.1f}% under the original schedule and {new:.1f}% after reoptimization.",
        color=INK,
        fontsize=12.6,
    )
    save(fig, folder / "schedule.png")


def control(folder):
    rows = json.loads((folder / "summary.json").read_text())["mpc_test"]
    df = pd.read_csv(folder / "inventory.csv")
    fig = sheet(
        4,
        "Remaining inventory and implementation shortfall by execution policy",
        "115,200 simulated four-contract ES orders across five trading sessions from 8 to 14 May 2025",
        "Inventory is measured before the terminal sweep. The parameter λ controls the inventory penalty, which is excluded from shortfall.",
    )
    tag(
        fig, 0.269, 0.727, "(a) Mean unfilled quantity (contracts)", INK, "center", 14.3
    )
    tag(
        fig,
        0.766,
        0.727,
        "(b) Implementation shortfall (ticks per contract)",
        INK,
        "center",
        14.3,
    )
    a = area(fig, [0.069, 0.218, 0.381, 0.433])
    a.set(xlim=(0, 2), ylim=(0, 4), yticks=[0, 1, 2, 3, 4])
    a.set_xticks([0, 0.5, 1, 1.5, 2], ["0", "0.5", "1.0", "1.5", "2.0"])
    for k, txt, c in [
        ("passive", "Repeated posting", GOLD),
        ("mpc", "MPC", TEAL),
        ("twap", "TWAP", BLUE),
    ]:
        v = df[df.strategy.eq(k)]
        a.plot(
            v.ms / 1000,
            v.lots,
            color=c,
            lw=2.4,
            marker="o",
            ms=4.5,
            drawstyle="steps-post" if k == "twap" else "default",
            zorder=4,
        )
        if k != "twap":
            dot(a, 2, v.lots.iloc[-1], c, 65)
            label(
                a,
                2.07,
                v.lots.iloc[-1],
                f"{rows[k]['terminal_share']:.1%}",
                c,
                size=12.1,
            )
    a.fill_between(
        v.ms / 1000,
        df[df.strategy.eq("mpc")].lots.to_numpy(),
        df[df.strategy.eq("passive")].lots.to_numpy(),
        color=BLUE,
        alpha=0.055,
    )
    label(a, 1.04, 3.6, "Repeated posting", GOLD)
    label(a, 0.47, 2.44, "TWAP", BLUE)
    label(a, 0.20, 0.49, "MPC", TEAL)
    line(fig, 0.554, 0.15, 0.554, 0.745)
    b = area(fig, [0.628, 0.218, 0.323, 0.433])
    b.set(xlim=(-0.08, 1.78), ylim=(0.25, 0.592), yticks=[0.3, 0.4, 0.5])
    b.set_xticks([0, 0.5, 1, 1.5], ["0", "0.5", "1.0", "1.5"])
    pts = {
        "market": ("Immediate", FADE, 0.025, 0.564),
        "twap": ("TWAP", BLUE, 0.84, 0.531),
        "passive": ("Repeated posting", GOLD, 1.02, 0.397),
        "mpc_risk_0": ("λ = 0", TEAL, 0.80, 0.292),
        "mpc": ("λ = 0.05", TEAL, 0.38, 0.364),
        "mpc_risk_0.2": ("λ = 0.20", TEAL, 0.17, 0.482),
    }
    coords = [
        (rows[k]["inventory_seconds"], rows[k]["cost_ticks"]) for k in list(pts)[3:]
    ]
    b.plot(*zip(*coords), color=TEAL, alpha=0.72, lw=1.8)
    for k, (txt, c, x, y) in pts.items():
        row = rows[k]
        dot(
            b, row["inventory_seconds"], row["cost_ticks"], c, 130 if k == "mpc" else 68
        )
        label(b, x, y, txt, c, size=11.5)
    tag(fig, 0.26, 0.128, "Time since arrival (s)", align="center", size=12)
    tag(
        fig,
        0.785,
        0.128,
        "Mean exposure time per contract (s)",
        align="center",
        size=12,
    )
    save(fig, folder / "mpc.png")


def latency(folder):
    report = json.loads((folder / "summary.json").read_text())["latency_all"]
    fig = sheet(
        5,
        "Order entry latency and execution costs in E-mini S&P 500 futures",
        "Matched one-contract limit orders with a 500 ms deadline across ten trading sessions from 1 to 14 May 2025",
        "Shaded bands indicate 95% day-bootstrap intervals. Queue comparisons require both orders to rest. Costs exclude fees.",
    )
    tag(
        fig,
        0.292,
        0.728,
        "(a) Savings relative to 10 µs (USD per 1,000 orders)",
        INK,
        "center",
        14,
    )
    tag(
        fig,
        0.775,
        0.728,
        "(b) Order counts at 1 µs relative to 10 µs",
        INK,
        "center",
        14,
    )
    a = area(fig, [0.079, 0.215, 0.439, 0.441])
    a.set(xlim=(-0.27, 4.25), ylim=(-8.4, 3.1), yticks=[-8, -6, -4, -2, 0, 2])
    a.set_xticks(range(5), ["1", "5", "10", "50", "100"])
    a.axhline(0, lw=1, color=FADE, ls=(0, (3, 3)))
    line(fig, 0.559, 0.153, 0.559, 0.745)
    tag(fig, 0.822, 0.603, "Fixed clock", BLUE, "right", 12.2)
    tag(fig, 0.955, 0.603, "Quote change", TEAL, "right", 12.2)
    for sample, c, pos in [("clock", BLUE, 0.822), ("quote", TEAL, 0.955)]:
        m = report[sample]
        ci = np.array(
            [
                [m[str(d)]["saving_usd"][k] * 1000 for k in ("mean", "lower", "upper")]
                for d in [1, 5, 10, 50, 100]
            ]
        )
        xx = np.arange(len(ci))
        a.fill_between(xx, ci[:, 1], ci[:, 2], color=c, alpha=0.15)
        a.plot(xx, ci[:, 0], lw=2.3, color=c)
        a.vlines(xx, ci[:, 1], ci[:, 2], lw=1.15, color=c, alpha=0.88)
        dot(a, xx, ci[:, 0], c, 61)
        row = m["1"]
        for y, (txt, n) in zip(
            [0.52, 0.435, 0.35, 0.265, 0.18],
            [
                ("Pairs", row["pairs"]),
                ("Queue changed", row["queue_changed"]),
                ("Price changed", row["improved"] + row["worse"]),
                ("Better price", row["improved"]),
                ("Worse price", row["worse"]),
            ],
        ):
            if sample == "clock":
                line(fig, 0.598, y + 0.042, 0.957, y + 0.042)
                fig.text(0.598, y, txt, va="center", color=INK, fontsize=12.0)
            tag(fig, pos, y, f"{n:,}", c, "right", 12)
    label(a, 0.30, -3.28, "Fixed clock", BLUE)
    label(a, 0.30, -5.0, "Quote change", TEAL)
    tag(
        fig,
        0.29,
        0.134,
        "Order entry latency (µs)",
        align="center",
        size=12,
    )
    save(fig, folder / "latency.png")


def replay_diagram(folder):
    """Keep the diagram typography and canvas independent of the GitHub theme."""
    from matplotlib.patches import FancyBboxPatch

    fig = plt.figure(figsize=(12, 4.15))
    tag(
        fig,
        0.5,
        0.906,
        "Figure 6.  Order book reconstruction and matched execution replay",
        INK,
        "center",
        19,
    )
    line(fig, 0.043, 0.827, 0.957, 0.827)
    ax = fig.add_axes([0, 0, 1, 0.80])
    ax.set(xlim=(0, 12), ylim=(0, 3.45))
    ax.set_axis_off()

    def box(x, y, text, accent=False):
        color = TEAL if accent else INK
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.01, y - 0.32),
                2.02,
                0.64,
                boxstyle="round,pad=0.025,rounding_size=0.065",
                facecolor=BG,
                edgecolor=color if accent else "#94a8b9",
                lw=1.25,
            )
        )
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=12.6,
            weight="normal",
            color=color,
        )

    def arrow(p, q):
        ax.annotate(
            "",
            xy=q,
            xytext=p,
            arrowprops={
                "arrowstyle": "-|>",
                "color": FADE,
                "linewidth": 1.1,
                "shrinkA": 2,
                "shrinkB": 2,
                "mutation_scale": 12,
            },
        )

    for x, y, text, accent in [
        (1.36, 2.39, "Market-by-Order\nevents", True),
        (4.46, 2.89, "Level 3 FIFO book", False),
        (4.46, 1.89, "Reference book", False),
        (7.56, 2.39, "Quality checks", True),
        (10.64, 2.39, "Buy and sell\narrivals", False),
        (10.64, 0.64, "Eight matched\nactions", False),
        (7.56, 0.64, "Cost and fill timing", False),
        (4.46, 0.64, "Three urgency\nprofiles", False),
        (1.36, 0.64, "Daily paired\nsavings", True),
    ]:
        box(x, y, text, accent)
    for y in (2.89, 1.89):
        arrow((2.40, 2.39), (3.42, y))
        arrow((5.50, y), (6.52, 2.39))
    arrow((8.6, 2.39), (9.60, 2.39))
    ax.text(
        9.10, 2.55, "Valid window", ha="center", va="bottom", fontsize=10.5, color=FADE
    )
    arrow((10.64, 2.04), (10.64, 0.99))
    for x, x1 in [(9.60, 8.60), (6.52, 5.50), (3.42, 2.40)]:
        arrow((x, 0.64), (x1, 0.64))
    save(fig, folder / "replay_diagram.png")


if __name__ == "__main__":
    h = Path("results/hedge")
    c = Path("results/control")
    discounts(h)
    attribution(h)
    schedule(h)
    control(c)
    latency(c)
    replay_diagram(Path("results/figures"))
