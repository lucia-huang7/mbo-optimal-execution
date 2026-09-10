"""Queue, cost and urgency estimates from the matched one-contract ES replay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .atlas import QUEUE_LABELS

FONT = "Times New Roman"
NAVY, BLUE, TEAL, ORANGE, GREY, GRID = "#10263B", "#305F9A", "#006E65", "#A54B0A", "#42576C", "#D6E0E8"
ACTION_LABELS = {
    "market_now": "Immediate",
    "improve_one_tick_then_cross": "Improve one tick",
    "hybrid_passive_then_cross": "Join 2,000 ms",
    "join_best_100ms": "Join 100 ms",
    "join_best_250ms": "Join 250 ms",
    "join_best_500ms": "Join 500 ms",
    "join_best_1000ms": "Join 1,000 ms",
    "join_then_reprice_once": "Join and reprice",
}
LABEL_POSITIONS = {
    "market_now": "top left",
    "improve_one_tick_then_cross": "bottom left",
    "hybrid_passive_then_cross": "top right",
    "join_best_100ms": "top right",
    "join_best_250ms": "top right",
    "join_best_500ms": "bottom right",
    "join_best_1000ms": "top right",
    "join_then_reprice_once": "bottom left",
}
PASSIVE_ORDER = [
    "join_best_100ms",
    "join_best_250ms",
    "join_best_500ms",
    "join_best_1000ms",
    "hybrid_passive_then_cross",
    "join_then_reprice_once",
]


def _style(fig: go.Figure, title: str, subtitle: str) -> go.Figure:
    fig.update_layout(
        title={
            "text": title,
            "font": {"family": FONT, "size": 39, "weight": 400},
            "subtitle": {"text": subtitle, "font": {"family": FONT, "size": 27, "color": GREY, "weight": 400}},
            "x": 0.5,
            "xanchor": "center",
            "y": 0.954,
            "yanchor": "top",
        },
        font={"family": FONT, "size": 24, "color": "#14191e", "weight": 400},
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=900,
        margin={"l": 115, "r": 75, "t": 200, "b": 103},
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, showline=True, linecolor="#9AA8B5")
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, showline=True, linecolor="#9AA8B5")
    return fig


def _save(fig: go.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_annotations(font_family=FONT, font_size=23)
    fig.write_image(path, width=1800, height=900, scale=2)
    return path


def queue_fill_heatmap(queue: pd.DataFrame, sample: str, path: Path) -> Path:
    frame = queue[queue.urgency.eq("patient") & queue.action.isin(PASSIVE_ORDER)]
    buckets = [label for label in QUEUE_LABELS if label in set(frame.queue_bucket)]
    grid = frame.pivot(index="action", columns="queue_bucket", values="fill_rate").loc[PASSIVE_ORDER, buckets]
    counts = frame.pivot(index="action", columns="queue_bucket", values="decisions").loc[PASSIVE_ORDER, buckets]
    if not counts.eq(counts.iloc[0]).all().all() or grid.isna().any().any():
        raise ValueError("Every posting rule must use the same arrivals in each queue bucket")
    labels = [f"{b.replace('-', '–')}<br>(n = {n:,})" for b, n in counts.iloc[0].items()]
    fig = go.Figure(
        go.Heatmap(
            z=grid.to_numpy(),
            x=labels,
            y=[ACTION_LABELS[a] for a in PASSIVE_ORDER],
            texttemplate="%{z:.1%}",
            textfont={"size": 27},
            xgap=3,
            ygap=3,
            colorscale=[[0, "#ffffff"], [0.5, "#bce6dc"], [1, "#005950"]],
            zmin=0,
            zmax=1,
            colorbar={"tickformat": ".0%"},
        )
    )
    _style(fig, "Figure 1.  Passive fill probability by queue depth and execution strategy", sample)
    fig.update_xaxes(
        title="Displayed contracts ahead at arrival", side="bottom", type="category", showgrid=False
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_layout(margin_l=246, margin_r=155, margin_b=142)
    return _save(fig, path)


def action_frontier(summary: pd.DataFrame, sample: str, path: Path) -> Path:
    frame = summary[summary.urgency.eq("patient")]
    colors = np.where(
        frame.action.eq("market_now"),
        ORANGE,
        np.where(frame.action.eq("improve_one_tick_then_cross"), TEAL, BLUE),
    )
    fig = go.Figure(
        go.Scatter(
            x=frame.completion * 100,
            y=frame.raw_cost_mean_bps,
            mode="markers+text",
            text=frame.action.map(ACTION_LABELS),
            textposition=[LABEL_POSITIONS[a] for a in frame.action],
            marker={"size": 18, "color": colors, "line": {"color": "white", "width": 2}},
        )
    )
    _style(fig, "Figure 2.  Execution cost and completion before the deadline by strategy", sample)
    fig.update_xaxes(title="Orders completed without a deadline cross (%)", range=[0, 104], dtick=10)
    low, high = frame.raw_cost_mean_bps.agg(["min", "max"])
    pad = 0.14 * (high - low) or 0.01
    fig.update_yaxes(title="Mean implementation shortfall (bp)", range=[low - pad, high + pad])
    return _save(fig, path)


def patient_daily_saving(daily: pd.DataFrame, route: dict, sample: str, path: Path) -> Path:
    days = daily[daily.urgency.eq("patient")].sort_values("trading_date")
    stats = route["utility_saving_vs_market"]
    # Treat each session as one observation, including the shortened first session.
    values = days.utility_saving_bps.to_numpy()
    dates = pd.to_datetime(days.trading_date).dt.strftime("%b %d")
    fig = go.Figure(
        go.Scatter(
            x=dates,
            y=values,
            mode="markers+text",
            text=[f"{v:+.4f}".replace("-", "−") if v else "0.0000" for v in values],
            textposition=["bottom center" if v < 0 else "top center" for v in values],
            marker={
                "size": 18,
                "color": np.where(values < 0, ORANGE, BLUE),
                "line": {"color": "white", "width": 2},
            },
        )
    )
    fig.add_hrect(
        y0=stats["ci_lower"], y1=stats["ci_upper"], fillcolor=TEAL, opacity=0.11, line_width=0, layer="below"
    )
    fig.add_hline(y=0, line_color=NAVY, line_width=1.6, layer="below")
    fig.add_hline(y=stats["mean"], line_color=TEAL, line_dash="dash", line_width=2, layer="below")
    _style(fig, "Figure 3.  Daily adjusted cost savings relative to immediate execution", sample)
    fig.update_xaxes(title="Trading session", type="category", showgrid=False)
    low, high = min(0, values.min()), max(0, values.max())
    pad = 0.16 * (high - low) or 0.01
    fig.update_yaxes(title="Adjusted cost savings for patient orders (bp)", range=[low - pad, high + pad])
    fig.add_annotation(
        x=0.99,
        y=0.97,
        xanchor="right",
        yanchor="top",
        xref="paper",
        yref="paper",
        text=(
            f"Mean (dashed line) {stats['mean']:.4f} bp<br>"
            f"95% bootstrap interval (shaded) [{stats['ci_lower']:.4f}, {stats['ci_upper']:.4f}] bp"
        ),
        font={"color": TEAL},
        align="right",
        showarrow=False,
    )
    return _save(fig, path)
