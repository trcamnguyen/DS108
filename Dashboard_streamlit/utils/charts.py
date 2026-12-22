import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import fmt

BLUE, LIGHT_BLUE, PALE_BLUE = "#257de0", "#84b9f3", "#9dc8f7"
GRAY, PALE_GRAY = "#8a8a8a", "#d9d9d9"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
_BLUES = [[0, "#ffffff"], [0.15, "#cce3fd"], [0.5, "#6aabf1"], [1, "#1757ac"]]


def _style(fig, height, x_title=None, legend=False):
    fig.update_layout(
        height=height, paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "Source Sans Pro, Segoe UI, sans-serif", "size": 14, "color": MUTED},
        margin={"l": 10, "r": 40, "t": 40 if legend else 12, "b": 45 if x_title else 12},
        showlegend=legend,
        legend={"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "traceorder": "normal"},
        hoverlabel={"bgcolor": "#ffffff", "font": {"color": INK}},
    )
    fig.update_xaxes(title=x_title, gridcolor=GRID, zeroline=False, tickfont={"color": MUTED})
    fig.update_yaxes(showgrid=False, tickfont={"color": INK}, automargin=True, title=None, ticksuffix="  ")
    return fig


def show(fig, table: pd.DataFrame):
    """Chart plus its numbers in a collapsed table."""
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})
    with st.expander("View data"):
        st.dataframe(table, hide_index=True)


def salary_ranges(df: pd.DataFrame, label: str, highlight=None, reference=None):
    """Dot = median, bar = middle 50% of postings. First row is drawn at the top."""
    y = [f"{name} ({n})" for name, n in zip(df[label].astype(str), df["n"])]
    on = [highlight is None or name == highlight for name in df[label]]
    fig = go.Figure()
    for yi, lo, hi, active in zip(y, df["p25"], df["p75"], on):
        fig.add_trace(go.Scatter(
            x=[lo, hi], y=[yi, yi], mode="lines", hoverinfo="skip",
            line={"width": 8, "color": PALE_BLUE if active else PALE_GRAY},
        ))
    fig.add_trace(go.Scatter(
        x=df["median"], y=y, mode="markers+text",
        marker={"size": 14, "color": [BLUE if a else GRAY for a in on], "line": {"width": 2, "color": "#ffffff"}},
        text=[fmt(m) for m in df["median"]], textposition="top center",
        textfont={"color": INK, "size": 13}, customdata=df[["p25", "p75", "n"]],
        hovertemplate="Median %{x:.1f}M<br>Middle 50%: %{customdata[0]:.1f}–%{customdata[1]:.1f}M"
                      "<br>%{customdata[2]} postings<extra></extra>",
    ))
    if reference is not None:
        fig.add_vline(x=reference, line_width=1, line_color=GRAY)
        fig.add_annotation(
            x=reference, y=1, yref="paper", yanchor="bottom", showarrow=False,
            text=f"All postings: {fmt(reference)}", font={"color": MUTED, "size": 13},
        )
    _style(fig, 46 * len(df) + 80, "Million VND per month")
    fig.update_yaxes(categoryorder="array", categoryarray=y[::-1], range=[-0.6, len(y) - 0.3])
    fig.update_xaxes(range=[0, df["p75"].max() * 1.05])
    if reference is not None:
        fig.update_layout(margin_t=32)
    return fig


def skill_demand(df: pd.DataFrame):
    """Stacked share of postings that require / prefer each skill."""
    fig = go.Figure()
    for col, name, color in [("required_pct", "Required", BLUE), ("preferred_pct", "Nice to have", LIGHT_BLUE)]:
        fig.add_trace(go.Bar(
            x=df[col], y=df["skill"], orientation="h", name=name,
            marker={"color": color, "line": {"width": 2, "color": "#ffffff"}},
            hovertemplate=f"{name}: %{{x:.0f}}% of postings<extra>%{{y}}</extra>",
        ))
    fig.add_trace(go.Scatter(
        x=df["pct"], y=df["skill"], mode="text", text=[f" {p:.0f}%" for p in df["pct"]],
        textposition="middle right", textfont={"color": INK}, hoverinfo="skip", showlegend=False,
    ))
    _style(fig, 30 * len(df) + 100, "Share of postings", legend=True)
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(categoryorder="array", categoryarray=df["skill"].tolist()[::-1])
    fig.update_xaxes(ticksuffix="%", rangemode="tozero")
    return fig


def role_skill_heatmap(pivot: pd.DataFrame):
    """Rows = skills, columns = roles, values = % of the role's postings."""
    z = pivot.values
    fig = go.Figure(go.Heatmap(
        z=z, x=pivot.columns, y=pivot.index, colorscale=_BLUES, zmin=0, zmax=80,
        xgap=3, ygap=3, showscale=False,
        hovertemplate="%{x}: %{z:.0f}% ask for %{y}<extra></extra>",
    ))
    for i, skill in enumerate(pivot.index):
        for k, role in enumerate(pivot.columns):
            if z[i, k] >= 10:
                fig.add_annotation(
                    x=role, y=skill, text=f"{z[i, k]:.0f}%", showarrow=False,
                    font={"size": 13, "color": "#ffffff" if z[i, k] >= 50 else INK},
                )
    _style(fig, 34 * len(pivot) + 80)
    fig.update_xaxes(
        side="top", showgrid=False, tickangle=0, ticks="", tickfont={"color": INK, "size": 12},
        tickvals=list(pivot.columns), ticktext=[c.replace(" ", "<br>") for c in pivot.columns],
    )
    fig.update_yaxes(autorange="reversed", ticks="")
    fig.update_layout(margin_t=60)
    return fig


def with_without(df: pd.DataFrame, skill: str):
    """Median pay with and without a skill, one row per experience band."""
    fig = go.Figure()
    y = df["experience"].astype(str)
    for yi, a, b in zip(y, df["without"], df["with"]):
        fig.add_trace(go.Scatter(x=[a, b], y=[yi, yi], mode="lines", showlegend=False,
                                 hoverinfo="skip", line={"width": 4, "color": PALE_GRAY}))
    for col, n, name, color in [("without", "n_without", f"Without {skill}", GRAY), ("with", "n_with", f"With {skill}", BLUE)]:
        fig.add_trace(go.Scatter(
            x=df[col], y=y, mode="markers", name=name, customdata=df[n],
            marker={"size": 14, "color": color, "line": {"width": 2, "color": "#ffffff"}},
            hovertemplate=f"{name}: %{{x:.1f}}M (%{{customdata}} postings)<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=df[["with", "without"]].max(axis=1), y=y, mode="text", showlegend=False, hoverinfo="skip",
        text=[f"    {d:+.0f}%" for d in df["diff_pct"]], textposition="middle right", textfont={"color": INK, "size": 14},
    ))
    _style(fig, 48 * len(df) + 110, "Median salary, million VND per month", legend=True)
    fig.update_yaxes(categoryorder="array", categoryarray=y.tolist()[::-1], range=[-0.6, len(y) - 0.4])
    fig.update_xaxes(rangemode="tozero")
    return fig
