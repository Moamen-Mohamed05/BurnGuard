"""Reusable Plotly chart builders styled for the BurnVision dark medical UI."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go


_LAYOUT_BASE: dict[str, Any] = {
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(15, 28, 51, 0.35)",
    "font": {"color": "#cbd5e1", "family": "Inter, sans-serif", "size": 12},
    "margin": {"l": 44, "r": 20, "t": 36, "b": 40},
}


def build_burn_distribution_chart(
    counts: dict[str, int],
    is_demo: bool = True,
) -> go.Figure:
    """Donut chart showing First-, Second-, and Third-degree burn distribution."""
    labels = list(counts.keys())
    values = list(counts.values())
    colors = ["#38bdf8", "#f59e0b", "#f43f5e"]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.62,
                marker={"colors": colors, "line": {"color": "#060d1a", "width": 2}},
                textinfo="percent+label",
                textfont={"size": 11, "color": "#f8fafc"},
                hovertemplate="%{label}: <b>%{value}</b> cases (%{percent})<extra></extra>",
            )
        ]
    )
    title_suffix = " (Sample / Demo)" if is_demo else ""
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": f"Severity Distribution{title_suffix}", "font": {"size": 14, "color": "#f1f5f9"}},
        showlegend=True,
        legend={"orientation": "h", "y": -0.14, "x": 0.5, "xanchor": "center"},
        height=310,
    )
    return fig


def build_feature_category_chart(
    category_counts: dict[str, int],
    is_demo: bool = True,
) -> go.Figure:
    """Horizontal bar chart summarizing the 46 features across Color, Shape, Texture."""
    categories = list(category_counts.keys())
    counts = list(category_counts.values())
    colors = ["#38bdf8", "#06b6d4", "#3b82f6"]

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts,
                y=categories,
                orientation="h",
                marker={"color": colors[: len(categories)], "cornerradius": 6},
                text=[f"{c} features" for c in counts],
                textposition="auto",
                hovertemplate="%{y}: <b>%{x}</b> handcrafted features<extra></extra>",
            )
        ]
    )
    title_suffix = " (Placeholder Schema)" if is_demo else ""
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": f"46-Feature Vector Composition{title_suffix}", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"title": "Feature Count", "gridcolor": "rgba(148,163,184,0.12)", "range": [0, max(counts or [20]) + 4]},
        yaxis={"gridcolor": "rgba(148,163,184,0.06)"},
        height=260,
    )
    return fig


def build_feature_preview_bar_chart(
    names: list[str],
    values: list[float],
    category: str,
    is_demo: bool = True,
) -> go.Figure:
    """Bar chart visualizing extracted feature values within a selected category."""
    short_names = [n.replace(" [Placeholder]", "") for n in names]
    fig = go.Figure(
        data=[
            go.Bar(
                x=short_names,
                y=values,
                marker={"color": "#06b6d4", "line": {"color": "#38bdf8", "width": 1}},
                hovertemplate="%{x}: <b>%{y:.4f}</b><extra></extra>",
            )
        ]
    )
    badge = " [DEMO PLACEHOLDER]" if is_demo else ""
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": f"{category} Features Profile{badge}", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"tickangle": -35, "gridcolor": "rgba(148,163,184,0.08)"},
        yaxis={"title": "Value", "gridcolor": "rgba(148,163,184,0.12)"},
        height=320,
    )
    return fig


def build_model_comparison_bar_chart(eval_data: dict[str, Any]) -> go.Figure:
    """Grouped bar chart comparing Accuracy, Precision, Recall, and F1-Score."""
    is_demo = bool(eval_data.get("is_demo", True))
    models = eval_data["models"]
    model_names = [m["display_name"] for m in models.values()]

    metric_keys = [
        ("demo_accuracy" if is_demo else "accuracy", "Accuracy", "#38bdf8"),
        ("demo_precision" if is_demo else "precision", "Precision", "#06b6d4"),
        ("demo_recall" if is_demo else "recall", "Recall", "#3b82f6"),
        ("demo_f1" if is_demo else "f1_score", "F1-Score", "#10b981"),
    ]

    fig = go.Figure()
    for key, label, color in metric_keys:
        vals = [float(m.get(key, 0.0)) for m in models.values()]
        fig.add_trace(
            go.Bar(
                name=label,
                x=model_names,
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"{label} (%{{x}}): <b>%{{y:.2f}}%</b><extra></extra>",
            )
        )

    title_tag = " (DEMO DATA)" if is_demo else ""
    fig.update_layout(
        **_LAYOUT_BASE,
        barmode="group",
        title={"text": f"Classifier Evaluation Metrics{title_tag}", "font": {"size": 15, "color": "#f1f5f9"}},
        yaxis={"title": "Score (%)", "range": [0, 108], "gridcolor": "rgba(148,163,184,0.14)"},
        xaxis={"gridcolor": "rgba(148,163,184,0.06)"},
        legend={"orientation": "h", "y": -0.18, "x": 0.5, "xanchor": "center"},
        height=370,
    )
    return fig


def build_confusion_matrix_heatmap(
    matrix: list[list[int]],
    classes: list[str],
    model_name: str,
    is_demo: bool = True,
) -> go.Figure:
    """Interactive 3x3 Confusion Matrix heatmap for a selected classifier."""
    short_classes = [c.replace(" Burn", "") for c in classes]
    z_vals = matrix
    text_vals = [[str(cell) for cell in row] for row in matrix]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=short_classes,
            y=short_classes,
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "#f8fafc"},
            colorscale=[
                [0.0, "#0b1528"],
                [0.5, "#1d4ed8"],
                [1.0, "#06b6d4"],
            ],
            showscale=True,
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: <b>%{z}</b><extra></extra>",
        )
    )
    tag = " [DEMO DATA]" if is_demo else ""
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": f"{model_name} Confusion Matrix{tag}", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"title": "Predicted Class", "side": "bottom"},
        yaxis={"title": "Actual Class", "autorange": "reversed"},
        height=340,
    )
    return fig
