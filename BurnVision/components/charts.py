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
) -> go.Figure:
    """Donut chart showing the session's First-, Second-, and Third-degree predictions."""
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
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": "Session Prediction Distribution", "font": {"size": 14, "color": "#f1f5f9"}},
        showlegend=True,
        legend={"orientation": "h", "y": -0.14, "x": 0.5, "xanchor": "center"},
        height=310,
    )
    return fig


def build_feature_category_chart(
    category_counts: dict[str, int],
) -> go.Figure:
    """Horizontal bar chart of model features across Color, Shape, and Texture."""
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
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": "Model Feature Composition", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"title": "Feature Count", "gridcolor": "rgba(148,163,184,0.12)", "range": [0, max(counts or [20]) + 4]},
        yaxis={"gridcolor": "rgba(148,163,184,0.06)"},
        height=260,
    )
    return fig


def build_feature_preview_bar_chart(
    names: list[str],
    values: list[float],
    category: str,
) -> go.Figure:
    """Bar chart visualizing extracted feature values within a selected category."""
    short_names = names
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
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": f"{category} Feature Profile", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"tickangle": -35, "gridcolor": "rgba(148,163,184,0.08)"},
        yaxis={"title": "Value", "gridcolor": "rgba(148,163,184,0.12)"},
        height=320,
    )
    return fig


def build_feature_importance_chart(
    importances: list[dict[str, float | str]],
    limit: int = 12,
) -> go.Figure:
    """Display selected-model feature importances in descending order."""
    ranked = importances[:limit]
    names = [str(item["feature"]) for item in reversed(ranked)]
    values = [float(item["importance"]) for item in reversed(ranked)]
    fig = go.Figure(
        data=[
            go.Bar(
                x=values,
                y=names,
                orientation="h",
                marker_color="#06b6d4",
                hovertemplate="%{y}: <b>%{x:.4f}</b><extra></extra>",
            )
        ]
    )
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": "Selected-Model Feature Importances", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"title": "Feature importance", "gridcolor": "rgba(148,163,184,0.12)"},
        yaxis={"gridcolor": "rgba(148,163,184,0.06)"},
        height=max(320, 28 * len(ranked)),
    )
    return fig


def build_model_comparison_bar_chart(eval_data: dict[str, Any]) -> go.Figure:
    """Compare evaluation accuracy and F1 metrics across every benchmark model."""
    models = eval_data["models"]
    ranking = eval_data.get("ranking", list(models))
    model_names = [
        models[key].get("display_name", key)
        for key in ranking
        if key in models
    ]

    metric_keys = [
        ("eval_accuracy", "Eval Accuracy", "#38bdf8"),
        ("macro_f1", "Macro F1", "#10b981"),
        ("weighted_f1", "Weighted F1", "#06b6d4"),
    ]

    fig = go.Figure()
    for key, label, color in metric_keys:
        vals = [
            float(models[model_key].get(key, 0.0)) * 100.0
            for model_key in ranking
            if model_key in models
        ]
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

    fig.update_layout(
        **_LAYOUT_BASE,
        barmode="group",
        title={"text": "Evaluation Accuracy and F1 Comparison", "font": {"size": 15, "color": "#f1f5f9"}},
        yaxis={"title": "Score (%)", "range": [0, 108], "gridcolor": "rgba(148,163,184,0.14)"},
        xaxis={"gridcolor": "rgba(148,163,184,0.06)", "tickangle": -20},
        legend={"orientation": "h", "y": -0.18, "x": 0.5, "xanchor": "center"},
        height=430,
    )
    return fig


def build_per_class_f1_comparison_chart(eval_data: dict[str, Any]) -> go.Figure:
    """Compare each burn-class F1 score across all benchmark models."""
    models = eval_data["models"]
    ranking = [key for key in eval_data.get("ranking", list(models)) if key in models]
    classes = list(eval_data.get("class_names", []))
    display_classes = list(eval_data.get("classes", []))
    if not classes:
        classes = list(next(iter(models.values())).get("per_class", {})) if models else []

    fig = go.Figure()
    colors = ["#38bdf8", "#f59e0b", "#f43f5e"]
    for index, class_name in enumerate(classes):
        scores = [
            float(models[key].get("per_class", {}).get(class_name, {}).get("f1_score", 0.0))
            * 100.0
            for key in ranking
        ]
        fig.add_trace(
            go.Bar(
                name=(
                    display_classes[index].replace(" Burn", "")
                    if index < len(display_classes)
                    else class_name.replace(" burn", "")
                ),
                x=[models[key].get("display_name", key) for key in ranking],
                y=scores,
                marker_color=colors[index % len(colors)],
                text=[f"{score:.1f}%" for score in scores],
                textposition="outside",
                hovertemplate="%{x}<br>%{fullData.name}: <b>%{y:.2f}%</b><extra></extra>",
            )
        )

    fig.update_layout(
        **_LAYOUT_BASE,
        barmode="group",
        title={"text": "Per-Class F1 Comparison", "font": {"size": 15, "color": "#f1f5f9"}},
        yaxis={"title": "F1 Score (%)", "range": [0, 108], "gridcolor": "rgba(148,163,184,0.14)"},
        xaxis={"gridcolor": "rgba(148,163,184,0.06)", "tickangle": -20},
        legend={"orientation": "h", "y": -0.2, "x": 0.5, "xanchor": "center"},
        height=430,
    )
    return fig


def build_confusion_matrix_heatmap(
    matrix: list[list[int]],
    classes: list[str],
    model_name: str,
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
    fig.update_layout(
        **_LAYOUT_BASE,
        title={"text": f"{model_name} Validation Confusion Matrix", "font": {"size": 14, "color": "#f1f5f9"}},
        xaxis={"title": "Predicted Class", "side": "bottom"},
        yaxis={"title": "Actual Class", "autorange": "reversed"},
        height=340,
    )
    return fig
