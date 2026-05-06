"""
chart_engine.py - Intelligent Visualization Builder
====================================================
Converts query results into beautiful, interactive Plotly charts.
Automatically selects colors, layouts, and formatting.
"""

import io
import base64
from typing import Optional, Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ── Color Palette ──────────────────────────────────────────────────────────────

BRAND_COLORS = [
    "#6366f1",  # indigo
    "#8b5cf6",  # violet
    "#06b6d4",  # cyan
    "#10b981",  # emerald
    "#f59e0b",  # amber
    "#ef4444",  # red
    "#ec4899",  # pink
    "#84cc16",  # lime
]

LAYOUT_DEFAULTS = dict(
    template="plotly_dark",
    paper_bgcolor="#0f1117",
    plot_bgcolor="#0f1117",
    font=dict(family="Inter, system-ui, sans-serif", color="#e2e8f0", size=13),
    margin=dict(l=60, r=30, t=60, b=60),
    legend=dict(
        bgcolor="rgba(255,255,255,0.05)",
        bordercolor="rgba(255,255,255,0.1)",
        borderwidth=1,
    ),
    colorway=BRAND_COLORS,
)


def _apply_layout(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent brand layout to any figure."""
    fig.update_layout(
        **LAYOUT_DEFAULTS,
        title=dict(
            text=title,
            font=dict(size=16, color="#f1f5f9"),
            x=0.02,
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.1)",
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.06)",
        zerolinecolor="rgba(255,255,255,0.1)",
    )
    return fig


class ChartEngine:
    """
    Builds Plotly figures from DataFrames with intelligent
    axis selection and labeling.
    """

    def build(
        self,
        df: pd.DataFrame,
        chart_config: dict,
        title: str = "",
    ) -> Optional[go.Figure]:
        """
        Route to appropriate chart builder based on chart_config.type.

        Args:
            df:           Query result DataFrame.
            chart_config: Output from VizAgent.select_chart_type().
            title:        Chart title (auto-generated if empty).

        Returns:
            Plotly Figure or None if data is empty.
        """
        if df is None or df.empty:
            return None

        chart_type = chart_config.get("type", "bar")
        x_col = chart_config.get("x_col")
        y_col = chart_config.get("y_col")
        color_col = chart_config.get("color_col")

        builders = {
            "bar":       self._bar_chart,
            "line":      self._line_chart,
            "scatter":   self._scatter_chart,
            "histogram": self._histogram,
            "pie":       self._pie_chart,
            "heatmap":   self._heatmap,
            "table":     self._data_table,
        }

        builder = builders.get(chart_type, self._bar_chart)

        try:
            fig = builder(df, x_col=x_col, y_col=y_col, color_col=color_col)
            if fig and not title:
                title = self._auto_title(chart_type, x_col, y_col)
            return _apply_layout(fig, title) if fig else None
        except Exception as e:
            # Fallback to table view on any error
            return _apply_layout(self._data_table(df), title=f"Data Table (chart error: {str(e)[:50]})")

    # ── Bar Chart ─────────────────────────────────────────────────────────────

    def _bar_chart(self, df: pd.DataFrame, x_col, y_col, color_col=None, **_) -> go.Figure:
        if x_col not in df.columns or y_col not in df.columns:
            x_col, y_col = df.columns[0], df.columns[-1]

        fig = px.bar(
            df,
            x=x_col,
            y=y_col,
            color=color_col if color_col and color_col in df.columns else None,
            color_discrete_sequence=BRAND_COLORS,
            barmode="group" if color_col else "relative",
        )
        fig.update_traces(
            marker_line_width=0,
            opacity=0.9,
        )
        return fig

    # ── Line Chart ────────────────────────────────────────────────────────────

    def _line_chart(self, df: pd.DataFrame, x_col, y_col, color_col=None, **_) -> go.Figure:
        if x_col not in df.columns or y_col not in df.columns:
            x_col, y_col = df.columns[0], df.columns[-1]

        numeric_y_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c != x_col]

        if len(numeric_y_cols) > 1:
            # Multi-line chart for multiple metrics
            fig = go.Figure()
            for i, col in enumerate(numeric_y_cols):
                fig.add_trace(go.Scatter(
                    x=df[x_col],
                    y=df[col],
                    name=col,
                    mode="lines+markers",
                    line=dict(color=BRAND_COLORS[i % len(BRAND_COLORS)], width=2.5),
                    marker=dict(size=6),
                ))
        else:
            fig = px.line(
                df,
                x=x_col,
                y=y_col,
                color=color_col if color_col and color_col in df.columns else None,
                color_discrete_sequence=BRAND_COLORS,
                markers=True,
            )
            fig.update_traces(line=dict(width=2.5), marker=dict(size=6))

        return fig

    # ── Scatter Chart ─────────────────────────────────────────────────────────

    def _scatter_chart(self, df: pd.DataFrame, x_col, y_col, color_col=None, **_) -> go.Figure:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if len(numeric_cols) < 2:
            return self._bar_chart(df, x_col, y_col)

        x_col = x_col if x_col in df.columns else numeric_cols[0]
        y_col = y_col if y_col in df.columns else numeric_cols[1]

        size_col = numeric_cols[2] if len(numeric_cols) > 2 else None

        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=color_col if color_col and color_col in df.columns else None,
            size=size_col,
            color_discrete_sequence=BRAND_COLORS,
            opacity=0.8,
        )
        return fig

    # ── Histogram ─────────────────────────────────────────────────────────────

    def _histogram(self, df: pd.DataFrame, x_col, y_col=None, color_col=None, **_) -> go.Figure:
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        col = x_col if x_col in df.columns and pd.api.types.is_numeric_dtype(df[x_col]) else \
              (numeric_cols[0] if numeric_cols else df.columns[0])

        fig = px.histogram(
            df,
            x=col,
            color=color_col if color_col and color_col in df.columns else None,
            color_discrete_sequence=BRAND_COLORS,
            nbins=min(30, max(10, len(df) // 5)),
            opacity=0.85,
        )
        fig.update_traces(marker_line_width=0)
        return fig

    # ── Pie Chart ─────────────────────────────────────────────────────────────

    def _pie_chart(self, df: pd.DataFrame, x_col, y_col, color_col=None, **_) -> go.Figure:
        if x_col not in df.columns or y_col not in df.columns:
            x_col, y_col = df.columns[0], df.columns[-1]

        fig = px.pie(
            df,
            names=x_col,
            values=y_col,
            color_discrete_sequence=BRAND_COLORS,
            hole=0.35,
        )
        fig.update_traces(textposition="outside", textinfo="percent+label")
        return fig

    # ── Heatmap ───────────────────────────────────────────────────────────────

    def _heatmap(self, df: pd.DataFrame, x_col=None, y_col=None, color_col=None, **_) -> go.Figure:
        numeric_df = df.select_dtypes(include=["number"])
        if numeric_df.empty:
            return self._data_table(df)

        corr = numeric_df.corr().round(3)
        fig = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale="RdBu_r",
            zmin=-1, zmax=1,
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont=dict(size=11),
            showscale=True,
        ))
        return fig

    # ── Data Table ────────────────────────────────────────────────────────────

    def _data_table(self, df: pd.DataFrame, **_) -> go.Figure:
        display_df = df.head(50)  # cap rows for performance

        fig = go.Figure(go.Table(
            header=dict(
                values=[f"<b>{c}</b>" for c in display_df.columns],
                fill_color="#1e293b",
                font=dict(color="#f1f5f9", size=12, family="Inter, sans-serif"),
                align="left",
                height=35,
                line_color="rgba(255,255,255,0.1)",
            ),
            cells=dict(
                values=[display_df[c].tolist() for c in display_df.columns],
                fill_color=["#0f1117", "#141b2d"],
                font=dict(color="#cbd5e1", size=11, family="Inter, sans-serif"),
                align="left",
                height=28,
                line_color="rgba(255,255,255,0.05)",
            ),
        ))
        return fig

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _auto_title(self, chart_type: str, x_col, y_col) -> str:
        labels = {
            "bar": f"{y_col} by {x_col}",
            "line": f"{y_col} over {x_col}",
            "scatter": f"{x_col} vs {y_col}",
            "histogram": f"Distribution of {x_col}",
            "pie": f"{y_col} by {x_col}",
            "heatmap": "Correlation Heatmap",
            "table": "Query Results",
        }
        return labels.get(chart_type, "Analysis Results")

    def to_base64_png(self, fig: go.Figure) -> str:
        """Convert a Plotly figure to base64-encoded PNG for export."""
        try:
            img_bytes = fig.to_image(format="png", width=1200, height=600, scale=2)
            return base64.b64encode(img_bytes).decode("utf-8")
        except Exception:
            return ""

    def build_correlation_matrix(self, df: pd.DataFrame) -> Optional[go.Figure]:
        """Build a standalone correlation heatmap for the profiling dashboard."""
        return _apply_layout(self._heatmap(df), title="Correlation Matrix")
