import numpy as np
import plotly.graph_objects as go


# ── palette ───────────────────────────────────────────────────────────────────
_REAL_COLOR      = "rgba( 56, 189, 248, 0.35)"   # sky-400, low opacity samples
_GEN_COLOR       = "rgba(251, 146,  60, 0.35)"   # orange-400, low opacity samples
_REAL_MEAN_COLOR = "rgba( 14, 165, 233, 1.0)"    # sky-500  solid
_GEN_MEAN_COLOR  = "rgba(234,  88,  12, 1.0)"    # orange-600 solid
_IDEAL_COLOR     = "rgba(148, 163, 184, 0.50)"    # slate-400, 50 % opacity
_BOUNDARY_COLOR  = "rgba( 52, 211, 153, 0.90)"   # emerald-400
_MARGIN_COLOR    = "rgba( 52, 211, 153, 0.20)"
_BG              = "#0f172a"                       # slate-900
_GRID            = "rgba(148, 163, 184, 0.15)"    # slate-400 faint
_AXIS_COLOR      = "rgba(148, 163, 184, 0.40)"
_FONT_COLOR      = "#cbd5e1"                       # slate-300
_X_MIN, _X_MAX   = -20, 20
_Y_MIN, _Y_MAX   = -20, 20
# ──────────────────────────────────────────────────────────────────────────────


def _boundary_traces(w, b):
    """Return (boundary_trace, pos_margin_trace, neg_margin_trace)."""
    w = np.asarray(w, dtype=float)

    if not np.isclose(w[1], 0.0):
        x_vals = np.linspace(_X_MIN, _X_MAX, 300)
        y_bd   = -(w[0] * x_vals + b) / w[1]
        y_pos  = -(w[0] * x_vals + b - 1) / w[1]
        y_neg  = -(w[0] * x_vals + b + 1) / w[1]

        boundary = go.Scatter(
            x=x_vals, y=y_bd,
            mode="lines",
            line=dict(color=_BOUNDARY_COLOR, width=2),
            name="decision boundary",
            hoverinfo="skip",
        )
        margin_pos = go.Scatter(
            x=x_vals, y=y_pos,
            mode="lines",
            line=dict(color=_MARGIN_COLOR, width=1, dash="dash"),
            name="margin (+1)",
            hoverinfo="skip",
            showlegend=False,
        )
        margin_neg = go.Scatter(
            x=x_vals, y=y_neg,
            mode="lines",
            line=dict(color=_MARGIN_COLOR, width=1, dash="dash"),
            name="margin (−1)",
            hoverinfo="skip",
            showlegend=False,
        )
    else:
        # vertical boundary – use a single x value
        x_line = -b / w[0]
        boundary = go.Scatter(
            x=[x_line, x_line], y=[_Y_MIN, _Y_MAX],
            mode="lines",
            line=dict(color=_BOUNDARY_COLOR, width=2),
            name="decision boundary",
            hoverinfo="skip",
        )
        margin_pos = go.Scatter(x=[], y=[], mode="lines", showlegend=False, hoverinfo="skip")
        margin_neg = go.Scatter(x=[], y=[], mode="lines", showlegend=False, hoverinfo="skip")

    return boundary, margin_pos, margin_neg


def _base_layout():
    return go.Layout(
        title=dict(text="2D Gaussian + SVM", font=dict(color=_FONT_COLOR, size=16)),
        paper_bgcolor=_BG,
        plot_bgcolor=_BG,
        font=dict(color=_FONT_COLOR, family="Inter, system-ui, sans-serif"),
        xaxis=dict(
            title="x",
            range=[_X_MIN, _X_MAX],
            gridcolor=_GRID,
            zerolinecolor=_AXIS_COLOR,
            tickfont=dict(color=_FONT_COLOR),
        ),
        yaxis=dict(
            title="y",
            range=[_Y_MIN, _Y_MAX],
            gridcolor=_GRID,
            zerolinecolor=_AXIS_COLOR,
            tickfont=dict(color=_FONT_COLOR),
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(
            bgcolor="rgba(15,23,42,0.7)",
            bordercolor=_AXIS_COLOR,
            borderwidth=1,
            font=dict(color=_FONT_COLOR),
        ),
        margin=dict(l=60, r=30, t=60, b=60),
        uirevision="constant",   # keeps zoom/pan state across updates
    )


class Visualizer:
    """Plotly-backed drop-in replacement for the matplotlib Visualizer.

    API is identical: ``__init__``, ``update(X, y, w, b, mean_pos, mean_neg)``,
    and ``clear()``.  The figure opens in the default browser on first call to
    ``update`` or when ``__init__`` is called.
    """

    def __init__(self):
        # Build an empty figure and open it once.
        self.fig = go.Figure(layout=_base_layout())
        self._add_empty_traces()
        self.fig.show()          # opens browser tab

    # ── internal helpers ──────────────────────────────────────────────────────

    def _add_empty_traces(self):
        """Populate the figure with named placeholder traces in a fixed order.

        Fixed order (indices):
          0 – real samples
          1 – generator samples
          2 – true mean
          3 – generator mean
          4 – decision boundary
          5 – margin +1
          6 – margin −1
          7 – ideal separator
        """
        self.fig.add_trace(go.Scatter(
            x=[], y=[], mode="markers",
            marker=dict(color=_REAL_COLOR, size=6),
            name="Real samples",
        ))
        self.fig.add_trace(go.Scatter(
            x=[], y=[], mode="markers",
            marker=dict(color=_GEN_COLOR, size=6),
            name="Generator samples",
        ))
        self.fig.add_trace(go.Scatter(
            x=[], y=[], mode="markers",
            marker=dict(color=_REAL_MEAN_COLOR, size=14,
                        line=dict(color="#1e293b", width=1)),
            name="True mean",
        ))
        self.fig.add_trace(go.Scatter(
            x=[], y=[], mode="markers",
            marker=dict(color=_GEN_MEAN_COLOR, size=14,
                        line=dict(color="#1e293b", width=1)),
            name="Generator mean",
        ))
        # boundary + margins – three traces, also empty for now
        self.fig.add_trace(go.Scatter(x=[], y=[], mode="lines",
                                      line=dict(color=_BOUNDARY_COLOR, width=2),
                                      name="decision boundary", hoverinfo="skip"))
        self.fig.add_trace(go.Scatter(x=[], y=[], mode="lines",
                                      line=dict(color=_MARGIN_COLOR, width=1, dash="dash"),
                                      name="margin", hoverinfo="skip", showlegend=False))
        self.fig.add_trace(go.Scatter(x=[], y=[], mode="lines",
                                      line=dict(color=_MARGIN_COLOR, width=1, dash="dash"),
                                      name="margin", hoverinfo="skip", showlegend=False))
        self.fig.add_trace(go.Scatter(x=[], y=[], mode="lines",
                                      line=dict(color=_IDEAL_COLOR, width=1.5, dash="dash"),
                                      name="ideal separator", hoverinfo="skip"))

    # ── public API ────────────────────────────────────────────────────────────

    def update(self, X, y, w, b, mean_pos=None, mean_neg=None):
        """
        X        : (N, 2)  all samples stacked
        y        : (N,)    labels  +1 = real, −1 = generated
        w        : (2,)    SVM weight vector
        b        : scalar  SVM bias
        mean_pos : array-like (2,) | None  – true distribution mean
        mean_neg : array-like (2,) | None  – generator mean
        """
        X = np.asarray(X)
        y = np.asarray(y)
        w = np.asarray(w, dtype=float)

        pos = X[y ==  1]
        neg = X[y == -1]

        bd, mg_pos, mg_neg = _boundary_traces(w, b)

        mp_x, mp_y = ([], []) if mean_pos is None else ([mean_pos[0]], [mean_pos[1]])
        mn_x, mn_y = ([], []) if mean_neg is None else ([mean_neg[0]], [mean_neg[1]])

        self.fig.update_traces(
            selector=dict(name="Real samples"),
            x=pos[:, 0].tolist() if len(pos) else [],
            y=pos[:, 1].tolist() if len(pos) else [],
        )
        self.fig.update_traces(
            selector=dict(name="Generator samples"),
            x=neg[:, 0].tolist() if len(neg) else [],
            y=neg[:, 1].tolist() if len(neg) else [],
        )
        self.fig.update_traces(
            selector=dict(name="True mean"),
            x=mp_x, y=mp_y,
        )
        self.fig.update_traces(
            selector=dict(name="Generator mean"),
            x=mn_x, y=mn_y,
        )
        self.fig.update_traces(
            selector=dict(name="decision boundary"),
            x=bd.x, y=bd.y,
            **{"line": bd.line},
        )

        # margins live at fixed indices 5 & 6
        self.fig.data[5].x = mg_pos.x
        self.fig.data[5].y = mg_pos.y
        self.fig.data[6].x = mg_neg.x
        self.fig.data[6].y = mg_neg.y

        # ideal separator at index 7
        if mean_pos is not None and mean_neg is not None:
            mean_pos_a = np.asarray(mean_pos, dtype=float)
            mean_neg_a = np.asarray(mean_neg, dtype=float)
            mid = (mean_pos_a + mean_neg_a) / 2
            direction = mean_pos_a - mean_neg_a
            x_vals = np.linspace(_X_MIN, _X_MAX, 300)
            if not np.isclose(direction[1], 0.0):
                y_vals = mid[1] - (direction[0] / direction[1]) * (x_vals - mid[0])
                self.fig.data[7].x = x_vals.tolist()
                self.fig.data[7].y = y_vals.tolist()
            else:
                self.fig.data[7].x = [mid[0], mid[0]]
                self.fig.data[7].y = [_Y_MIN, _Y_MAX]
        else:
            self.fig.data[7].x = []
            self.fig.data[7].y = []

        # Re-open/refresh in browser
        self.fig.show()

    def clear(self):
        """Reset all traces to empty without destroying the figure."""
        for trace in self.fig.data:
            trace.x = []
            trace.y = []
        self.fig.show()
