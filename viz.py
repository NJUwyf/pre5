"""Plotly-based visualisation helpers for the Streamlit app."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── colour palette ───────────────────────────────────────────────────────────
COLORS = {
    "barrier": "#1f77b4",   # blue
    "penalty": "#d62728",   # red
    "alm": "#2ca02c",       # green
    "feasible": "rgba(180,220,180,0.35)",
    "infeasible": "rgba(255,200,200,0.25)",
    "optimum": "gold",
    "start_feasible": "cyan",
    "start_infeasible": "magenta",
}

METHOD_LABELS = {
    "barrier": "内点法 (Barrier)",
    "penalty": "外点法 (Penalty)",
    "alm": "乘子法 (ALM)",
}


# ── 2-D Path Comparison ──────────────────────────────────────────────────────

def build_2d_path_figure(prob, results, grid_n=150):
    """Build a 2-D contour + path figure for a single problem.

    Parameters
    ----------
    prob : dict   problem definition (needs f, g, bounds)
    results : dict  {"barrier": stats, "penalty": stats, "alm": stats}
    grid_n : int    number of grid points per axis
    """
    lo, hi = prob.get("bounds", (-0.5, 3.5))
    xs = np.linspace(lo, hi, grid_n)
    ys = np.linspace(lo, hi, grid_n)
    X, Y = np.meshgrid(xs, ys)

    # ── objective contour ──
    Z = np.zeros_like(X)
    for i in range(grid_n):
        for j in range(grid_n):
            Z[j, i] = prob["f"](np.array([X[j, i], Y[j, i]]))

    # ── feasible mask ──
    Feas = np.ones_like(X, dtype=bool)
    for gi in prob["g"]:
        for i in range(grid_n):
            for j in range(grid_n):
                if gi(np.array([X[j, i], Y[j, i]])) > 1e-8:
                    Feas[j, i] = False

    fig = go.Figure()

    # feasible region
    if Feas.any():
        fig.add_trace(go.Heatmap(
            x=xs, y=ys, z=Feas.astype(float),
            colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(150,210,150,0.25)"]],
            showscale=False, zmin=0, zmax=1,
            name="可行域", hoverinfo="skip",
        ))

    # objective contours
    levels = np.linspace(Z.min(), Z.max(), 20)
    fig.add_trace(go.Contour(
        x=xs, y=ys, z=Z,
        contours=dict(start=Z.min(), end=Z.max(), size=(Z.max() - Z.min()) / 18,
                      coloring="lines"),
        line=dict(width=1, color="lightgrey"),
        showscale=False, name="目标函数等值线", hoverinfo="skip",
    ))

    # constraint boundaries
    for gi in prob["g"]:
        Zg = np.zeros_like(X)
        for i in range(grid_n):
            for j in range(grid_n):
                Zg[j, i] = gi(np.array([X[j, i], Y[j, i]]))
        fig.add_trace(go.Contour(
            x=xs, y=ys, z=Zg,
            contours=dict(start=0, end=0, size=1, coloring="lines"),
            line=dict(width=2, color="black"),
            showscale=False, name="约束边界 g(x)=0", hoverinfo="skip",
        ))

    # paths
    for method, st in results.items():
        if st is None or "path" not in st or len(st["path"]) < 2:
            continue
        pts = np.array(st["path"])
        fig.add_trace(go.Scatter(
            x=pts[:, 0], y=pts[:, 1],
            mode="lines+markers",
            marker=dict(size=5, symbol="circle"),
            line=dict(width=2.5, color=COLORS.get(method, "black")),
            name=METHOD_LABELS.get(method, method),
            hovertemplate="x₁=%{x:.4f}<br>x₂=%{y:.4f}<extra></extra>",
        ))

    # known optimum
    if prob.get("x_opt") is not None:
        xo = prob["x_opt"]
        fig.add_trace(go.Scatter(
            x=[xo[0]], y=[xo[1]],
            mode="markers",
            marker=dict(size=12, symbol="star", color=COLORS["optimum"],
                        line=dict(width=1.5, color="black")),
            name="理论最优解",
        ))

    fig.update_layout(
        title="三种算法路径对比",
        xaxis_title="x₁", yaxis_title="x₂",
        xaxis=dict(scaleanchor="y", scaleratio=1, constrain="domain"),
        yaxis=dict(scaleanchor="x", scaleratio=1),
        height=700,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="closest",
    )
    return fig


# ── Convergence plots ────────────────────────────────────────────────────────

def build_convergence_figure(results, prob, dist_opt=True):
    """Distance to optimum and constraint violation vs outer iteration."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("到最优解的距离", "约束违反量"),
                        horizontal_spacing=0.12)

    x_opt = prob.get("x_opt")

    for method, st in results.items():
        if st is None or "path" not in st or len(st["path"]) < 2:
            continue
        pts = np.array(st["path"])
        iters = list(range(len(pts)))
        color = COLORS.get(method, "black")
        label = METHOD_LABELS.get(method, method)

        if x_opt is not None:
            dists = [np.linalg.norm(p - x_opt) for p in pts]
            fig.add_trace(go.Scatter(
                x=iters, y=dists, mode="lines+markers",
                name=label, legendgroup=method,
                line=dict(color=color), marker=dict(size=4),
            ), row=1, col=1)

        viol = [max(max(0.0, gi(p)) for gi in prob["g"]) for p in pts]
        fig.add_trace(go.Scatter(
            x=iters, y=viol, mode="lines+markers",
            name=label, legendgroup=method, showlegend=(x_opt is None),
            line=dict(color=color), marker=dict(size=4),
        ), row=1, col=2)

    fig.update_xaxes(title_text="外层迭代", row=1, col=1)
    fig.update_xaxes(title_text="外层迭代", row=1, col=2)
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ── Batch comparison charts ──────────────────────────────────────────────────

def build_batch_bar_chart(bp):
    """Horizontal bar chart comparing batch results."""
    summary = bp.summary()
    methods = list(summary.keys())
    total_times = [summary[m]["total_time"] for m in methods]
    avg_times = [summary[m]["avg_time"] for m in methods]
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    colors = [COLORS.get(m, "#333") for m in methods]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("总耗时 (秒)", "平均每题耗时 (秒)"),
                        horizontal_spacing=0.15)

    fig.add_trace(go.Bar(
        x=total_times, y=labels, orientation="h",
        marker_color=colors, text=[f"{t:.3f}s" for t in total_times],
        textposition="outside",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=avg_times, y=labels, orientation="h",
        marker_color=colors, text=[f"{t:.4f}s" for t in avg_times],
        textposition="outside",
    ), row=1, col=2)

    fig.update_layout(
        height=300,
        margin=dict(l=20, r=80, t=40, b=20),
        showlegend=False,
    )
    return fig


def build_time_scatter(bp):
    """Scatter plot of per-problem solve times."""
    fig = go.Figure()
    for method in bp.solved:
        times = bp.times[method]
        fig.add_trace(go.Scatter(
            x=list(range(1, len(times) + 1)), y=times,
            mode="markers",
            marker=dict(size=6, opacity=0.6, color=COLORS.get(method)),
            name=METHOD_LABELS.get(method, method),
        ))
    fig.update_layout(
        title="每道题的求解时间",
        xaxis_title="问题编号", yaxis_title="耗时 (秒)",
        height=350,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def build_illcond_success_figure(conds, success):
    """Line chart: success rate vs condition number for each method."""
    fig = go.Figure()
    for method in success:
        fig.add_trace(go.Scatter(
            x=conds, y=success[method],
            mode="lines+markers",
            name=METHOD_LABELS.get(method, method),
            line=dict(width=2, color=COLORS.get(method)),
            marker=dict(size=6),
        ))
    fig.update_layout(
        title="收敛成功率 vs 约束矩阵条件数",
        xaxis=dict(title="条件数 κ(A)", type="log"),
        yaxis=dict(title="成功率", range=[-0.05, 1.05]),
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


# ── Helper: build a compact stats table ──────────────────────────────────────

def build_stats_rows(results):
    """Return a list of dict rows for a comparison table."""
    rows = []
    for method, st in results.items():
        if st is None:
            continue
        rows.append({
                "方法": METHOD_LABELS.get(method, method),
                "外层迭代": st.get("outer_iters", "—"),
                "内层总迭代": st.get("inner_iters", "—"),
                "耗时 (ms)": f"{st.get('time', 0) * 1000:.1f}",
                "最终 f(x)": f"{st.get('final_obj', 0):.6f}",
                "约束违反": f"{st.get('final_violation', 0):.2e}",
            })
    return rows
