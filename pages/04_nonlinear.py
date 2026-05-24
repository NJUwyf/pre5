"""Page 4: Strongly Nonlinear Constraints — step-by-step comparison."""

import time
import streamlit as st
import numpy as np

from problems import PROBLEM_4
from methods import barrier_method, penalty_method, alm_method
from viz import build_2d_path_figure, build_convergence_figure, build_stats_rows, METHOD_LABELS

st.set_page_config(page_title="强非线性约束", page_icon="🌀", layout="wide")

st.markdown("""
<style>
.katex-display > .katex { font-size: 1.7em !important; }
.katex { font-size: 1.25em !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 矩阵计算与优化  第五次pre  21组")
st.markdown("---")

st.header("场景四：强非线性约束 — 步进式对比")

st.markdown(r"""
**问题**：
$$
\begin{aligned}
\min_{x_1,x_2} \;& (x_1-1)^2 + (x_2-1)^2 \\
\text{s.t.} \;& e^{x_1} + x_2^3 \leq e + 1 \\
& \sin\!\left(\frac{\pi x_1}{2}\right) + \cos\!\left(\frac{\pi x_2}{2}\right) \leq 1 \\
& x_1 \geq 0,\; x_2 \geq 0
\end{aligned}
$$
""")
st.markdown(f"理论最优解：**x*** = `({PROBLEM_4['x_opt'][0]:.4f}, {PROBLEM_4['x_opt'][1]:.4f})`，f* = `{PROBLEM_4['f_opt']:.4f}`")
st.caption(r"约束 $e^{x}$、$x^3$、$\sin$、$\cos$ 均具有非零曲率 — 约束 Hessian 非零，对算法提出挑战。")

# ── Run ─────────────────────────────────────────────────────────────────────
col_btn, _ = st.columns([1, 3])
with col_btn:
    run = st.button("▶ 运行三种算法", type="primary", use_container_width=True)

if "p4_results" not in st.session_state:
    st.session_state.p4_results = None
if "p4_step" not in st.session_state:
    st.session_state.p4_step = 0
if "p4_auto" not in st.session_state:
    st.session_state.p4_auto = False

if run:
    prob = PROBLEM_4
    with st.spinner("运行中（非线性约束子问题较难，请稍候）…"):
        _, s_bar = barrier_method(prob, prob["x0_feasible"],
                                  mu0=1.0, tau=0.4, tol=1e-6,
                                  max_outer=30, max_inner=300,
                                  track_inner=True)
        _, s_pen = penalty_method(prob, prob["x0_infeasible"],
                                  sigma0=1.0, beta=5.0, tol=1e-6,
                                  max_outer=40, max_inner=300,
                                  track_inner=True)
        _, s_alm = alm_method(prob, prob["x0_infeasible"],
                              sigma0=1.0, beta=3.0, tol=1e-6,
                              max_outer=30, max_inner=300,
                              track_inner=True)
        st.session_state.p4_results = {
            "barrier": s_bar,
            "penalty": s_pen,
            "alm": s_alm,
        }
        st.session_state.p4_step = 0
        st.session_state.p4_auto = False
    st.rerun()

if st.session_state.p4_results is not None:
    results = st.session_state.p4_results
    max_step = max(len(s["path"]) for s in results.values()) - 1
    step = st.session_state.p4_step

    # ── Step controls ───────────────────────────────────────────────────────
    c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
    with c0:
        st.markdown(f"### 第 **{step}** / {max_step} 步")
    with c1:
        if st.button("⏮ 回退", use_container_width=True, disabled=(step == 0)):
            st.session_state.p4_step = max(0, step - 1)
            st.rerun()
    with c2:
        if st.button("▶ 下一步", type="primary", use_container_width=True,
                     disabled=(step >= max_step)):
            st.session_state.p4_step = min(max_step, step + 1)
            st.rerun()
    with c3:
        if st.button("⏭ 跳至末尾", use_container_width=True, disabled=(step >= max_step)):
            st.session_state.p4_step = max_step
            st.rerun()
    with c4:
        auto = st.checkbox("⏯ 自动", key="p4_auto")
    if auto:
        speed = st.selectbox("速度", ["快 (0.15s)", "中 (0.3s)", "慢 (0.6s)"],
                             index=1, key="p4_speed", label_visibility="collapsed")

    # ── Build partial results ───────────────────────────────────────────────
    partial = {}
    for method, st_m in results.items():
        full_path = st_m["path"]
        n = min(step + 1, len(full_path))
        partial[method] = {
            **{k: v for k, v in st_m.items() if k != "path"},
            "path": full_path[:n],
            "final_obj": PROBLEM_4["f"](full_path[n - 1]),
            "final_violation": max(max(0.0, gi(full_path[n - 1]))
                                   for gi in PROBLEM_4["g"]),
        }

    # ── Metrics ─────────────────────────────────────────────────────────────
    cols = st.columns(3)
    for ci, (method, label) in enumerate([
        ("barrier", "内点法 (Barrier)"), ("penalty", "外点法 (Penalty)"),
        ("alm", "乘子法 (ALM)")
    ]):
        st_m = partial[method]
        with cols[ci]:
            cur = min(step, len(results[method]["path"]) - 1)
            st.metric(f"{label}",
                      f"f={st_m['final_obj']:.6f}",
                      delta=f"步 {cur}/{len(results[method]['path'])-1}",
                      delta_color="off")

    # ── Charts ──────────────────────────────────────────────────────────────
    st.plotly_chart(build_2d_path_figure(PROBLEM_4, partial, grid_n=120),
                    use_container_width=True, key="p4_path_chart")
    st.plotly_chart(build_convergence_figure(partial, PROBLEM_4),
                    use_container_width=True, key="p4_conv_chart")

    with st.expander("📋 最终统计（全部迭代完成）", expanded=False):
        st.dataframe(build_stats_rows(results), use_container_width=True, hide_index=True)

    with st.expander("🔍 分析与结论", expanded=True):
        st.markdown(r"""
- **内点法**（蓝色）：需要计算约束 Hessian $\nabla^2 g_i$ 并在 Newton 步中包含约束曲率项。
  完整利用二阶信息，理论上局部收敛最快，但对非线性约束的 Hessian 计算代价高。
  路径从 $(0.1, 1.0)$ 出发（严格可行），沿非线性可行域内部趋近 $(1,1)$。
- **外点法**（红色）：惩罚项 Hessian 在 $g(x)=0$ 处不连续，完全忽略约束曲率信息。
  梯度在非线性约束边界附近变化剧烈，步长控制困难，可能发生振荡。
- **乘子法**（绿色）：通过乘子估计隐式捕获约束曲率，无需显式计算约束 Hessian。
  增广拉格朗日的 Hessian 包含曲率贡献，使用拟牛顿法（BFGS）鲁棒性较好。
""")

    # ── Auto-play ────────────────────────────────────────────────────────────
    if auto and st.session_state.p4_step < max_step:
        delay = {"快 (0.15s)": 0.15, "中 (0.3s)": 0.3, "慢 (0.6s)": 0.6}.get(
            st.session_state.get("p4_speed", "中 (0.3s)"), 0.3)
        time.sleep(delay)
        st.session_state.p4_step += 1
        st.rerun()

else:
    st.info("👆 点击上方按钮运行。非线性约束子问题求解较慢，请耐心等待。使用 **▶ 下一步** 逐步观察。")
