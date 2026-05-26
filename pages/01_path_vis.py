"""Page 1: 2-D Path Visualisation — step-by-step comparison of iteration paths."""

import time
import streamlit as st
import numpy as np

from problems import PROBLEM_1
from methods import barrier_method, penalty_method, alm_method
from viz import build_2d_path_figure, build_convergence_figure, build_stats_rows, METHOD_LABELS

st.set_page_config(page_title="路径可视化对比", page_icon="🗺️", layout="wide")

mdtext=r"""
假设外层的障碍参数固定为 $\mu$（比如 $\mu = 0.1$），我们需要求解：

$$
\min \; f(x) - \mu \sum \ln(-g(x))
$$

这个子问题要用牛顿法求解。图中的**每一个蓝色节点**代表：

> **在当前的 $\mu$ 下，做完一次【牛顿方向计算 + 线搜索（确定步长）】后，临时到达的位置点。**

不是外层 $\mu$ 的更新，**是内层求解器为了走到该 $\mu$ 下的最优解，中间迈出的一步**。
"""

st.markdown("""
<style>
.katex-display > .katex { font-size: 1.7em !important; }
.katex { font-size: 1.25em !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 矩阵计算与优化  第五次pre  21组")
st.markdown("---")

st.header("场景一：2-D 路径可视化对比（步进式）")

st.markdown(r"""
**问题**：
$$
\min_{x_1,x_2} \; (x_1-2.5)^2 + 2(x_2-1.5)^2
\quad \text{s.t.} \quad
x_1^2 + x_2^2 \leq 4,\; x_1 \geq 0,\; x_2 \geq 0
$$
""")
st.markdown(f"理论最优解：**x*** ≈ `({PROBLEM_1['x_opt'][0]:.4f}, {PROBLEM_1['x_opt'][1]:.4f})`，"
            f"f* = `{PROBLEM_1['f_opt']:.4f}`")

# ── Run button ──────────────────────────────────────────────────────────────
col_btn, _ = st.columns([1, 3])
with col_btn:
    run = st.button("▶ 运行三种算法", type="primary", use_container_width=True)

if "p1_results" not in st.session_state:
    st.session_state.p1_results = None
if "p1_step" not in st.session_state:
    st.session_state.p1_step = 0
if "p1_auto" not in st.session_state:
    st.session_state.p1_auto = False

if run:
    prob = PROBLEM_1
    with st.spinner("正在运行三种算法…"):
        _, s_bar = barrier_method(prob, prob["x0_feasible"],
                                  mu0=1.0, tau=0.4, tol=1e-6,
                                  max_outer=30, max_inner=200,
                                  track_inner=True)
        _, s_pen = penalty_method(prob, prob["x0_infeasible"],
                                  sigma0=1.0, beta=5.0, tol=1e-6,
                                  max_outer=40, max_inner=200,
                                  track_inner=True)
        _, s_alm = alm_method(prob, prob["x0_infeasible"],
                              sigma0=1.0, beta=3.0, tol=1e-6,
                              max_outer=30, max_inner=200,
                              track_inner=True)
        st.session_state.p1_results = {
            "barrier": s_bar,
            "penalty": s_pen,
            "alm": s_alm,
        }
        st.session_state.p1_step = 0
        st.session_state.p1_auto = False
    st.rerun()

if st.session_state.p1_results is not None:
    results = st.session_state.p1_results
    max_step = max(len(s["path"]) for s in results.values()) - 1
    step = st.session_state.p1_step

    # ── Step controls: buttons instead of slider ────────────────────────────
    c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
    with c0:
        st.markdown(f"### 第 **{step}** / {max_step} 步")
    with c1:
        if st.button("⏮ 回退", use_container_width=True, disabled=(step == 0)):
            st.session_state.p1_step = max(0, step - 1)
            st.rerun()
    with c2:
        if st.button("▶ 下一步", type="primary", use_container_width=True,
                     disabled=(step >= max_step)):
            st.session_state.p1_step = min(max_step, step + 1)
            st.rerun()
    with c3:
        if st.button("⏭ 跳至末尾", use_container_width=True, disabled=(step >= max_step)):
            st.session_state.p1_step = max_step
            st.rerun()
    with c4:
        auto = st.checkbox("⏯ 自动", key="p1_auto")

    # speed selector for auto-play
    if auto:
        speed = st.selectbox("速度", ["快 (0.15s)", "中 (0.3s)", "慢 (0.6s)"],
                             index=1, key="p1_speed",
                             label_visibility="collapsed")

    # ── Build partial results for current step ──────────────────────────────
    partial = {}
    for method, st_m in results.items():
        full_path = st_m["path"]
        n = min(step + 1, len(full_path))
        partial[method] = {
            **{k: v for k, v in st_m.items() if k != "path"},
            "path": full_path[:n],
            "final_obj": PROBLEM_1["f"](full_path[n - 1]),
            "final_violation": max(max(0.0, gi(full_path[n - 1]))
                                   for gi in PROBLEM_1["g"]),
        }

    # ── Current step metrics ────────────────────────────────────────────────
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
    st.plotly_chart(build_2d_path_figure(PROBLEM_1, partial),
                    use_container_width=True, key="p1_path_chart")
    st.plotly_chart(build_convergence_figure(partial, PROBLEM_1),
                    use_container_width=True, key="p1_conv_chart")

    with st.expander("📋 最终统计（全部迭代完成后的结果）", expanded=False):
        st.dataframe(build_stats_rows(results), use_container_width=True, hide_index=True)

    # ── Auto-play ────────────────────────────────────────────────────────────
    if auto and st.session_state.p1_step < max_step:
        delay = {"快 (0.15s)": 0.15, "中 (0.3s)": 0.3, "慢 (0.6s)": 0.6}.get(
            st.session_state.get("p1_speed", "中 (0.3s)"), 0.3)
        time.sleep(delay)
        st.session_state.p1_step += 1
        st.rerun()
    st.markdown(mdtext)
else:
    st.info("👆 点击上方按钮运行三种算法，然后使用 **▶ 下一步** 按钮逐步观察迭代过程。")
