"""Page 3: Batch random QP with many constraints — real-time speed comparison."""

import time
import streamlit as st
import numpy as np

from problems import generate_random_qp_batch
from methods import barrier_method, penalty_method, alm_method
from timer_utils import BatchProgress
from viz import build_batch_bar_chart, build_time_scatter, METHOD_LABELS

st.set_page_config(page_title="大量约束批量测试", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.katex-display > .katex { font-size: 1.7em !important; }
.katex { font-size: 1.25em !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 矩阵计算与优化  第五次pre  21组")
st.markdown("---")

st.header("场景三：大量不等式约束 — 批量随机测试")

st.markdown(r"""
**问题形式**：
$$
\min_{x \in \mathbb{R}^n} \; \frac{1}{2}x^T Q x + c^T x
\quad \text{s.t.} \quad
A x \leq b
$$
其中 $Q \succ 0$（正定），$A \in \mathbb{R}^{m \times n}$，$m \gg n$。
每个随机生成的问题有 $n$ 个变量、$m$ 个线性不等式约束。
""")
st.markdown("""
随机生成 **N 个 QP** 问题，三种方法逐一求解相同的问题集，实时对比求解速度。
""")

c1, c2 = st.columns(2)
with c1:
    n_problems = st.slider("问题数量", 10, 200, 60, 10,
                           help="问题越多统计越可靠。Streamlit Cloud 建议 ≤ 100。")
with c2:
    n_vars = st.slider("变量数 (n)", 5, 20, 8)
    n_constraints = st.slider("约束数 (m)", 20, 150, 60, help="m ≫ n 体现大量约束场景")

run = st.button("▶ 开始批量测试", type="primary", use_container_width=True)

if "p3_batch_results" not in st.session_state:
    st.session_state.p3_batch_results = None

if run:
    with st.spinner(f"正在生成 {n_problems} 个随机 QP…"):
        problems = generate_random_qp_batch(n_problems, n=n_vars, m=n_constraints, seed=42)

    bp = BatchProgress(n_problems)

    status_area = st.empty()
    progress_bars = {
        "barrier": st.empty(),
        "penalty": st.empty(),
        "alm": st.empty(),
    }
    chart_area = st.empty()

    method_order = [
        ("barrier", "内点法 (Barrier)"),
        ("penalty", "外点法 (Penalty)"),
        ("alm", "乘子法 (ALM)"),
    ]

    for method_key, method_label in method_order:
        t0 = time.perf_counter()
        for idx, prob in enumerate(problems):
            t_start = time.perf_counter()
            try:
                if method_key == "barrier":
                    _, s = barrier_method(prob, prob["x0_feasible"],
                                          mu0=1.0, tau=0.5, tol=1e-4,
                                          max_outer=20, max_inner=100, track_path=False)
                elif method_key == "penalty":
                    _, s = penalty_method(prob, prob["x0_infeasible"],
                                          sigma0=1.0, beta=5.0, tol=1e-4,
                                          max_outer=25, max_inner=100, track_path=False)
                else:
                    _, s = alm_method(prob, prob["x0_infeasible"],
                                      sigma0=1.0, beta=3.0, tol=1e-4,
                                      max_outer=20, max_inner=100, track_path=False)
                elapsed = time.perf_counter() - t_start
                bp.record(method_key, elapsed, s["final_obj"], s["final_violation"])
            except Exception:
                bp.record(method_key, 999.0, 0.0, 1.0)

            if (idx + 1) % max(1, n_problems // 10) == 0 or idx == n_problems - 1:
                counts = bp.counts
                elapsed_total = time.perf_counter() - t0
                lines = [f"**{method_label}** 进度：{counts.get(method_key, 0)}/{n_problems}  |  已用时 {elapsed_total:.1f}s"]
                for mk in counts:
                    if mk != method_key:
                        lines.append(f"{METHOD_LABELS.get(mk, mk)}：{counts[mk]}/{n_problems}（已完成）")
                status_area.markdown("\n\n".join(lines))
                for mk, bar in progress_bars.items():
                    done = counts.get(mk, 0)
                    bar.progress(done / n_problems, text=f"{METHOD_LABELS.get(mk, mk)}：{done}/{n_problems}")
                if counts.get("barrier", 0) > 0:
                    try:
                        chart_area.plotly_chart(build_batch_bar_chart(bp),
                                                 use_container_width=True,
                                                 key=f"batch_live_{method_key}_{idx}")
                    except Exception:
                        pass

    status_area.success("✅ 所有方法完成！")
    st.session_state.p3_batch_results = bp

if st.session_state.p3_batch_results is not None:
    bp = st.session_state.p3_batch_results

    st.subheader("📊 结果总览")
    st.plotly_chart(build_batch_bar_chart(bp), use_container_width=True, key="batch_bar_final")
    st.plotly_chart(build_time_scatter(bp), use_container_width=True, key="batch_scatter_final")

    st.subheader("详细统计")
    summ = bp.summary()
    rows = []
    for method in summ:
        rows.append({
            "方法": METHOD_LABELS.get(method, method),
            "解决数量": summ[method]["solved"],
            "总耗时 (s)": f"{summ[method]['total_time']:.3f}",
            "平均耗时 (s)": f"{summ[method]['avg_time']:.4f}",
            "最短 (s)": f"{summ[method]['min_time']:.4f}",
            "最长 (s)": f"{summ[method]['max_time']:.4f}",
            "平均 f(x)": f"{summ[method]['avg_obj']:.4f}",
            "平均违反": f"{summ[method]['avg_violation']:.2e}",
        })
    st.dataframe(rows, use_container_width=True, hide_index=True)

    with st.expander("🔍 分析与结论", expanded=True):
        st.markdown(r"""
- **内点法**：每次迭代需构建含 $m$ 个对偶变量的子问题，$m$ 大时每步代价上升；
  但对线性约束（Hessian $=0$），KKT 系统可化简。
- **外点法**：每步梯度遍历违反约束即可，对 $m$ 扩展性好；
  但随着 $\sigma$ 增大时病态加剧（条件数 $O(\sigma)$），内层需要更多迭代。
- **乘子法**：乘子更新只需 $O(m)$，内层子问题条件数受控（$\sigma$ 不需极大），
  在大规模问题上通常整体最优。活跃约束的乘子自然收敛到正值，非活跃的归零。
""")
