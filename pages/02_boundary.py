"""Page 2: Boundary Optimum — optimum lies exactly on the constraint boundary."""

import streamlit as st

from problems import PROBLEM_2
from methods import barrier_method, penalty_method, alm_method
from viz import build_2d_path_figure, build_convergence_figure, build_stats_rows

st.set_page_config(page_title="边界最优解", page_icon="🎯", layout="wide")

st.markdown("""
<style>
.katex-display > .katex { font-size: 1.7em !important; }
.katex { font-size: 1.25em !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 矩阵计算与优化  第五次pre  21组")
st.markdown("---")

st.header("场景二：边界最优解")

st.markdown(r"""
**问题**：
$$
\min_{x_1,x_2} \; -x_1 - 2x_2
\quad \text{s.t.} \quad
x_1^2 + x_2^2 \leq 1,\; x_1 \geq 0,\; x_2 \geq 0
$$
""")
st.markdown(f"理论最优解：**x*** ≈ `({PROBLEM_2['x_opt'][0]:.4f}, {PROBLEM_2['x_opt'][1]:.4f})`，"
            f"f* = `{PROBLEM_2['f_opt']:.4f}`")
st.caption("最优解恰好在约束边界上（活跃约束），凸现三种方法的本质差异。")

col_btn, _ = st.columns([1, 3])
with col_btn:
    run = st.button("▶ 运行三种算法", type="primary", use_container_width=True)

if "p2_results" not in st.session_state:
    st.session_state.p2_results = None

if run:
    prob = PROBLEM_2
    with st.spinner("运行中…"):
        _, s_bar = barrier_method(prob, prob["x0_feasible"],
                                  mu0=1.0, tau=0.4, tol=1e-6, max_outer=40, max_inner=200)
        _, s_pen = penalty_method(prob, prob["x0_infeasible"],
                                  sigma0=1.0, beta=8.0, tol=1e-6, max_outer=50, max_inner=200)
        _, s_alm = alm_method(prob, prob["x0_infeasible"],
                              sigma0=1.0, beta=4.0, tol=1e-6, max_outer=30, max_inner=200)
        st.session_state.p2_results = {
            "barrier": s_bar,
            "penalty": s_pen,
            "alm": s_alm,
        }

if st.session_state.p2_results is not None:
    results = st.session_state.p2_results

    cols = st.columns(3)
    for ci, (method, label) in enumerate([
        ("barrier", "内点法"), ("penalty", "外点法"), ("alm", "乘子法 (ALM)")
    ]):
        st_m = results[method]
        with cols[ci]:
            viol = st_m["final_violation"]
            st.metric(f"{label}", f"f={st_m['final_obj']:.6f}",
                      delta=f"约束违反={viol:.2e}",
                      delta_color="off")

    st.plotly_chart(build_2d_path_figure(PROBLEM_2, results),
                    use_container_width=True, key="p2_path")
    st.plotly_chart(build_convergence_figure(results, PROBLEM_2),
                    use_container_width=True, key="p2_conv")

    st.subheader("详细统计")
    st.dataframe(build_stats_rows(results), use_container_width=True, hide_index=True)

    with st.expander("🔍 分析与结论", expanded=True):
        st.markdown(r"""
- **内点法**：最优解在边界上，内点法要求严格内点条件，因此迭代点沿中心路径趋近但**永不到达**边界。
  当 $\mu \to 0$ 时以 $O(\mu)$ 速率逼近，后期收敛减慢（线性阶段）。
- **外点法**：惩罚函数在 $g(x)=0$ 处梯度不连续，惩罚项 $\max(0,g)^2$ 的二阶导在边界处不存在。
  逼近边界的速率为 $O(1/\sigma)$，高精度需要极大的 $\sigma$。
- **乘子法**：乘子 $\lambda^k \to \lambda^*$ 精确捕捉活跃约束贡献，即使 $\sigma$ 有限也能精确定位边界最优解。
  这是 ALM 相对于外点法的核心优势。
""")
else:
    st.info("点击上方按钮开始演示。")
