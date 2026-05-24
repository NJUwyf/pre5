"""Page 6: Ill-Conditioned Constraints — batch test with varying condition numbers."""

import time
import streamlit as st
import numpy as np

from problems import generate_illcond_batch
from methods import barrier_method, penalty_method, alm_method
from viz import build_illcond_success_figure, METHOD_LABELS

st.set_page_config(page_title="病态约束批量测试", page_icon="⚠️", layout="wide")

st.markdown("""
<style>
.katex-display > .katex { font-size: 1.7em !important; }
.katex { font-size: 1.25em !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 矩阵计算与优化  第五次pre  21组")
st.markdown("---")

st.header("场景六：病态约束 — 鲁棒性批量测试")

st.markdown(r"""
**问题形式**：
$$
\min_{x \in \mathbb{R}^n} \; \frac{1}{2}x^T Q x + c^T x
\quad \text{s.t.} \quad
A x \leq b
$$
其中约束矩阵 $A$ 通过 SVD 构造，条件数 $\kappa(A)$ 从 $10^1$ 到 $10^8$ 对数分布。
测试每种方法在不同病态程度下的收敛成功率。
""")
st.markdown("""
成功标准：最终约束违反 < 10⁻³。
""")

n_problems = st.slider("每个条件数级别的问题数", 3, 15, 5,
                       help="每个级别测试多个随机问题以获得可靠统计")

run = st.button("▶ 开始批量测试", type="primary", use_container_width=True)

if "p6_results" not in st.session_state:
    st.session_state.p6_results = None

if run:
    with st.spinner(f"正在生成 {n_problems}×50 个病态 QP…"):
        problems = generate_illcond_batch(n_problems * 50, n=8, m=25, seed=123)

    # Group by condition number (round to nearest power of 10)
    cond_groups = {}
    for p in problems:
        cnd = p.get("cond_A", 1)
        exp = round(np.log10(cnd))
        cnd_key = 10.0 ** exp
        cond_groups.setdefault(cnd_key, []).append(p)

    sorted_conds = sorted(cond_groups.keys())
    success = {m: [] for m in ["barrier", "penalty", "alm"]}
    cond_list = []

    status_area = st.empty()
    progress_bar = st.empty()
    chart_area = st.empty()

    total_groups = len(sorted_conds)
    for gi, cnd in enumerate(sorted_conds):
        group = cond_groups[cnd]
        cond_list.append(cnd)

        for method_key in ["barrier", "penalty", "alm"]:
            wins = 0
            for prob in group:
                try:
                    if method_key == "barrier":
                        _, s = barrier_method(prob, prob["x0_feasible"],
                                              mu0=1.0, tau=0.5, tol=1e-4,
                                              max_outer=20, max_inner=80, track_path=False)
                    elif method_key == "penalty":
                        _, s = penalty_method(prob, prob["x0_infeasible"],
                                              sigma0=1.0, beta=5.0, tol=1e-4,
                                              max_outer=25, max_inner=80, track_path=False)
                    else:
                        _, s = alm_method(prob, prob["x0_infeasible"],
                                          sigma0=1.0, beta=3.0, tol=1e-4,
                                          max_outer=20, max_inner=80, track_path=False)
                    if s["final_violation"] < 1e-3:
                        wins += 1
                except Exception:
                    pass
            success[method_key].append(wins / len(group))

        progress_bar.progress((gi + 1) / total_groups,
                              text=f"κ≈{cnd:.0e} ({gi+1}/{total_groups})")
        status_area.markdown(
            f"**κ ≈ {cnd:.0e}**  |  "
            f"内点法: {success['barrier'][-1]:.0%} | "
            f"外点法: {success['penalty'][-1]:.0%} | "
            f"乘子法: {success['alm'][-1]:.0%}"
        )

        if (gi + 1) % 3 == 0 or gi == total_groups - 1:
            try:
                chart_area.plotly_chart(
                    build_illcond_success_figure(cond_list, success),
                    use_container_width=True,
                    key=f"illcond_live_{gi}")
            except Exception:
                pass

    status_area.success("✅ 测试完成！")
    st.session_state.p6_results = (cond_list, success)

if st.session_state.p6_results is not None:
    cond_list, success = st.session_state.p6_results

    st.subheader("📊 收敛成功率 vs 约束矩阵条件数")
    st.plotly_chart(build_illcond_success_figure(cond_list, success),
                    use_container_width=True, key="illcond_final")

    st.subheader("鲁棒性阈值（成功率首次低于 80%）")
    threshold_rows = []
    for method in ["barrier", "penalty", "alm"]:
        thresh = "> 10⁸（始终成功）"
        for ci, cnd in enumerate(cond_list):
            if success[method][ci] < 0.8:
                thresh = f"κ ≈ {cnd:.1e}"
                break
        threshold_rows.append({
            "方法": METHOD_LABELS.get(method, method),
            "80% 成功率阈值": thresh,
            "最低成功率": f"{min(success[method]):.0%}",
        })
    st.dataframe(threshold_rows, use_container_width=True, hide_index=True)

    with st.expander("🔍 分析与结论", expanded=True):
        st.markdown(r"""
- **内点法**：约束近线性相关时 KKT 系统条件数 $\to \infty$，Newton 步数值误差大。
  简单实现未包含 inertia correction，中等病态即可能失败。
- **外点法**：惩罚项 Hessian 条件数以 $O(\sigma \cdot \kappa(A)^2)$ 增长，**病态被放大**，表现最差。
- **乘子法**：增广拉格朗日 Hessian 在乘子收敛时条件数有界。
  **三种方法中鲁棒性最强**，在较高条件数下仍可保持成功率。
""")
