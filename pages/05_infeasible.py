"""Page 5: Infeasible Start — step-by-step comparison with Phase I visible."""

import time
import streamlit as st
import numpy as np

from problems import PROBLEM_5, INFEASIBLE_STARTS
from methods import barrier_method, penalty_method, alm_method, find_feasible_point
from viz import build_2d_path_figure, build_convergence_figure, METHOD_LABELS

st.set_page_config(page_title="不可行初值", page_icon="🚀", layout="wide")

st.markdown("""
<style>
.katex-display > .katex { font-size: 1.7em !important; }
.katex { font-size: 1.25em !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("# 矩阵计算与优化  第五次pre  21组")
st.markdown("---")

st.header("场景五：不可行初值 — 步进式对比")

st.markdown(r"""
**问题**（同场景一）：
$$
\min_{x_1,x_2} \; (x_1-2.5)^2 + 2(x_2-1.5)^2
\quad \text{s.t.} \quad
x_1^2 + x_2^2 \leq 4,\; x_1 \geq 0,\; x_2 \geq 0
$$
""")
st.markdown(f"理论最优解：**x*** ≈ `({PROBLEM_5['x_opt'][0]:.4f}, {PROBLEM_5['x_opt'][1]:.4f})`")
st.caption("从不可行初值出发。内点法需要先 **Phase I** 寻找可行点，外点法和 ALM 直接启动。")

severity = st.radio("选择初值不可行程度",
                    [s[0] for s in INFEASIBLE_STARTS], horizontal=True,
                    key="p5_severity")
sel = next(s for s in INFEASIBLE_STARTS if s[0] == severity)
x0_start = sel[1]

st.markdown(f"初始点 **x⁰** = `({x0_start[0]:.2f}, {x0_start[1]:.2f})`")
for i, gi in enumerate(PROBLEM_5["g"]):
    gv = gi(x0_start)
    if gv > 0:
        st.markdown(f"- g{i+1}(x⁰) = {gv:.4f} > 0 ❌")
    else:
        st.markdown(f"- g{i+1}(x⁰) = {gv:.4f} ✓")

col_btn, _ = st.columns([1, 3])
with col_btn:
    run = st.button("▶ 运行三种算法", type="primary", use_container_width=True)

# ── Session state ───────────────────────────────────────────────────────────
if "p5_results" not in st.session_state:
    st.session_state.p5_results = None
if "p5_step" not in st.session_state:
    st.session_state.p5_step = 0
if "p5_auto" not in st.session_state:
    st.session_state.p5_auto = False
if "p5_last_severity" not in st.session_state:
    st.session_state.p5_last_severity = severity

if severity != st.session_state.p5_last_severity:
    st.session_state.p5_step = 0
    st.session_state.p5_auto = False
    st.session_state.p5_last_severity = severity

if run:
    prob = PROBLEM_5
    with st.spinner("运行中…"):
        feas_pt, p1_iters, p1_path = find_feasible_point(prob, x0_start, max_iter=300)
        feas_ok = all(gi(feas_pt) < 0 for gi in prob["g"])

        if feas_ok:
            _, s_bar = barrier_method(prob, feas_pt,
                                      mu0=1.0, tau=0.4, tol=1e-6,
                                      max_outer=30, max_inner=200)
            s_bar["combined_path"] = p1_path + s_bar["path"]
            s_bar["phase1_len"] = len(p1_path)
            s_bar["phase1_iters"] = p1_iters
            s_bar["phase1_point"] = feas_pt
        else:
            s_bar = None

        _, s_pen = penalty_method(prob, x0_start,
                                  sigma0=1.0, beta=8.0, tol=1e-6,
                                  max_outer=50, max_inner=200)
        _, s_alm = alm_method(prob, x0_start,
                              sigma0=1.0, beta=4.0, tol=1e-6,
                              max_outer=30, max_inner=200)

        st.session_state.p5_results = {
            "barrier": s_bar,
            "penalty": s_pen,
            "alm": s_alm,
        }
        st.session_state.p5_step = 0
        st.session_state.p5_auto = False
        st.session_state.p5_feas_ok = feas_ok
    st.rerun()

if st.session_state.p5_results is not None:
    results = st.session_state.p5_results
    feas_ok = st.session_state.get("p5_feas_ok", False)

    max_step = 0
    for method, st_m in results.items():
        if st_m is None:
            continue
        p = st_m.get("combined_path", st_m["path"])
        max_step = max(max_step, len(p) - 1)

    step = st.session_state.p5_step

    # ── Step controls: buttons ──────────────────────────────────────────────
    c0, c1, c2, c3, c4 = st.columns([2, 1, 1, 1, 1])
    with c0:
        st.markdown(f"### 第 **{step}** / {max_step} 步")
    with c1:
        if st.button("⏮ 回退", use_container_width=True, disabled=(step == 0)):
            st.session_state.p5_step = max(0, step - 1)
            st.rerun()
    with c2:
        if st.button("▶ 下一步", type="primary", use_container_width=True,
                     disabled=(step >= max_step)):
            st.session_state.p5_step = min(max_step, step + 1)
            st.rerun()
    with c3:
        if st.button("⏭ 跳至末尾", use_container_width=True, disabled=(step >= max_step)):
            st.session_state.p5_step = max_step
            st.rerun()
    with c4:
        auto = st.checkbox("⏯ 自动", key="p5_auto")

    if auto:
        speed = st.selectbox("速度", ["快 (0.15s)", "中 (0.3s)", "慢 (0.6s)"],
                             index=1, key="p5_speed", label_visibility="collapsed")

    # ── Phase I info ────────────────────────────────────────────────────────
    if feas_ok and results["barrier"] is not None:
        p1_len = results["barrier"]["phase1_len"]
        p1_iters = results["barrier"]["phase1_iters"]
        p1_pt = results["barrier"]["phase1_point"]
        if step < p1_len:
            st.info(f"🔍 当前处于 **Phase I**（寻找可行点）："
                    f"从不可行点出发，当前步 {step}/{p1_len-1}，"
                    f"目标：找到满足 $g_i(x) < 0$ 的点。")
        else:
            st.success(f"✅ Phase I 完成（{p1_iters} 次内部迭代）→ 找到可行点 "
                       f"`({p1_pt[0]:.4f}, {p1_pt[1]:.4f})`，随后启动内点法主算法。")
    elif not feas_ok:
        st.warning("⚠️ Phase I 未找到严格可行点，内点法无法运行。")

    # ── Build partial results ───────────────────────────────────────────────
    partial = {}
    for method, st_m in results.items():
        if st_m is None:
            continue
        full_path = st_m.get("combined_path", st_m["path"])
        n = min(step + 1, len(full_path))
        cur_pt = full_path[n - 1]
        partial[method] = {
            **{k: v for k, v in st_m.items()
               if k not in ("path", "combined_path", "phase1_path")},
            "path": full_path[:n],
            "final_obj": PROBLEM_5["f"](cur_pt),
            "final_violation": max(max(0.0, gi(cur_pt))
                                   for gi in PROBLEM_5["g"]),
        }

    # ── Metrics ─────────────────────────────────────────────────────────────
    cols = st.columns(3)
    for ci, (method, label) in enumerate([
        ("barrier", "内点法 (Barrier)"), ("penalty", "外点法 (Penalty)"),
        ("alm", "乘子法 (ALM)")
    ]):
        if method not in partial:
            with cols[ci]:
                st.metric(f"{label}", "✗ 失败", delta="需要可行初值")
            continue

        st_m = results[method]
        p_full = st_m.get("combined_path", st_m["path"])
        cur = min(step, len(p_full) - 1)
        p1_len = st_m.get("phase1_len", 0)
        if method == "barrier" and step < p1_len:
            phase_label = f"Phase I 步 {cur}/{len(p_full)-1}"
        else:
            phase_label = f"步 {cur}/{len(p_full)-1}"

        with cols[ci]:
            st.metric(f"{label}",
                      f"f={partial[method]['final_obj']:.6f}",
                      delta=phase_label, delta_color="off")

    # ── Charts ──────────────────────────────────────────────────────────────
    st.plotly_chart(build_2d_path_figure(PROBLEM_5, partial),
                    use_container_width=True, key="p5_path_chart")
    st.plotly_chart(build_convergence_figure(partial, PROBLEM_5),
                    use_container_width=True, key="p5_conv_chart")

    with st.expander("📋 最终统计（全部迭代完成）", expanded=False):
        rows = []
        for method, st_m in results.items():
            if st_m is None:
                rows.append({"方法": METHOD_LABELS.get(method, method),
                             "外层迭代": "—", "内层总迭代": "—",
                             "耗时 (ms)": "—", "最终 f(x)": "失败",
                             "约束违反": "—"})
            else:
                p1_extra = ""
                if method == "barrier":
                    p1_extra = f" + Phase I {st_m['phase1_iters']}次"
                rows.append({
                    "方法": METHOD_LABELS.get(method, method),
                    "外层迭代": f"{st_m.get('outer_iters', '—')}{p1_extra}",
                    "内层总迭代": st_m.get("inner_iters", "—"),
                    "耗时 (ms)": f"{st_m.get('time', 0) * 1000:.1f}",
                    "最终 f(x)": f"{st_m.get('final_obj', 0):.6f}",
                    "约束违反": f"{st_m.get('final_violation', 0):.2e}",
                })
        st.dataframe(rows, use_container_width=True, hide_index=True)

    with st.expander("🔍 分析与结论", expanded=True):
        st.markdown(r"""
- **内点法**（蓝色）：标准内点法严格要求可行初值。从不可行点出发时，
  **必须先执行 Phase I** 寻找可行点（图中蓝色路径的第一段），然后才能启动主算法。
  这增加了额外计算开销，Phase I 的迭代次数可能相当可观。
- **外点法**（红色）：天然接受不可行初值，直接从外部出发，
  惩罚项自动驱动迭代向可行域移动。初值越不可行惩罚越大修正力越强。实现最简单。
- **乘子法**（绿色）：同样接受不可行初值。第一次外层迭代等效于外点法
  （$\lambda^0=0$），随后乘子更新迅速改善精度，兼顾速度与精度。
""")

    # ── Auto-play ────────────────────────────────────────────────────────────
    if auto and st.session_state.p5_step < max_step:
        delay = {"快 (0.15s)": 0.15, "中 (0.3s)": 0.3, "慢 (0.6s)": 0.6}.get(
            st.session_state.get("p5_speed", "中 (0.3s)"), 0.3)
        time.sleep(delay)
        st.session_state.p5_step += 1
        st.rerun()

else:
    st.info("👆 选择不可行程度后，点击上方按钮运行。使用 **▶ 下一步** 观察 Phase I → 主算法全过程。")
