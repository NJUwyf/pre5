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

    # ── Auto-play ────────────────────────────────────────────────────────────
    if auto and st.session_state.p4_step < max_step:
        delay = {"快 (0.15s)": 0.15, "中 (0.3s)": 0.3, "慢 (0.6s)": 0.6}.get(
            st.session_state.get("p4_speed", "中 (0.3s)"), 0.3)
        time.sleep(delay)
        st.session_state.p4_step += 1
        st.rerun()
    mdtext=r"""
**内点法（尤其是障碍函数内点法）并不一定能到达真正的边界最优点**，尤其当：

* 最优点在多个约束的交界处；
* 可行域几何形状“尖”“窄”；
* 初始点离“中心路径”较远；
* 障碍参数更新不够激进；

我们先分析这个问题本身。

---

**目标函数**：

$$ f(x)= (x_1-1)^2+(x_2-1)^2 $$

本质上是在找：

> 离 $(1,1)$ 最近的可行点。

而约束：

$$ e^{x_1}+x_2^3\le e+1 $$

在 $(1,1)$ 处恰好取等号：

$$ e^1+1=e+1 $$

第二个约束：

$$ \sin\left(\frac{\pi x_1}{2}\right)+ \cos\left(\frac{\pi x_2}{2}\right)\le 1 $$

在 $(1,1)$：

$$ 1+0=1 $$

也恰好取等。

因此：

# 真正最优点是

$$ x^*=(1,1) $$

而且它位于：

* 第一约束边界
* 第二约束边界

的交点。

---

## 为什么内点法会出问题？

内点法不是直接解：

$$ \min f(x) $$

而是解障碍问题：

$$ \min \; f(x) - \mu \sum_i \ln(-g_i(x)) $$

其中：

$$ g_i(x)\le 0 $$

这里障碍项：

$$ -\ln(-g_i(x)) $$

会在接近边界时（$g_i(x)\to 0^-$）变成 $+\infty$。

所以：

# 内点法天然“害怕边界”

它永远不愿真正碰到：

$$ g_i(x)=0 $$

---

而你的问题最麻烦的是：

# 最优点恰好就在两个边界的交点

也就是说：

内点法需要同时逼近：

$$ g_1(x)=0,\quad g_2(x)=0 $$

但障碍函数会强烈排斥这种行为。

---

## 从初始点 $(0.1,1)$ 出发为什么更严重？

看看初始点：

$$ (0.1,1) $$

第一约束：

$$ e^{0.1}+1 \approx 2.105 < e+1\approx 3.718 $$

离边界还比较远。

第二约束：

$$ \sin(0.05\pi)+\cos(\pi/2) \approx 0.156 $$

也离边界很远。

所以：

# 初始点在“可行域内部深处”

对于内点法而言：

这里障碍项梯度很小，
算法更关注目标函数下降。

---

目标函数会推动：

$$ x_1\to1,\quad x_2\to1 $$

但随着逐渐接近边界，

障碍项突然急剧增大。

于是发生：

# 两种力量对抗

目标函数：$\to (1,1)$

障碍项：$\text{远离边界}$

最后算法会停在：

* 一个“折中点”
* 而不是真正边界点。

---

## 更深层原因：中心路径（central path）

内点法实际跟踪的是：

$$ \nabla f(x) + \mu \sum_i \frac{\nabla g_i(x)}{-g_i(x)} = 0 $$

当 $\mu\to0$ 时，理论上才会逼近真正最优解。

但实践里：

* $\mu$ 不可能真到 0
* 数值误差会爆炸
* Hessian 会病态

特别是在：

# 两个非线性边界交叉时

会形成非常尖锐的曲率。

---

## 这个问题的几何结构其实很“坏”

第一约束：

$$ e^{x_1}+x_2^3=e+1 $$

是强凸曲线。

第二约束：

$$ \sin\left(\frac{\pi x_1}{2}\right)+ \cos\left(\frac{\pi x_2}{2}\right)=1 $$

在 $(1,1)$ 附近：

梯度接近：

$$ \left( \frac{\pi}{2}\cos(\pi/2),\; -\frac{\pi}{2}\sin(\pi/2) \right) = (0,\; -\frac{\pi}{2}) $$

也就是说：

第二约束在这里几乎是“水平切线”。

而第一约束不是。

于是：

# 两个边界形成非常狭窄的交角

中心路径会弯得很厉害。

---

## 于是会出现：

从 $(0.1,1)$ 出发：

* 牛顿方向被障碍项扭曲；
* 搜索方向逐渐沿“内部”滑动；
* 很难精确进入边界交点；
* 最终停在距离最优点较远的位置。
"""
    st.markdown(mdtext)

else:
    st.info("👆 点击上方按钮运行。非线性约束子问题求解较慢，请耐心等待。使用 **▶ 下一步** 逐步观察。")
