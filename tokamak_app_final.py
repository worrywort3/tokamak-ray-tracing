# -*- coding: utf-8 -*-
"""Streamlit 可视化界面：聚变等离子体中电磁波束追踪模拟程序。

本文件是毕业设计展示用界面层；核心物理计算在 tokamak_0428_final.py 中。
本地运行：
    python -m streamlit run tokamak_app_final.py
在线部署时可将 app.py 作为入口文件。
"""
    
from __future__ import annotations

import csv
import io
import json
import zipfile
from collections import Counter
from dataclasses import asdict
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from tokamak_0428_final import (
    DEFAULT_ANTENNA_CASES,
    TokamakConfig,
    boundary_safety_factor_from_Ip,
    build_fields,
    critical_density_o_mode,
    run_antenna_case,
)

import matplotlib.font_manager as fm
import os

# --- 字体优化处理：直接读取仓库里的 simhei.ttf ---
font_file = 'simhei.ttf'
if os.path.exists(font_file):
    # 动态注册字体，确保 Linux 环境能直接识别这个文件
    fe = fm.FontEntry(
        fname=font_file, 
        name='SimHei_Local'
    )
    fm.fontManager.ttflist.insert(0, fe)
    plt.rcParams['font.family'] = fe.name
else:
    # 备选方案：如果文件没传成功，尝试系统字体或退回默认
    plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]

plt.rcParams["axes.unicode_minus"] = False

# --- Streamlit 页面配置 ---
st.set_page_config(
    page_title="电磁波束追踪模拟程序",
    page_icon="🧲",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.25rem; padding-bottom: 2rem;}
.small-note {font-size: 0.88rem; color: #64748b; line-height: 1.55;}
.result-card {
    border: 1px solid #e5e7eb;
    border-radius: 0.75rem;
    padding: 0.85rem 1rem;
    background: #ffffff;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.result-card strong {color: #0f172a;}
.ok-box {
    border-left: 4px solid #0f766e;
    background: #f0fdfa;
    padding: 0.75rem 1rem;
    border-radius: 0.5rem;
}
.warn-box {
    border-left: 4px solid #ea580c;
    background: #fff7ed;
    padding: 0.75rem 1rem;
    border-radius: 0.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)

st.title("聚变等离子体中电磁波束追踪模拟程序")
st.caption("毕业设计展示版：参数输入 → 平衡剖面计算 → O/X 模传播判据 → 天线波束追踪 → 图像与数据导出")


PRESETS = {
    "标准演示参数": {
        "R0": 3.0,
        "a": 1.0,
        "B0": 3.0,
        "Ip_kA": 160.0,
        "q0": 0.8,
        "alpha_q": 1.0,
        "n0_1e19": 5.0,
        "alpha_n": 1.6,
        "T0": 4.0,
        "mode": "O",
        "freq": 84.0,
        "ray_count": 7,
        "spread": 18.0,
        "max_steps": 900,
        "max_reflections": 3,
        "case_name": "右上方偏离圆心入射",
    },
    "低频/高密度：更容易截止反射": {
        "R0": 3.0,
        "a": 1.0,
        "B0": 3.0,
        "Ip_kA": 160.0,
        "q0": 0.8,
        "alpha_q": 1.0,
        "n0_1e19": 9.0,
        "alpha_n": 1.8,
        "T0": 4.0,
        "mode": "O",
        "freq": 60.0,
        "ray_count": 9,
        "spread": 20.0,
        "max_steps": 1100,
        "max_reflections": 3,
        "case_name": "右上方偏离圆心入射",
    },
    "高频/中密度：更容易穿透": {
        "R0": 3.0,
        "a": 1.0,
        "B0": 3.0,
        "Ip_kA": 160.0,
        "q0": 0.8,
        "alpha_q": 1.0,
        "n0_1e19": 4.5,
        "alpha_n": 1.4,
        "T0": 4.0,
        "mode": "O",
        "freq": 110.0,
        "ray_count": 7,
        "spread": 16.0,
        "max_steps": 900,
        "max_reflections": 2,
        "case_name": "近距离斜入射",
    },
}


# ---------- 参数、计算与导出工具 ----------

def _default_custom_values() -> Dict[str, float]:
    return {"r_ant": 1.25, "theta_ant": 20.0, "aim_x": -0.05, "aim_y": 0.08, "aperture": 0.20}


def _build_case(params: Dict) -> Dict:
    """根据界面参数构造天线工况字典。"""
    if params["case_name"] == "自定义天线":
        theta_rad = np.deg2rad(params["theta_ant"])
        return {
            "name": "自定义天线",
            "center": [float(params["r_ant"] * np.cos(theta_rad)), float(params["r_ant"] * np.sin(theta_rad))],
            "aim_point": [float(params["aim_x"]), float(params["aim_y"])],
            "aperture": float(params["aperture"]),
            "spread_deg": float(params["spread"]),
            "ray_count": int(params["ray_count"]),
        }

    case = dict(next(c for c in DEFAULT_ANTENNA_CASES if c["name"] == params["case_name"]))
    case["ray_count"] = int(params["ray_count"])
    case["spread_deg"] = float(params["spread"])
    return case


def _build_cfg(params: Dict) -> TokamakConfig:
    return TokamakConfig(
        R0=float(params["R0"]),
        a=float(params["a"]),
        B0=float(params["B0"]),
        equilibrium_mode=str(params["equilibrium_mode"]),
        Ip_target=float(params["Ip_kA"]) * 1.0e3,
        alpha_j=float(params["alpha_j"]),
        q0=float(params["q0"]),
        qa=float(params["qa"]),
        alpha_q=float(params["alpha_q"]),
        n0=float(params["n0_1e19"]) * 1.0e19,
        alpha_n=float(params["alpha_n"]),
        T0=float(params["T0"]),
        wave_mode=str(params["mode"]),
        ray_frequency_GHz=float(params["freq"]),
        ray_max_steps=int(params["max_steps"]),
        max_reflections=int(params["max_reflections"]),
        Nxy=int(params["Nxy"]),
        Nr=700,
        save_figures=False,
        save_csv=False,
    )


@st.cache_data(show_spinner=False)
def _compute_simulation(params_json: str) -> Tuple[TokamakConfig, Dict, Dict, Dict]:
    """缓存计算结果，避免传播进度滑块触发重复追踪。"""
    params = json.loads(params_json)
    cfg = _build_cfg(params)
    case = _build_case(params)
    data = build_fields(cfg)
    scenario = run_antenna_case(case, cfg, mode=params["mode"], freq_GHz=params["freq"])
    return cfg, data, scenario, case


def _params_to_json(params: Dict) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def _fig_to_png_bytes(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


def _show_figure(fig, filename: str, label: str = "下载当前图片") -> None:
    png = _fig_to_png_bytes(fig)
    st.pyplot(fig, clear_figure=True)
    st.download_button(label, data=png, file_name=filename, mime="image/png", use_container_width=True)
    plt.close(fig)


def _status_text(statuses: Iterable[str], reflections: Iterable[int]) -> str:
    mapping = {
        "left_domain": "离开计算区域",
        "cutoff": "截止/达到最大反射次数",
        "max_steps": "达到最大追踪步数",
    }
    counter = Counter(mapping.get(s, s) for s in statuses)
    parts = [f"{name} {count} 条" for name, count in counter.items()]
    parts.append(f"累计反射 {int(np.sum(list(reflections)))} 次")
    return "；".join(parts)


def _interpret_result(params: Dict, cfg: TokamakConfig, data: Dict, scenario: Dict) -> Tuple[str, str]:
    statuses = scenario["ray_statuses"]
    reflections = scenario["reflections"]
    nc = critical_density_o_mode(params["freq"])
    n_ratio = cfg.n0 / nc
    has_reflection = int(np.sum(reflections)) > 0 or any(s == "cutoff" for s in statuses)

    if has_reflection:
        tone = "warn"
        text = (
            f"当前参数下出现截止或反射现象。中心密度与 O 模截止密度之比 n0/nc≈{n_ratio:.2f}；"
            "当射线进入 N²≤0 的不可传播区域附近时，程序按截止层法线进行反射处理。"
        )
    else:
        tone = "ok"
        text = (
            f"当前参数下射线未发生明显截止反射。中心密度与 O 模截止密度之比 n0/nc≈{n_ratio:.2f}；"
            "射线主要表现为折射偏转并离开计算区域或达到设定步数。"
        )

    if params["mode"] == "X":
        text += " X 模判据同时受到密度与磁场影响，因此其不可传播区域可能与 O 模不同。"
    return tone, text


def _summary_text(params: Dict, cfg: TokamakConfig, data: Dict, scenario: Dict) -> str:
    eq = data["eq"]
    nc = critical_density_o_mode(params["freq"])
    lines = [
        "聚变等离子体中电磁波束追踪模拟程序运行摘要",
        "=" * 42,
        "一、主要输入参数",
        f"R0 = {cfg.R0:.3f} m, a = {cfg.a:.3f} m, B0 = {cfg.B0:.3f} T",
        f"Ip_target = {cfg.Ip_target / 1e3:.3f} kA, q0 = {cfg.q0:.3f}, q(a) = {eq['q'][-1]:.3f}, alpha_q = {cfg.alpha_q:.3f}",
        f"n0 = {cfg.n0:.3e} m^-3, alpha_n = {cfg.alpha_n:.3f}, T0 = {cfg.T0:.3f} keV",
        f"mode = {params['mode']}, frequency = {params['freq']:.3f} GHz",
        "",
        "二、平衡剖面结果",
        f"Ip = {eq['Ip'] / 1e3:.3f} kA",
        f"Bp(a) = {eq['Bp'][-1]:.6f} T",
        f"j_phi(0) = {eq['jphi'][0]:.6e} A/m^2",
        f"O-mode cutoff density nc = {nc:.6e} m^-3",
        f"n0/nc = {cfg.n0 / nc:.3f}",
        "",
        "三、射线追踪状态",
        f"antenna case = {scenario['name']}",
        f"statuses = {scenario['ray_statuses']}",
        f"reflections = {scenario['reflections']}",
        f"status text = {_status_text(scenario['ray_statuses'], scenario['reflections'])}",
    ]
    return "\n".join(lines)


def _profile_csv_bytes(data: Dict, cfg: TokamakConfig, params: Dict) -> bytes:
    eq = data["eq"]
    nc = critical_density_o_mode(params["freq"])
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["rho", "r_m", "ne_m^-3", "Te_keV", "pressure_Pa", "q", "Bt_T", "Bp_T", "jphi_A_m^-2", "Ienc_A", "O_cutoff_density_m^-3"])
    for row in zip(data["rho"], data["r"], data["ne"], data["Te"], data["p"], eq["q"], eq["Bt"], eq["Bp"], eq["jphi"], eq["Ienc"]):
        writer.writerow(list(row) + [nc])
    return out.getvalue().encode("utf-8-sig")


def _ray_csv_bytes(scenario: Dict) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["scenario", "mode", "frequency_GHz", "ray_id", "status", "reflection_count", "step", "x_m", "y_m", "kx", "ky"])
    for rid, path in enumerate(scenario["ray_paths"]):
        for sid, row in enumerate(path):
            writer.writerow([scenario["name"], scenario["mode"], scenario["frequency_GHz"], rid, scenario["ray_statuses"][rid], scenario["reflections"][rid], sid, row[0], row[1], row[2], row[3]])
    return out.getvalue().encode("utf-8-sig")


def _make_export_zip(params: Dict, cfg: TokamakConfig, data: Dict, scenario: Dict, figures: Dict[str, bytes]) -> bytes:
    summary = _summary_text(params, cfg, data, scenario).encode("utf-8")
    config_json = json.dumps(asdict(cfg), ensure_ascii=False, indent=2).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("运行结果摘要.txt", summary)
        zf.writestr("config_used.json", config_json)
        zf.writestr("profiles_equilibrium.csv", _profile_csv_bytes(data, cfg, params))
        zf.writestr("ray_paths.csv", _ray_csv_bytes(scenario))
        for name, png in figures.items():
            zf.writestr(name, png)
    buf.seek(0)
    return buf.getvalue()


# ---------- 绘图函数 ----------

def make_equilibrium_profile_fig(data: Dict, cfg: TokamakConfig):
    eq = data["eq"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(data["rho"], eq["q"], label="q")
    ax.plot(data["rho"], eq["jphi"] / 1e5, label=r"$j_\phi$ / $10^5$ A m$^{-2}$")
    ax.plot(data["rho"], eq["Ienc"] / 1e3, label=r"$I_{enc}$ / kA")
    ax.plot(data["rho"], eq["Bp"] * 10, label=r"$10B_p$ / T")
    ax.set_xlabel("磁面坐标 ρ")
    ax.set_title("磁面平衡剖面")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    return fig


def make_density_temperature_fig(data: Dict, params: Dict):
    nc = critical_density_o_mode(params["freq"])
    fig, ax1 = plt.subplots(figsize=(7.2, 4.8))
    ax1.plot(data["rho"], data["ne"] / 1e19, label=r"$n_e$")
    ax1.axhline(nc / 1e19, linestyle="--", label="O 模截止密度")
    ax1.set_xlabel("磁面坐标 ρ")
    ax1.set_ylabel(r"$n_e$ / $10^{19}$ m$^{-3}$")
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.plot(data["rho"], data["Te"], linestyle=":", label=r"$T_e$")
    ax2.set_ylabel("T / keV")
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, fontsize=9, loc="best")
    ax1.set_title("密度、温度与 O 模截止密度")
    return fig


def make_ray_fig(data: Dict, cfg: TokamakConfig, params: Dict, scenario: Dict, case: Dict, step_to_show: int):
    fig, ax = plt.subplots(figsize=(8.0, 6.5))
    im = ax.contourf(data["X"], data["Y"], data["Ne2D"] / 1e19, levels=30)
    ax.contour(data["X"], data["Y"], data["R"], levels=np.linspace(0.25 * cfg.a, cfg.a, 4), colors="white", linewidths=0.7, alpha=0.72)
    ax.add_patch(plt.Circle((0, 0), cfg.a, fill=False, linestyle="--", linewidth=1.5))

    mouth = scenario["antenna_mouth"]
    ax.plot(mouth[:, 0], mouth[:, 1], color="white", linewidth=3, label="天线口")
    aim = np.asarray(case.get("aim_point", [0.0, 0.0]), dtype=float) * cfg.a
    center = np.asarray(case.get("center", [1.2, 0.0]), dtype=float) * cfg.a
    ax.plot([center[0], aim[0]], [center[1], aim[1]], color="white", linestyle=":", linewidth=1.2, label="瞄准线")
    ax.scatter(aim[0], aim[1], marker="x", s=50, color="white", label="瞄准点")

    for i, path in enumerate(scenario["ray_paths"]):
        nshow = min(step_to_show + 1, len(path))
        seg = path[:nshow]
        ax.plot(seg[:, 0], seg[:, 1], linewidth=1.55, label="射线束" if i == 0 else None)
        ax.scatter(path[0, 0], path[0, 1], s=13)
        if len(seg) > 0:
            ax.scatter(seg[-1, 0], seg[-1, 1], s=12)

    ax.set_aspect("equal")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title(f"{params['case_name']}：{params['mode']} 模，f = {params['freq']:.0f} GHz")
    ax.legend(loc="upper right", fontsize=9)
    fig.colorbar(im, ax=ax, label=r"$n_e$ ($10^{19}$ m$^{-3}$)")
    return fig


def make_n2_fig(data: Dict, cfg: TokamakConfig, params: Dict, which: str):
    which = which.upper()
    field = data["N2O"] if which == "O" else data["N2X"]
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    im = ax.contourf(data["X"], data["Y"], field, levels=36)
    ax.contour(data["X"], data["Y"], data["R"], levels=[cfg.a], colors="white", linewidths=1.2)
    try:
        ax.contour(data["X"], data["Y"], field, levels=[0.0], colors="red", linewidths=1.25)
    except ValueError:
        pass
    ax.set_aspect("equal")
    ax.set_title(f"{which}-mode 传播判据：$N^2$，f = {params['freq']:.0f} GHz")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    fig.colorbar(im, ax=ax, label=r"$N^2$")
    return fig


# ---------- 侧边栏参数 ----------

def _apply_preset_to_ui_state(name: str) -> None:
    """把预设写入 Streamlit widget 状态。"""
    preset = PRESETS[name]
    for key, value in preset.items():
        st.session_state[f"ui_{key}"] = value
    for key, value in _default_custom_values().items():
        st.session_state[f"ui_{key}"] = value
    st.session_state["ui_Nxy"] = 201


if "ui_initialized" not in st.session_state:
    _apply_preset_to_ui_state("标准演示参数")
    st.session_state["ui_initialized"] = True

with st.sidebar:
    st.header("参数设置")
    preset_name = st.selectbox("演示参数预设", list(PRESETS.keys()), index=0, key="ui_preset_select")
    if st.button("应用此预设到参数滑块", use_container_width=True):
        _apply_preset_to_ui_state(preset_name)
        st.rerun()
    st.caption("切换预设后点击上方按钮，再点击底部生成按钮更新右侧计算结果。")

    st.subheader("装置与磁场")
    R0 = st.slider("大半径 R0 / m", 1.5, 5.0, value=float(st.session_state["ui_R0"]), step=0.1, key="ui_R0")
    a = st.slider("小半径 a / m", 0.3, 1.5, value=float(st.session_state["ui_a"]), step=0.05, key="ui_a")
    B0 = st.slider("环向磁场 B0 / T", 1.0, 6.0, value=float(st.session_state["ui_B0"]), step=0.1, key="ui_B0")

    st.subheader("平衡与安全因子")
    Ip_kA = st.slider("总等离子体电流 Ip / kA", 20.0, 500.0, value=float(st.session_state["ui_Ip_kA"]), step=5.0, key="ui_Ip_kA")
    q0 = st.slider("磁轴安全因子 q0", 0.5, 8.0, value=float(st.session_state["ui_q0"]), step=0.05, key="ui_q0")
    alpha_q = st.slider("q 剖面指数 αq", 0.5, 4.0, value=float(st.session_state["ui_alpha_q"]), step=0.1, key="ui_alpha_q", help="控制 q 从磁轴到边界的过渡形状。")

    _tmp_cfg = TokamakConfig(a=a, R0=R0, B0=B0, Ip_target=Ip_kA * 1e3, q0=q0, alpha_q=alpha_q)
    qa_auto = boundary_safety_factor_from_Ip(_tmp_cfg)
    st.info(f"由 Ip 自动计算边界安全因子 qa = {qa_auto:.3f}")
    equilibrium_mode = "q_boundary"
    qa = qa_auto
    alpha_j = 2.0

    with st.expander("高级对照选项", expanded=False):
        use_manual_qa = st.checkbox("手动覆盖 qa（仅用于参数对照）", value=False, key="ui_use_manual_qa")
        if use_manual_qa:
            equilibrium_mode = "q_profile"
            qa = st.slider("手动边界安全因子 qa", 1.5, 40.0, value=float(min(max(qa_auto, 1.5), 40.0)), step=0.1, key="ui_qa_manual")
        use_current_profile = st.checkbox("改用总电流剖面约束（对照）", value=False, key="ui_use_current_profile")
        if use_current_profile:
            equilibrium_mode = "current"
        alpha_j = st.slider("电流密度剖面指数 αj", 0.2, 8.0, value=2.0, step=0.1, key="ui_alpha_j")

    st.subheader("密度、温度与波束")
    n0_1e19 = st.slider("中心电子密度 n0 / 1e19 m⁻³", 0.5, 20.0, value=float(st.session_state["ui_n0_1e19"]), step=0.1, key="ui_n0_1e19")
    alpha_n = st.slider("密度剖面指数 αn", 0.5, 6.0, value=float(st.session_state["ui_alpha_n"]), step=0.1, key="ui_alpha_n")
    T0 = st.slider("中心电子温度 T0 / keV", 0.5, 10.0, value=float(st.session_state["ui_T0"]), step=0.1, key="ui_T0")
    mode_options = ["O", "X"]
    mode = st.selectbox("传播模式", mode_options, index=mode_options.index(st.session_state.get("ui_mode", "O")), key="ui_mode")
    freq = st.slider("波频率 f / GHz", 20.0, 170.0, value=float(st.session_state["ui_freq"]), step=1.0, key="ui_freq")

    st.subheader("天线与数值设置")
    antenna_options = [c["name"] for c in DEFAULT_ANTENNA_CASES] + ["自定义天线"]
    case_default = st.session_state.get("ui_case_name", antenna_options[0])
    if case_default not in antenna_options:
        case_default = antenna_options[0]
    case_name = st.selectbox("天线工况", antenna_options, index=antenna_options.index(case_default), key="ui_case_name")
    ray_count = st.slider("射线数", 1, 15, value=int(st.session_state["ui_ray_count"]), step=2, key="ui_ray_count")
    spread = st.slider("束发散角 / °", 0.0, 40.0, value=float(st.session_state["ui_spread"]), step=1.0, key="ui_spread")
    max_steps = st.slider("最大追踪步数", 200, 3000, value=int(st.session_state["ui_max_steps"]), step=100, key="ui_max_steps")
    max_reflections = st.slider("最大反射次数", 0, 6, value=int(st.session_state["ui_max_reflections"]), step=1, key="ui_max_reflections")
    Nxy = st.select_slider("二维网格精度", options=[121, 161, 201, 241], value=int(st.session_state.get("ui_Nxy", 201)), key="ui_Nxy", help="数值越大图像越细，但在线运行会更慢。")

    r_ant = float(st.session_state.get("ui_r_ant", 1.25))
    theta_ant = float(st.session_state.get("ui_theta_ant", 20.0))
    aim_x = float(st.session_state.get("ui_aim_x", -0.05))
    aim_y = float(st.session_state.get("ui_aim_y", 0.08))
    aperture = float(st.session_state.get("ui_aperture", 0.20))
    if case_name == "自定义天线":
        st.caption("自定义天线采用极坐标设置，距离和口径均以小半径 a 为单位。")
        r_ant = st.slider("天线距离 rant / a", 1.05, 1.80, value=r_ant, step=0.01, key="ui_r_ant")
        theta_ant = st.slider("天线方位角 θant / °", -180.0, 180.0, value=theta_ant, step=1.0, key="ui_theta_ant")
        aim_x = st.slider("瞄准点 xaim / a", -0.90, 0.90, value=aim_x, step=0.01, key="ui_aim_x")
        aim_y = st.slider("瞄准点 yaim / a", -0.90, 0.90, value=aim_y, step=0.01, key="ui_aim_y")
        aperture = st.slider("天线口径 / a", 0.05, 0.40, value=aperture, step=0.01, key="ui_aperture")

    current_params = {
        "R0": R0,
        "a": a,
        "B0": B0,
        "equilibrium_mode": equilibrium_mode,
        "Ip_kA": Ip_kA,
        "alpha_j": alpha_j,
        "q0": q0,
        "qa": qa,
        "alpha_q": alpha_q,
        "n0_1e19": n0_1e19,
        "alpha_n": alpha_n,
        "T0": T0,
        "mode": mode,
        "freq": freq,
        "ray_count": ray_count,
        "spread": spread,
        "max_steps": max_steps,
        "max_reflections": max_reflections,
        "case_name": case_name,
        "r_ant": r_ant,
        "theta_ant": theta_ant,
        "aim_x": aim_x,
        "aim_y": aim_y,
        "aperture": aperture,
        "Nxy": Nxy,
    }

    generate = st.button("生成 / 更新仿真结果", type="primary", use_container_width=True)
    if "sim_params" not in st.session_state:
        st.session_state["sim_params"] = current_params
    elif generate:
        st.session_state["sim_params"] = current_params
        st.session_state["progress_step"] = 0

    if current_params != st.session_state["sim_params"]:
        st.warning("参数已修改。点击“生成 / 更新仿真结果”后，右侧图像会更新。")

params = st.session_state["sim_params"]
params_json = _params_to_json(params)

with st.spinner("正在计算背景场和射线路径..."):
    cfg, data, scenario, case = _compute_simulation(params_json)

eq = data["eq"]
nc = critical_density_o_mode(params["freq"])

# ---------- 顶部摘要 ----------
metric_cols = st.columns(6)
metric_cols[0].metric("Ip / kA", f"{eq['Ip'] / 1e3:.1f}")
metric_cols[1].metric("q(0)", f"{eq['q'][0]:.3f}")
metric_cols[2].metric("q(a)", f"{eq['q'][-1]:.3f}")
metric_cols[3].metric("n0/nc", f"{cfg.n0 / nc:.2f}")
metric_cols[4].metric("模式 / 频率", f"{params['mode']} / {params['freq']:.0f} GHz")
metric_cols[5].metric("反射总数", f"{sum(scenario['reflections'])}")

tone, interpretation = _interpret_result(params, cfg, data, scenario)
box_class = "warn-box" if tone == "warn" else "ok-box"
st.markdown(f"<div class='{box_class}'><strong>结果解释：</strong>{interpretation}</div>", unsafe_allow_html=True)

with st.expander("参数含义说明", expanded=False):
    st.markdown(
        """
- **R0、a、B0**：分别表示托卡马克大半径、小半径和参考环向磁场。
- **Ip、q0、qa、αq**：默认采用 q0 与 Ip 边界联合约束，由总电流自动计算 qa，再得到 q(ρ)、Bp 和 jφ。
- **n0、αn、T0**：控制电子密度中心值、径向凹凸形状和电子温度中心值。
- **O/X 模传播判据**：O 模主要由电子密度决定截止；X 模同时受电子密度和磁场影响。
- **最大追踪步数**：限制单条射线的积分长度；**最大反射次数**限制遇到不可传播区后最多允许几次反射。
        """
    )

# ---------- 主体页面 ----------
tab_profile, tab_ray, tab_n2, tab_export = st.tabs(["一维剖面", "波束追踪", "传播判据", "导出与部署"])

figures_for_zip: Dict[str, bytes] = {}

with tab_profile:
    col1, col2 = st.columns(2)
    with col1:
        fig = make_equilibrium_profile_fig(data, cfg)
        figures_for_zip["01_磁面平衡剖面.png"] = _fig_to_png_bytes(fig)
        _show_figure(fig, "01_磁面平衡剖面.png")
    with col2:
        fig = make_density_temperature_fig(data, params)
        figures_for_zip["02_密度温度与截止密度.png"] = _fig_to_png_bytes(fig)
        _show_figure(fig, "02_密度温度与截止密度.png")

with tab_ray:
    max_path_step = int(max(len(path) for path in scenario["ray_paths"]) - 1) if scenario["ray_paths"] else 0
    step_to_show = st.slider(
        "传播进度（数值积分步）",
        0,
        max(max_path_step, 0),
        max_path_step,
        1,
        help="拖动滑块可观察射线束从天线发射到当前积分步的传播过程；该步数是数值积分步，不等同于真实时间。",
    )
    fig = make_ray_fig(data, cfg, params, scenario, case, step_to_show)
    figures_for_zip["03_波束追踪结果.png"] = _fig_to_png_bytes(fig)
    _show_figure(fig, "03_波束追踪结果.png")

    c1, c2, c3 = st.columns(3)
    center = np.asarray(case.get("center", [1.2, 0.0]), dtype=float) * cfg.a
    aim = np.asarray(case.get("aim_point", [0.0, 0.0]), dtype=float) * cfg.a
    c1.write(f"**天线中心：**({center[0]:.3f}, {center[1]:.3f}) m")
    c2.write(f"**瞄准点：**({aim[0]:.3f}, {aim[1]:.3f}) m")
    c3.write(f"**射线状态：**{_status_text(scenario['ray_statuses'], scenario['reflections'])}")
    st.caption("射线状态用于统计每条射线的最终结局，例如离开计算区域、遇到截止层、达到最大追踪步数，以及累计反射次数。")

with tab_n2:
    col1, col2 = st.columns(2)
    with col1:
        fig = make_n2_fig(data, cfg, params, "O")
        figures_for_zip["04_O模传播判据N2.png"] = _fig_to_png_bytes(fig)
        _show_figure(fig, "04_O模传播判据N2.png")
    with col2:
        fig = make_n2_fig(data, cfg, params, "X")
        figures_for_zip["05_X模传播判据N2.png"] = _fig_to_png_bytes(fig)
        _show_figure(fig, "05_X模传播判据N2.png")
    st.caption("红色等值线表示 N²=0 的截止边界；N²≤0 可理解为该近似模型下的不可传播区域。")

with tab_export:
    st.subheader("导出当前结果")
    summary = _summary_text(params, cfg, data, scenario)
    st.text_area("运行摘要预览", summary, height=260)
    st.download_button("下载运行摘要 TXT", data=summary.encode("utf-8"), file_name="运行结果摘要.txt", mime="text/plain", use_container_width=True)
    st.download_button("下载一维剖面 CSV", data=_profile_csv_bytes(data, cfg, params), file_name="profiles_equilibrium.csv", mime="text/csv", use_container_width=True)
    st.download_button("下载射线路径 CSV", data=_ray_csv_bytes(scenario), file_name="ray_paths.csv", mime="text/csv", use_container_width=True)

    export_zip = _make_export_zip(params, cfg, data, scenario, figures_for_zip)
    st.download_button("下载全部结果 ZIP", data=export_zip, file_name="tokamak_current_results.zip", mime="application/zip", use_container_width=True)

    st.subheader("在线网页部署提示")
    st.markdown(
        """
1. 将 `app.py`、`tokamak_app_final.py`、`tokamak_0428_final.py`、`requirements.txt` 和 `.streamlit/config.toml` 上传到同一个 GitHub 仓库。
2. 在 Streamlit Community Cloud 选择该仓库，入口文件选择 `app.py`。
3. 部署完成后会得到一个 `*.streamlit.app` 形式的网址，可直接用于展示。
        """
    )

st.markdown("<p class='small-note'>提示：在线部署环境资源有限，若页面变慢，可将二维网格精度调低到 121 或 161。</p>", unsafe_allow_html=True)
