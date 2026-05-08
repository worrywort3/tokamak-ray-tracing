# -*- coding: utf-8 -*-
"""
聚变等离子体中电磁波束追踪模拟程序。

功能包括：托卡马克圆截面背景参数构造、q0 与总电流边界联合约束、
O/X 模冷等离子体折射率平方计算、截止/反射判断、多工况天线射线追踪以及结果导出。
"""

from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Tuple

import numpy as np
import matplotlib

# 在没有图形界面的环境中也能保存图片；本地 PyCharm/VS Code 运行不受影响。
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# -----------------------------
# 物理常数
# -----------------------------
MU0 = 4.0 * np.pi * 1e-7
EPS0 = 8.854187817e-12
ME = 9.1093837015e-31
QE = 1.602176634e-19


@dataclass
class TokamakConfig:
    # 几何和磁场
    a: float = 1.0              # 小半径/m
    R0: float = 3.0             # 大半径/m
    B0: float = 3.0             # 参考环向磁场/T

    # 平衡约束方式
    # "q_boundary"：给定 q0 与 Ip，由 q(a)=a*Bt(a)/(R0*Bp(a)) 自动确定 qa，
    #               再构造 q(rho)，并由 q 反推 Bp、j。默认适合导师给定 Ip 的情况。
    # "current"：给定总等离子体电流 Ip 和 j 剖面形状，计算 Bp、q；用于对照。
    # "q_profile"：手动给定 q0、qa，反推 Bp、j、Ip；用于参数影响分析。
    equilibrium_mode: str = "q_boundary"
    Ip_target: float = 160.0e3   # 总等离子体电流/A
    alpha_j: float = 2.0         # 电流密度剖面指数；仅 current 模式使用

    # q 剖面参数
    q0: float = 0.8
    qa: float = 3.0              # 仅 q_profile 手动模式使用；q_boundary 模式中 qa 自动由 Ip 得到
    alpha_q: float = 1.0         # q0 与 qa 之间的剖面指数；过大时可能造成边缘电流反向

    # 密度、温度、压强剖面
    n0: float = 5.0e19          # 中心电子密度/m^-3
    edge_density_fraction: float = 0.08
    alpha_n: float = 1.6
    beta_n: float = 1.0
    T0: float = 4.0             # 中心电子温度/keV
    edge_temperature_fraction: float = 0.05
    alpha_T: float = 1.8
    beta_T: float = 1.0
    Zi: float = 1.0
    Ti_ratio: float = 0.5

    # 数值网格
    Nr: int = 700
    Nxy: int = 221

    # 射线追踪
    wave_mode: str = "O"        # "O" 或 "X"
    ray_frequency_GHz: float = 84.0
    ray_step: float = 0.0120
    ray_max_steps: int = 900
    ray_stop_radius_factor: float = 1.55
    ray_fd_step: float = 5.0e-4
    max_reflections: int = 3

    # 输出
    output_dir: str = "output_tokamak_0428_final"
    save_figures: bool = True
    save_csv: bool = True


DEFAULT_ANTENNA_CASES = [
    {"name": "右侧偏离圆心入射", "center": [1.22, 0.00], "aim_point": [0.12, 0.10], "aperture": 0.18, "spread_deg": 18.0, "ray_count": 7},
    {"name": "右上方偏离圆心入射", "center": [1.28, 0.42], "aim_point": [-0.08, 0.12], "aperture": 0.20, "spread_deg": 20.0, "ray_count": 9},
    {"name": "右下方斜向上入射", "center": [1.18, -0.42], "aim_point": [0.00, -0.05], "aperture": 0.20, "spread_deg": 20.0, "ray_count": 9},
    {"name": "近距离斜入射", "center": [1.05, 0.22], "aim_point": [-0.18, 0.02], "aperture": 0.16, "spread_deg": 16.0, "ray_count": 7},
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def rho_from_r(r: np.ndarray | float, cfg: TokamakConfig) -> np.ndarray:
    return np.asarray(r, dtype=float) / cfg.a


def soft_edge_profile(rho: np.ndarray, core: float, edge_fraction: float, alpha: float, beta: float) -> np.ndarray:
    """中心到边界平滑下降但边界不强制为 0，避免 O 模边界数值过硬。"""
    rho = np.asarray(rho, dtype=float)
    edge = edge_fraction * core
    shape = np.maximum(1.0 - np.clip(rho, 0.0, 1.0) ** alpha, 0.0) ** beta
    val = edge + (core - edge) * shape
    return np.where(rho <= 1.0, val, 0.0)


def density_profile(rho: np.ndarray, cfg: TokamakConfig) -> np.ndarray:
    return soft_edge_profile(rho, cfg.n0, cfg.edge_density_fraction, cfg.alpha_n, cfg.beta_n)


def temperature_profile(rho: np.ndarray, cfg: TokamakConfig) -> np.ndarray:
    return soft_edge_profile(rho, cfg.T0, cfg.edge_temperature_fraction, cfg.alpha_T, cfg.beta_T)


def pressure_profile(ne: np.ndarray, Te_keV: np.ndarray, cfg: TokamakConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ni = ne / cfg.Zi
    Ti_keV = cfg.Ti_ratio * Te_keV
    p = QE * (ne * Te_keV * 1.0e3 + ni * Ti_keV * 1.0e3)
    return p, ni, Ti_keV


def boundary_safety_factor_from_Ip(cfg: TokamakConfig) -> float:
    """
    由边界安全因子定义自动计算 qa。

    q(a)= a*Bt(a)/(R0*Bp(a)),  Bp(a)=mu0*Ip/(2*pi*a)
    => q(a)=2*pi*a^2*Bt(a)/(mu0*R0*Ip)
    """
    Bt_a = cfg.B0 * cfg.R0 / (cfg.R0 + cfg.a)
    Ip = max(float(cfg.Ip_target), 1.0e-12)
    return float(2.0 * np.pi * cfg.a * cfg.a * Bt_a / (MU0 * cfg.R0 * Ip))


def q_profile(rho: np.ndarray, cfg: TokamakConfig, qa_eff: float | None = None) -> np.ndarray:
    rho_c = np.clip(np.asarray(rho, dtype=float), 0.0, 1.0)
    qa_value = cfg.qa if qa_eff is None else qa_eff
    return cfg.q0 + (qa_value - cfg.q0) * rho_c ** cfg.alpha_q


def toroidal_field_midplane(r: np.ndarray, cfg: TokamakConfig) -> np.ndarray:
    """外侧中平面近似 Bt(R)=B0*R0/(R0+r)，用于一维剖面。"""
    return cfg.B0 * cfg.R0 / (cfg.R0 + r)


def toroidal_field_2d(x: np.ndarray, y: np.ndarray, cfg: TokamakConfig) -> np.ndarray:
    minor_r = np.sqrt(x * x + y * y)
    R = np.maximum(cfg.R0 + x, 0.2 * cfg.R0)
    Bt = cfg.B0 * cfg.R0 / R
    return np.where(minor_r <= cfg.a, Bt, np.nan)


def cumulative_trapezoid(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """不依赖 scipy 的累积梯形积分。"""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(y)
    if len(y) > 1:
        out[1:] = np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(x))
    return out


def safety_factor_from_Bp(r: np.ndarray, Bt: np.ndarray, Bp: np.ndarray, cfg: TokamakConfig) -> np.ndarray:
    """由极向磁场计算安全因子 q=rBt/(R0Bp)，轴心用线性极限。"""
    q = np.zeros_like(r)
    mask = r > 1.0e-10
    q[mask] = r[mask] * Bt[mask] / (cfg.R0 * np.maximum(Bp[mask], 1.0e-14))
    if len(r) > 1 and r[1] > 0:
        axis_slope = max(Bp[1] / r[1], 1.0e-14)
        q[0] = Bt[0] / (cfg.R0 * axis_slope)
    else:
        q[0] = np.nan
    return q



def equilibrium_from_q_boundary_conditions(r: np.ndarray, cfg: TokamakConfig) -> Dict[str, np.ndarray | float | str]:
    """
    q0 + Ip 边界联合约束：
    1) 给定磁轴安全因子 q0；
    2) 给定装置总电流 Ip；
    3) 由 q(a)=a*Bt(a)/(R0*Bp(a)) 和 Bp(a)=mu0*Ip/(2*pi*a) 自动确定 qa；
    4) 用 q(rho)=q0+(qa-q0)*rho^alpha_q 构造 q 分布；
    5) 由 q 反推 Bp，再由安培定律计算 j_phi。

    该模式保证 q(0)=q0 且 Ienc(a)=Ip_target，同时 j_phi 在磁轴有限。
    """
    rho = rho_from_r(r, cfg)
    qa_eff = boundary_safety_factor_from_Ip(cfg)
    q = q_profile(rho, cfg, qa_eff=qa_eff)
    Bt = toroidal_field_midplane(r, cfg)

    Bp = np.zeros_like(r)
    mask = r > 1.0e-10
    Bp[mask] = r[mask] * Bt[mask] / (cfg.R0 * np.maximum(q[mask], 1.0e-12))
    Bp[~mask] = 0.0

    U = r * Bp
    dUdr = np.gradient(U, r, edge_order=2)
    jphi = np.zeros_like(r)
    jphi[mask] = dUdr[mask] / (MU0 * r[mask])
    axis_slope = cfg.B0 / (cfg.R0 * max(cfg.q0, 1.0e-12))
    jphi[0] = 2.0 * axis_slope / MU0

    Ienc = 2.0 * np.pi * r * Bp / MU0
    Ip = float(Ienc[-1])
    return {
        "mode": "q_boundary", "rho": rho, "q": q, "Bt": Bt, "Bp": Bp,
        "jphi": jphi, "Ienc": Ienc, "Ip": Ip, "Ip_target": cfg.Ip_target,
        "qa_eff": qa_eff, "j_min": float(np.nanmin(jphi)), "j_max": float(np.nanmax(jphi)),
    }

def equilibrium_from_total_current(r: np.ndarray, cfg: TokamakConfig) -> Dict[str, np.ndarray | float | str]:
    """
    总电流约束平衡：给定 Ip 和电流密度剖面形状，归一化得到 j_phi，
    再由安培环路定律计算 Bp，并进一步得到 q。
    """
    rho = rho_from_r(r, cfg)
    shape = np.maximum(1.0 - np.clip(rho, 0.0, 1.0) ** 2, 0.0) ** cfg.alpha_j
    norm = np.trapz(2.0 * np.pi * r * shape, r)
    j0 = cfg.Ip_target / max(norm, 1.0e-30)
    jphi = j0 * shape

    Ienc = cumulative_trapezoid(2.0 * np.pi * r * jphi, r)
    Bp = np.zeros_like(r)
    mask = r > 1.0e-10
    Bp[mask] = MU0 * Ienc[mask] / (2.0 * np.pi * r[mask])
    Bp[~mask] = 0.0

    Bt = toroidal_field_midplane(r, cfg)
    q = safety_factor_from_Bp(r, Bt, Bp, cfg)
    Ip = float(Ienc[-1])
    return {
        "mode": "current", "rho": rho, "q": q, "Bt": Bt, "Bp": Bp,
        "jphi": jphi, "Ienc": Ienc, "Ip": Ip, "Ip_target": cfg.Ip_target,
        "j0": float(j0), "alpha_j": cfg.alpha_j,
    }


def equilibrium_from_prescribed_q(r: np.ndarray, cfg: TokamakConfig) -> Dict[str, np.ndarray | float]:
    """
    安全因子剖面约束：给定 q(rho)，由 q = r Bt/(R0 Bp) 反推 Bp 和 j_phi。
    该模式用于分析安全因子设定对电流规模的影响。
    """
    rho = rho_from_r(r, cfg)
    q = q_profile(rho, cfg)
    Bt = toroidal_field_midplane(r, cfg)

    Bp = np.zeros_like(r)
    mask = r > 1.0e-10
    Bp[mask] = r[mask] * Bt[mask] / (cfg.R0 * q[mask])
    # 轴上按线性极限处理：Bp(0)=0，斜率 = Bt(0)/(R0*q0)
    Bp[~mask] = 0.0

    U = r * Bp
    dUdr = np.gradient(U, r, edge_order=2)
    jphi = np.zeros_like(r)
    jphi[mask] = dUdr[mask] / (MU0 * r[mask])
    axis_slope = cfg.B0 / (cfg.R0 * cfg.q0)
    jphi[0] = 2.0 * axis_slope / MU0

    Ienc = 2.0 * np.pi * r * Bp / MU0
    Ip = float(Ienc[-1])
    return {
        "mode": "q_profile", "rho": rho, "q": q, "Bt": Bt, "Bp": Bp,
        "jphi": jphi, "Ienc": Ienc, "Ip": Ip, "Ip_target": cfg.Ip_target,
    }


def build_equilibrium(r: np.ndarray, cfg: TokamakConfig) -> Dict[str, np.ndarray | float | str]:
    mode = str(cfg.equilibrium_mode).lower()
    if mode in {"q_boundary", "q0_ip", "q0_ip_boundary", "q0与ip边界约束", "q0+ip边界约束"}:
        return equilibrium_from_q_boundary_conditions(r, cfg)
    if mode in {"current", "ip", "total_current", "总电流约束"}:
        return equilibrium_from_total_current(r, cfg)
    if mode in {"q_profile", "q", "safety_factor", "安全因子剖面约束", "手动qa约束"}:
        return equilibrium_from_prescribed_q(r, cfg)
    raise ValueError(f"未知平衡约束方式: {cfg.equilibrium_mode}")


def critical_density_o_mode(freq_GHz: float) -> float:
    omega = 2.0 * np.pi * freq_GHz * 1.0e9
    return EPS0 * ME * omega * omega / (QE * QE)


def plasma_frequency_sq(ne: np.ndarray | float) -> np.ndarray:
    return QE * QE * np.asarray(ne, dtype=float) / (EPS0 * ME)


def cyclotron_frequency(B: np.ndarray | float) -> np.ndarray:
    return QE * np.asarray(B, dtype=float) / ME


def n2_local(xp: float, yp: float, cfg: TokamakConfig, mode: str | None = None, freq_GHz: float | None = None) -> float:
    """
    冷等离子体近似折射率平方。
    O 模：N^2 = 1 - X。
    X 模：近似垂直传播 extraordinary 模，N^2 = 1 - X(1-X)/(1-X-Y^2)。
    这里用于毕业设计阶段的二维演示：能体现 O/X 模、截止层和高密度反射趋势。
    """
    if mode is None:
        mode = cfg.wave_mode
    if freq_GHz is None:
        freq_GHz = cfg.ray_frequency_GHz
    mode = mode.upper()

    rp = float(np.hypot(xp, yp))
    rho = rp / cfg.a
    if rho > 1.0:
        return 1.0

    ne = float(density_profile(np.array([rho]), cfg)[0])
    # 用二维环向磁场强度作为 B 的主导分量。
    Bt = float(cfg.B0 * cfg.R0 / max(cfg.R0 + xp, 0.2 * cfg.R0))

    omega = 2.0 * np.pi * freq_GHz * 1.0e9
    X = float(plasma_frequency_sq(ne) / (omega * omega))
    if mode == "O":
        return 1.0 - X

    Y = float(cyclotron_frequency(Bt) / omega)
    denom = 1.0 - X - Y * Y
    # 附近为共振/奇异层，视为不可通行区域。
    if abs(denom) < 1.0e-5:
        return -1.0
    return 1.0 - X * (1.0 - X) / denom


def grad_n2_numeric(xp: float, yp: float, cfg: TokamakConfig, mode: str, freq_GHz: float) -> Tuple[float, float]:
    h = cfg.ray_fd_step * cfg.a
    dn2_dx = (n2_local(xp + h, yp, cfg, mode, freq_GHz) - n2_local(xp - h, yp, cfg, mode, freq_GHz)) / (2.0 * h)
    dn2_dy = (n2_local(xp, yp + h, cfg, mode, freq_GHz) - n2_local(xp, yp - h, cfg, mode, freq_GHz)) / (2.0 * h)
    return dn2_dx, dn2_dy


def ray_rhs(state: np.ndarray, cfg: TokamakConfig, mode: str, freq_GHz: float) -> np.ndarray:
    x, y, kx, ky = state
    gx, gy = grad_n2_numeric(float(x), float(y), cfg, mode, freq_GHz)
    return np.array([kx, ky, 0.5 * gx, 0.5 * gy], dtype=float)


def rk4_step(state: np.ndarray, ds: float, cfg: TokamakConfig, mode: str, freq_GHz: float) -> np.ndarray:
    k1 = ray_rhs(state, cfg, mode, freq_GHz)
    k2 = ray_rhs(state + 0.5 * ds * k1, cfg, mode, freq_GHz)
    k3 = ray_rhs(state + 0.5 * ds * k2, cfg, mode, freq_GHz)
    k4 = ray_rhs(state + ds * k3, cfg, mode, freq_GHz)
    new_state = state + ds * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    n2v = n2_local(float(new_state[0]), float(new_state[1]), cfg, mode, freq_GHz)
    if n2v > 1.0e-8:
        kn = np.hypot(new_state[2], new_state[3])
        if kn > 1.0e-12:
            target = np.sqrt(n2v)
            new_state[2] *= target / kn
            new_state[3] *= target / kn
    return new_state


def reflect_wave_vector(state: np.ndarray, cfg: TokamakConfig, mode: str, freq_GHz: float) -> np.ndarray:
    """在 cutoff 层附近按 N² 梯度法线做镜面反射，用于展示“穿不过去会返回”。"""
    x, y, kx, ky = state
    gx, gy = grad_n2_numeric(float(x), float(y), cfg, mode, freq_GHz)
    normal = np.array([gx, gy], dtype=float)
    nn = np.linalg.norm(normal)
    if nn < 1.0e-12:
        # 梯度过小则用径向方向近似为法线
        normal = np.array([x, y], dtype=float)
        nn = np.linalg.norm(normal)
    if nn < 1.0e-12:
        return state
    normal /= nn
    k = np.array([kx, ky], dtype=float)
    k_ref = k - 2.0 * np.dot(k, normal) * normal
    out = state.copy()
    out[2], out[3] = k_ref[0], k_ref[1]
    return out


def trace_single_ray(x0: float, y0: float, theta_deg: float, cfg: TokamakConfig,
                     mode: str | None = None, freq_GHz: float | None = None) -> Tuple[np.ndarray, str, int]:
    if mode is None:
        mode = cfg.wave_mode
    if freq_GHz is None:
        freq_GHz = cfg.ray_frequency_GHz
    mode = mode.upper()

    theta = np.deg2rad(theta_deg)
    n2_start = max(n2_local(x0, y0, cfg, mode, freq_GHz), 1.0e-8)
    n_start = np.sqrt(n2_start)
    state = np.array([x0, y0, n_start * np.cos(theta), n_start * np.sin(theta)], dtype=float)
    path = [state.copy()]
    entered = False
    reflections = 0
    status = "max_steps"
    ds = cfg.ray_step * cfg.a
    stop_radius = cfg.ray_stop_radius_factor * cfg.a

    for _ in range(cfg.ray_max_steps):
        r_now = float(np.hypot(state[0], state[1]))
        if r_now <= cfg.a:
            entered = True

        n2_now = n2_local(float(state[0]), float(state[1]), cfg, mode, freq_GHz)
        if n2_now <= 0.0:
            if reflections < cfg.max_reflections:
                state = reflect_wave_vector(state, cfg, mode, freq_GHz)
                # 略退回可传播区，避免在截止面反复卡住
                k_norm = np.hypot(state[2], state[3])
                if k_norm > 1.0e-12:
                    state[0] += 2.0 * ds * state[2] / k_norm
                    state[1] += 2.0 * ds * state[3] / k_norm
                reflections += 1
                path.append(state.copy())
                continue
            status = "cutoff"
            break

        new_state = rk4_step(state, ds, cfg, mode, freq_GHz)
        if n2_local(float(new_state[0]), float(new_state[1]), cfg, mode, freq_GHz) <= 0.0:
            if reflections < cfg.max_reflections:
                state = reflect_wave_vector(state, cfg, mode, freq_GHz)
                reflections += 1
                path.append(state.copy())
                continue
            status = "cutoff"
            break
        state = new_state
        path.append(state.copy())

        r_new = float(np.hypot(state[0], state[1]))
        if entered and r_new > stop_radius:
            status = "left_domain"
            break
        if (not entered) and r_new > 1.85 * cfg.a:
            status = "left_domain"
            break

    return np.array(path), status, reflections


def angle_from_center_to_target(center: np.ndarray, aim_point: np.ndarray) -> float:
    vec = aim_point - center
    return float(np.degrees(np.arctan2(vec[1], vec[0])))


def build_horn_rays(case: Dict, cfg: TokamakConfig) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
    center = np.asarray(case["center"], dtype=float) * cfg.a
    aim = np.asarray(case.get("aim_point", [0.0, 0.0]), dtype=float) * cfg.a
    aperture = float(case.get("aperture", 0.2)) * cfg.a
    spread_deg = float(case.get("spread_deg", 18.0))
    ray_count = int(case.get("ray_count", 7))
    angle_deg = float(case.get("angle_deg", angle_from_center_to_target(center, aim)))

    theta = np.deg2rad(angle_deg)
    normal = np.array([-np.sin(theta), np.cos(theta)], dtype=float)
    offsets = np.linspace(-0.5 * aperture, 0.5 * aperture, ray_count) if ray_count > 1 else np.array([0.0])
    angle_offsets = np.linspace(-0.5 * spread_deg, 0.5 * spread_deg, ray_count) if ray_count > 1 else np.array([0.0])
    launch_points = [center + off * normal for off in offsets]
    launch_angles = angle_deg + angle_offsets
    mouth = np.vstack([center - 0.5 * aperture * normal, center + 0.5 * aperture * normal])
    return launch_points, launch_angles, mouth, angle_deg


def run_antenna_case(case: Dict, cfg: TokamakConfig, mode: str | None = None, freq_GHz: float | None = None) -> Dict:
    if mode is None:
        mode = cfg.wave_mode
    if freq_GHz is None:
        freq_GHz = cfg.ray_frequency_GHz
    launch_points, launch_angles, mouth, angle_deg = build_horn_rays(case, cfg)
    paths, statuses, reflections = [], [], []
    for pt, ang in zip(launch_points, launch_angles):
        p, s, nref = trace_single_ray(float(pt[0]), float(pt[1]), float(ang), cfg, mode=mode, freq_GHz=freq_GHz)
        paths.append(p)
        statuses.append(s)
        reflections.append(nref)
    out = dict(case)
    out.update({
        "mode": mode.upper(), "frequency_GHz": freq_GHz,
        "launch_points": launch_points, "launch_angles": launch_angles,
        "antenna_mouth": mouth, "resolved_angle_deg": angle_deg,
        "ray_paths": paths, "ray_statuses": statuses, "reflections": reflections,
    })
    return out


def build_fields(cfg: TokamakConfig) -> Dict[str, np.ndarray | Dict]:
    r = np.linspace(0.0, cfg.a, cfg.Nr)
    rho = rho_from_r(r, cfg)
    ne = density_profile(rho, cfg)
    Te = temperature_profile(rho, cfg)
    p, ni, Ti = pressure_profile(ne, Te, cfg)
    eq = build_equilibrium(r, cfg)

    xy = np.linspace(-1.1 * cfg.a, 1.1 * cfg.a, cfg.Nxy)
    X, Y = np.meshgrid(xy, xy)
    Rm = np.sqrt(X * X + Y * Y)
    rho2 = Rm / cfg.a
    mask = Rm <= cfg.a
    Ne2D = np.full_like(Rm, np.nan, dtype=float)
    Q2D = np.full_like(Rm, np.nan, dtype=float)
    J2D = np.full_like(Rm, np.nan, dtype=float)
    Bp2D = np.full_like(Rm, np.nan, dtype=float)
    N2O = np.full_like(Rm, np.nan, dtype=float)
    N2X = np.full_like(Rm, np.nan, dtype=float)

    Ne2D[mask] = density_profile(rho2[mask], cfg)
    Q2D[mask] = np.interp(Rm[mask], r, eq["q"])
    J2D[mask] = np.interp(Rm[mask], r, eq["jphi"])
    Bp2D[mask] = np.interp(Rm[mask], r, eq["Bp"])
    for mode, arr in [("O", N2O), ("X", N2X)]:
        flat_x = X[mask].ravel()
        flat_y = Y[mask].ravel()
        vals = [n2_local(float(xx), float(yy), cfg, mode, cfg.ray_frequency_GHz) for xx, yy in zip(flat_x, flat_y)]
        arr[mask] = np.array(vals).reshape(arr[mask].shape)

    return {
        "r": r, "rho": rho, "ne": ne, "Te": Te, "ni": ni, "Ti": Ti, "p": p,
        "eq": eq, "X": X, "Y": Y, "R": Rm, "mask": mask,
        "Ne2D": Ne2D, "Q2D": Q2D, "J2D": J2D, "Bp2D": Bp2D,
        "Bt2D": toroidal_field_2d(X, Y, cfg), "N2O": N2O, "N2X": N2X,
    }


def save_profile_csv(path: str, data: Dict, cfg: TokamakConfig) -> None:
    eq = data["eq"]
    nc = critical_density_o_mode(cfg.ray_frequency_GHz)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["rho", "r_m", "ne_m^-3", "Te_keV", "pressure_Pa", "q", "Bt_T", "Bp_T", "jphi_A_m^-2", "Ienc_A", "O_cutoff_density_m^-3", "equilibrium_mode", "Ip_target_A", "qa_effective"])
        for row in zip(data["rho"], data["r"], data["ne"], data["Te"], data["p"], eq["q"], eq["Bt"], eq["Bp"], eq["jphi"], eq["Ienc"]):
            w.writerow(list(row) + [nc, cfg.equilibrium_mode, cfg.Ip_target, eq.get("qa_eff", cfg.qa)])


def save_ray_csv(path: str, scenarios: List[Dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scenario", "mode", "frequency_GHz", "ray_id", "status", "reflection_count", "step", "x_m", "y_m", "kx", "ky"])
        for sc in scenarios:
            for rid, p in enumerate(sc["ray_paths"]):
                for sid, row in enumerate(p):
                    w.writerow([sc["name"], sc["mode"], sc["frequency_GHz"], rid, sc["ray_statuses"][rid], sc["reflections"][rid], sid, row[0], row[1], row[2], row[3]])


def plot_profiles(data: Dict, cfg: TokamakConfig) -> None:
    out = cfg.output_dir
    rho, r, eq = data["rho"], data["r"], data["eq"]
    nc = critical_density_o_mode(cfg.ray_frequency_GHz)

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    ax[0, 0].plot(rho, data["ne"] / 1e19, lw=2)
    ax[0, 0].axhline(nc / 1e19, ls="--", lw=1.5, label=f"O模截止密度@{cfg.ray_frequency_GHz:.0f}GHz")
    ax[0, 0].set_title("电子密度与截止密度")
    ax[0, 0].set_ylabel(r"$n_e$ ($10^{19}$ m$^{-3}$)")
    ax[0, 0].legend()

    ax[0, 1].plot(rho, data["Te"], lw=2, label=r"$T_e$")
    ax[0, 1].plot(rho, data["Ti"], lw=2, ls="--", label=r"$T_i$")
    ax[0, 1].set_title("温度剖面")
    ax[0, 1].set_ylabel("T / keV")
    ax[0, 1].legend()

    ax[0, 2].plot(rho, data["p"] / 1e3, lw=2)
    ax[0, 2].set_title("压强剖面")
    ax[0, 2].set_ylabel("p / kPa")

    ax[1, 0].plot(rho, eq["q"], lw=2, label="q")
    ax[1, 0].set_title("安全因子 q(ρ)")
    ax[1, 0].set_ylabel("q")
    ax[1, 0].legend()

    ax[1, 1].plot(rho, eq["Bp"], lw=2)
    ax[1, 1].set_title("极向磁场")
    ax[1, 1].set_ylabel(r"$B_p$ / T")

    ax[1, 2].plot(rho, eq["jphi"] / 1e6, lw=2)
    ax[1, 2].set_title("环向电流密度")
    ax[1, 2].set_ylabel(r"$j_\phi$ / MA m$^{-2}$")

    for axy in ax.ravel():
        axy.set_xlabel("磁面坐标 ρ")
        axy.grid(True, alpha=0.3)
    fig.suptitle("一维磁面剖面与传播截止条件", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "01_一维磁面剖面与截止条件.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_2d_maps(data: Dict, cfg: TokamakConfig) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(16, 9.5))
    maps = [
        (data["Ne2D"] / 1e19, "二维电子密度", r"$n_e$ ($10^{19}$ m$^{-3}$)"),
        (data["Q2D"], "二维 q 分布", "q"),
        (data["J2D"] / 1e6, "二维电流密度", r"$j_\phi$ (MA m$^{-2}$)"),
        (data["Bp2D"], "二维极向磁场", r"$B_p$ (T)"),
        (data["N2O"], f"O 模 $N^2$ @ {cfg.ray_frequency_GHz:.0f} GHz", r"$N^2$"),
        (data["N2X"], f"X 模 $N^2$ @ {cfg.ray_frequency_GHz:.0f} GHz", r"$N^2$"),
    ]
    for axy, (field, title, label) in zip(ax.ravel(), maps):
        im = axy.contourf(data["X"], data["Y"], field, levels=36)
        axy.contour(data["X"], data["Y"], data["R"], levels=np.linspace(0.25 * cfg.a, cfg.a, 4), colors="w", linewidths=0.7, alpha=0.7)
        axy.set_title(title)
        axy.set_xlabel("x / m")
        axy.set_ylabel("y / m")
        axy.set_aspect("equal")
        fig.colorbar(im, ax=axy, label=label)
    fig.suptitle("二维截面物理量与 O/X 模传播判据", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.output_dir, "02_二维场分布与OX传播判据.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rays(data: Dict, cfg: TokamakConfig, scenarios: List[Dict], fname: str, title: str) -> None:
    n = len(scenarios)
    rows = 1 if n <= 3 else 2
    cols = int(np.ceil(n / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 5.1 * rows), squeeze=False)
    for axy, sc in zip(axes.ravel(), scenarios):
        im = axy.contourf(data["X"], data["Y"], data["Ne2D"] / 1e19, levels=30)
        axy.contour(data["X"], data["Y"], data["R"], levels=np.linspace(0.25 * cfg.a, cfg.a, 4), colors="w", linewidths=0.7, alpha=0.7)
        circle = plt.Circle((0, 0), cfg.a, fill=False, ls="--", lw=1.4)
        axy.add_patch(circle)
        mouth = sc["antenna_mouth"]
        axy.plot(mouth[:, 0], mouth[:, 1], color="white", lw=3)
        for path in sc["ray_paths"]:
            axy.plot(path[:, 0], path[:, 1], lw=1.35)
            axy.scatter(path[0, 0], path[0, 1], s=10)
        axy.set_title(f"{sc['name']}\n{sc['mode']}模, f={sc['frequency_GHz']:.0f}GHz, 反射数={sum(sc['reflections'])}")
        axy.set_xlabel("x / m")
        axy.set_ylabel("y / m")
        axy.set_aspect("equal")
        axy.grid(True, alpha=0.18)
    for axy in axes.ravel()[len(scenarios):]:
        axy.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), label=r"$n_e$ ($10^{19}$ m$^{-3}$)", shrink=0.85)
    fig.suptitle(title, fontsize=14)
    fig.savefig(os.path.join(cfg.output_dir, fname), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_summary(path: str, cfg: TokamakConfig, data: Dict, scenarios: List[Dict]) -> None:
    eq = data["eq"]
    nc = critical_density_o_mode(cfg.ray_frequency_GHz)
    lines = [
        "聚变等离子体中电磁波束追踪模拟程序运行摘要",
        "=" * 36,
        "一、模型设置",
        f"平衡约束方式 = {cfg.equilibrium_mode}",
        f"目标总等离子体电流 Ip_target = {cfg.Ip_target:.6e} A = {cfg.Ip_target/1e3:.3f} kA",
        f"电流密度剖面指数 alpha_j = {cfg.alpha_j:.3f}",
        "O/X 模冷等离子体折射率平方用于判断传播、截止与反射。",
        "",
        "二、关键参数",
        f"R0 = {cfg.R0:.3f} m, a = {cfg.a:.3f} m, B0 = {cfg.B0:.3f} T",
        f"q0 = {cfg.q0:.3f}, qa_effective = {float(eq.get('qa_eff', cfg.qa)):.3f}, alpha_q = {cfg.alpha_q:.3f}",
        f"n0 = {cfg.n0:.3e} m^-3, alpha_n = {cfg.alpha_n:.3f}, edge_density_fraction = {cfg.edge_density_fraction:.3f}",
        f"wave_mode = {cfg.wave_mode}, f = {cfg.ray_frequency_GHz:.3f} GHz",
        "",
        "三、计算结果",
        f"总等离子体电流 Ip = {eq['Ip']:.6e} A = {eq['Ip']/1e3:.3f} kA",
        f"边界极向磁场 Bp(a) = {eq['Bp'][-1]:.6f} T",
        f"中心电流密度 jφ(0) = {eq['jphi'][0]:.6e} A/m^2",
        f"O 模截止密度 nc = {nc:.6e} m^-3 @ {cfg.ray_frequency_GHz:.1f} GHz",
        f"中心密度 n0/nc = {cfg.n0/nc:.3f}",
        "",
        "四、射线状态统计",
    ]
    for sc in scenarios:
        lines.append(f"{sc['name']} | {sc['mode']} | {sc['frequency_GHz']:.0f} GHz | statuses={sc['ray_statuses']} | reflections={sc['reflections']}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_all(cfg: TokamakConfig | None = None) -> Tuple[Dict, List[Dict]]:
    if cfg is None:
        cfg = TokamakConfig()
    ensure_dir(cfg.output_dir)
    data = build_fields(cfg)

    # 多工况：默认模式
    scenarios = [run_antenna_case(case, cfg, mode=cfg.wave_mode, freq_GHz=cfg.ray_frequency_GHz) for case in DEFAULT_ANTENNA_CASES]

    # 频率对比 + O/X 模对比，只取默认天线工况，避免图片过多。
    default_case = DEFAULT_ANTENNA_CASES[1]
    freq_scenarios = [run_antenna_case(default_case, cfg, mode="O", freq_GHz=f) for f in [60.0, 84.0, 110.0]]
    mode_scenarios = [run_antenna_case(default_case, cfg, mode=m, freq_GHz=cfg.ray_frequency_GHz) for m in ["O", "X"]]

    if cfg.save_figures:
        plot_profiles(data, cfg)
        plot_2d_maps(data, cfg)
        plot_rays(data, cfg, scenarios, "03_多工况天线射线追踪.png", "多工况天线射线追踪")
        plot_rays(data, cfg, freq_scenarios, "04_不同频率射线追踪.png", "不同频率下的 O 模射线追踪")
        plot_rays(data, cfg, mode_scenarios, "05_OX模式射线追踪对比.png", "O/X 模射线追踪对比")

    all_scenarios = scenarios + freq_scenarios + mode_scenarios
    if cfg.save_csv:
        save_profile_csv(os.path.join(cfg.output_dir, "profiles_equilibrium.csv"), data, cfg)
        save_ray_csv(os.path.join(cfg.output_dir, "ray_paths_OX.csv"), all_scenarios)
        with open(os.path.join(cfg.output_dir, "config_used.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["parameter", "value"])
            for k, v in asdict(cfg).items():
                w.writerow([k, v])
    write_summary(os.path.join(cfg.output_dir, "运行结果摘要.txt"), cfg, data, all_scenarios)
    return data, all_scenarios


if __name__ == "__main__":
    cfg = TokamakConfig()
    data, scenarios = run_all(cfg)
    eq = data["eq"]
    print(f"输出文件夹：{cfg.output_dir}")
    print(f"q(0)={eq['q'][0]:.3f}, q(a)={eq['q'][-1]:.3f}")
    print(f"Ip={eq['Ip']/1e3:.3f} kA, Bp(a)={eq['Bp'][-1]:.4f} T, jphi(0)={eq['jphi'][0]:.3e} A/m^2")
    print("已生成：01_一维剖面、02_二维场分布、03_多工况射线、04_不同频率、05_OX对比、CSV 与运行摘要。")
