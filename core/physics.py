#!/usr/bin/env python
"""Engineering fluid mechanics, thermodynamics, and weapon-kinematics utilities (US Customary Units)."""

from __future__ import annotations

import math

# US Customary <-> internal physics conversion constants
INCHES_TO_METERS = 0.0254
FT_TO_METER = 0.3048
FT3_TO_M3 = 0.028316846592
GAL_TO_M3 = 0.003785411784
GAL_TO_FT3 = GAL_TO_M3 / FT3_TO_M3  # 0.1336805556 ft³/gal
GPM_TO_M3S = GAL_TO_M3 / 60.0
GPM_TO_CFS = GAL_TO_FT3 / 60.0  # 1/448.83117 ft³/s per gpm
SCFM_TO_M3S = FT3_TO_M3 / 60.0
LB_TO_KG = 0.45359237
LB_FT3_TO_KG_M3 = LB_TO_KG / FT3_TO_M3  # 16.01846337 kg/m³ per lb/ft³
LB_FT_S_TO_PA_S = LB_TO_KG / FT_TO_METER  # 1.48816394 Pa·s per lb/(ft·s)
PSI_TO_PASCAL = 6894.757293168
KPSI_TO_PA = PSI_TO_PASCAL * 1000.0
G_STD_FT_S2 = 32.17404856

R_AIR = 287.05  # J / (kg·K)
STD_TEMP_K = 288.15  # 59 °F standard atmosphere
STD_PRESSURE_PA = 101_325.0
STD_AIR_DENSITY = STD_PRESSURE_PA / (R_AIR * STD_TEMP_K)


def f_to_k(temp_f: float) -> float:
    """Convert Fahrenheit (°F) to Kelvin (K)."""
    return (float(temp_f) - 32.0) * (5.0 / 9.0) + 273.15


def k_to_f(temp_k: float) -> float:
    """Convert Kelvin (K) to Fahrenheit (°F)."""
    return (float(temp_k) - 273.15) * (9.0 / 5.0) + 32.0


def hydrostatic_pressure(
    sea_depth_ft: float, density_lb_ft3: float = 63.99, g_ft_s2: float = 32.174
) -> float:
    """Return gauge ambient seawater pressure in psi at a given sea depth (ft)."""
    density_si = density_lb_ft3 * LB_FT3_TO_KG_M3
    g_si = g_ft_s2 * FT_TO_METER
    depth_m = sea_depth_ft * FT_TO_METER
    return (density_si * g_si * depth_m) / PSI_TO_PASCAL


def absolute_sea_pressure_pa(
    sea_depth_ft: float,
    density_lb_ft3: float = 63.99,
    g_ft_s2: float = 32.174,
    atm_pressure_psi: float = 14.7,
) -> float:
    """Return absolute seawater pressure (Pa) at depth (ft)."""
    return (atm_pressure_psi + hydrostatic_pressure(sea_depth_ft, density_lb_ft3, g_ft_s2)) * PSI_TO_PASCAL


def pipe_area_diam(diam_in: float) -> float:
    """Cross-sectional area of a circular pipe in square feet (ft²) given diameter in inches."""
    diam_ft = max(diam_in, 1e-6) / 12.0
    return math.pi * (diam_ft / 2.0) ** 2


def pipe_area_m2(diam_in: float) -> float:
    """Cross-sectional area of a circular pipe in m² given diameter in inches."""
    diam_m = max(diam_in, 1e-6) * INCHES_TO_METERS
    return math.pi * (diam_m / 2.0) ** 2


def haaland_friction_factor(
    reynolds: float, roughness_in: float, diam_in: float
) -> float:
    """Darcy friction factor via Hagen-Poiseuille (laminar) or Haaland (turbulent)."""
    if reynolds <= 1e-9:
        return 0.0
    if reynolds < 2300.0:
        return 64.0 / reynolds
    rel_rough = max(roughness_in, 0.0) / max(diam_in, 1e-6)
    term = (rel_rough / 3.7) ** 1.11 + 6.9 / reynolds
    inv_sqrt_f = -1.8 * math.log10(max(term, 1e-12))
    return 1.0 / (inv_sqrt_f * inv_sqrt_f)


def darcy_weisbach_drop_pa(
    flow_m3s: float,
    diam_in: float,
    length_ft: float = 1.0,
    roughness_in: float = 0.00177,
    k_minor: float = 0.0,
    density_lb_ft3: float = 62.43,
    viscosity_lb_ft_s: float = 0.000672,
    valve_cv: float | None = None,
) -> float:
    """Total incompressible pressure drop (Pa) including Darcy friction, minor K, and USCS valve Cv."""
    q = abs(flow_m3s)
    if q <= 1e-12 or diam_in <= 0:
        return 0.0
    diam_m = diam_in * INCHES_TO_METERS
    length_m = max(length_ft, 0.0) * FT_TO_METER
    density_si = max(density_lb_ft3 * LB_FT3_TO_KG_M3, 1.0)
    visc_si = max(viscosity_lb_ft_s * LB_FT_S_TO_PA_S, 1e-9)
    area = math.pi * (diam_m / 2.0) ** 2
    velocity = q / area
    reynolds = (density_si * velocity * diam_m) / visc_si
    f = haaland_friction_factor(reynolds, roughness_in, diam_in)
    k_total = f * (length_m / diam_m) + max(k_minor, 0.0)
    dp_pipe = k_total * 0.5 * density_si * velocity * velocity
    dp_valve = 0.0
    if valve_cv is not None and valve_cv > 0:
        # USCS Cv (gpm / sqrt(psi)): Q_gpm = Cv * sqrt(dP_psi / SG)
        q_gpm = q / GPM_TO_M3S
        sg = max(density_si / 1000.0, 1e-4)
        dp_valve = sg * (q_gpm / valve_cv) ** 2 * PSI_TO_PASCAL
    return dp_pipe + dp_valve


def solve_pump_system_flow_m3s(
    pump_head_pa: float,
    pump_max_flow_m3s: float,
    static_assist_pa: float,
    diam_in: float,
    length_ft: float,
    roughness_in: float,
    k_minor: float,
    density_lb_ft3: float,
    viscosity_lb_ft_s: float,
    valve_cv: float | None = None,
) -> float:
    """Solve operating flow Q (m³/s) where parabolic pump curve + static head meets system loss."""
    if pump_max_flow_m3s <= 0 or diam_in <= 0:
        return 0.0
    avail_zero = pump_head_pa + static_assist_pa
    if avail_zero <= 0:
        return 0.0

    def _net_head(q: float) -> float:
        ratio = q / pump_max_flow_m3s
        p_pump = pump_head_pa * max(0.0, 1.0 - ratio * ratio) if ratio < 1.0 else 0.0
        p_loss = darcy_weisbach_drop_pa(
            q, diam_in, length_ft, roughness_in, k_minor, density_lb_ft3, viscosity_lb_ft_s, valve_cv
        )
        return (p_pump + static_assist_pa) - p_loss

    hi = pump_max_flow_m3s * (2.5 if static_assist_pa > 0 else 1.0)
    while _net_head(hi) > 0 and hi < pump_max_flow_m3s * 10.0:
        hi *= 1.5
    lo = 0.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if _net_head(mid) > 0:
            lo = mid
        else:
            hi = mid
    return lo


def solve_pressure_driven_flow_m3s(
    delta_p_pa: float,
    diam_in: float,
    length_ft: float,
    roughness_in: float,
    k_minor: float,
    density_lb_ft3: float,
    viscosity_lb_ft_s: float,
    valve_cv: float | None = None,
    max_flow_m3s: float = 1.0,
) -> float:
    """Solve incompressible flow Q (m³/s) driven by a fixed differential pressure ΔP (Pa)."""
    if delta_p_pa <= 0 or diam_in <= 0:
        return 0.0
    lo, hi = 0.0, max(max_flow_m3s, 1e-4)
    while (
        darcy_weisbach_drop_pa(hi, diam_in, length_ft, roughness_in, k_minor, density_lb_ft3, viscosity_lb_ft_s, valve_cv)
        < delta_p_pa
        and hi < 50.0
    ):
        hi *= 2.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        if (
            darcy_weisbach_drop_pa(mid, diam_in, length_ft, roughness_in, k_minor, density_lb_ft3, viscosity_lb_ft_s, valve_cv)
            < delta_p_pa
        ):
            lo = mid
        else:
            hi = mid
    return lo


def compressible_orifice_mass_flow(
    p_up_pa: float,
    t_up_k: float,
    p_down_pa: float,
    valve_diam_in: float,
    cd: float = 0.65,
    pipe_diam_in: float | None = None,
    pipe_length_ft: float = 0.0,
    roughness_in: float = 0.00177,
    k_minor: float = 0.0,
    gamma: float = 1.4,
    gas_r: float = R_AIR,
) -> tuple[float, bool]:
    """Isentropic compressible orifice/line mass flow (kg/s internal) and choked flag."""
    if p_up_pa <= p_down_pa or p_up_pa <= 0 or t_up_k <= 0 or valve_diam_in <= 0 or cd <= 0:
        return 0.0, False

    area_v = pipe_area_m2(valve_diam_in)
    p_ratio = max(p_down_pa, 0.0) / p_up_pa
    r_crit = (2.0 / (gamma + 1.0)) ** (gamma / (gamma - 1.0))
    is_choked = p_ratio <= r_crit

    cd_eff = cd
    if pipe_diam_in is not None and pipe_diam_in > 0 and (pipe_length_ft > 0 or k_minor > 0):
        area_p = pipe_area_m2(pipe_diam_in)
        diam_p_ft = pipe_diam_in / 12.0
        f_gas = haaland_friction_factor(5e5, roughness_in, pipe_diam_in)
        k_line = f_gas * (max(pipe_length_ft, 0.0) / diam_p_ft) + max(k_minor, 0.0)
        area_ratio = area_v / max(area_p, 1e-9)
        cd_eff = 1.0 / math.sqrt((1.0 / (cd * cd)) + k_line * area_ratio * area_ratio)

    if is_choked:
        factor = math.sqrt((gamma / (gas_r * t_up_k)) * (2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0)))
    else:
        term = max(0.0, p_ratio ** (2.0 / gamma) - p_ratio ** ((gamma + 1.0) / gamma))
        factor = math.sqrt((2.0 * gamma / ((gamma - 1.0) * gas_r * t_up_k)) * term)

    return cd_eff * area_v * p_up_pa * factor, is_choked


def pressure_drop_pipe(
    flow_gpm: float,
    diam_in: float,
    viscosity_lb_ft_s: float = 0.000672,
    density_lb_ft3: float = 62.43,
) -> float:
    """Compute pressure drop (psi) for 1 ft of smooth pipe given USCS inputs."""
    if flow_gpm == 0:
        return 0.0
    flow_m3s = flow_gpm * GPM_TO_M3S
    diam_m = diam_in * INCHES_TO_METERS
    area = pipe_area_m2(diam_in)
    velocity = flow_m3s / area
    density_si = density_lb_ft3 * LB_FT3_TO_KG_M3
    visc_si = viscosity_lb_ft_s * LB_FT_S_TO_PA_S
    Re = (density_si * abs(velocity) * diam_m) / visc_si
    if Re < 2000:
        f = 64.0 / Re
    else:
        f = 0.3164 / (Re ** 0.25)
    length_m = 1.0 * FT_TO_METER
    dp_pa = f * (length_m / diam_m) * 0.5 * density_si * velocity ** 2
    return dp_pa / PSI_TO_PASCAL


def pipe_velocity(flow_gpm: float, diam_in: float) -> float:
    """Return linear velocity (ft/s) in a pipe given volumetric flow (gpm) and diameter (in)."""
    area_ft2 = pipe_area_diam(diam_in)
    flow_cfs = flow_gpm * GPM_TO_CFS
    return flow_cfs / area_ft2


def mass_flow(flow_gpm: float, density_lb_ft3: float, diam_in: float) -> float:
    """Return mass flow rate (lb/s) for a given volumetric flow (gpm), density (lb/ft³), and diameter (in)."""
    return pipe_velocity(flow_gpm, diam_in) * density_lb_ft3 * pipe_area_diam(diam_in)


def pressure_drop_pipe_gas(
    flow_gpm: float,
    diam_in: float,
    density_lb_ft3: float,
    viscosity_lb_ft_s: float,
    temperature_f: float = 68.0,
    length_ft: float = 1.0,
) -> float:
    """Approximate pressure drop (psi) for compressible gas flow using Darcy-Weisbach."""
    if flow_gpm == 0:
        return 0.0
    flow_m3s = flow_gpm * GPM_TO_M3S
    diam_m = diam_in * INCHES_TO_METERS
    area = pipe_area_m2(diam_in)
    velocity = flow_m3s / area
    density_si = density_lb_ft3 * LB_FT3_TO_KG_M3
    visc_si = viscosity_lb_ft_s * LB_FT_S_TO_PA_S
    Re = (density_si * abs(velocity) * diam_m) / visc_si
    if Re < 2000:
        f = 64.0 / Re
    else:
        f = 0.3164 / (Re ** 0.25)
    length_m = length_ft * FT_TO_METER
    dp_pa = f * (length_m / diam_m) * 0.5 * density_si * velocity ** 2
    return dp_pa / PSI_TO_PASCAL


def fill_time(volume_ft3: float, flow_gpm: float) -> float:
    """Return the time (seconds) to fill a volume (ft³) given flow rate (gpm)."""
    if flow_gpm <= 0:
        return float("inf")
    return volume_ft3 / (flow_gpm * GPM_TO_CFS)


def pressure_charge_time(
    tank_volume_ft3: float,
    target_pressure_psi: float,
    source_pressure_psi: float,
    flow_gpm: float,
    initial_pressure_psi: float = 0.0,
) -> float:
    """Estimate the time (seconds) to pressurise a tank (USCS)."""
    if flow_gpm <= 0 or target_pressure_psi <= source_pressure_psi:
        return 0.0
    delta_p = target_pressure_psi - source_pressure_psi
    return (delta_p / source_pressure_psi) * (tank_volume_ft3 / (flow_gpm * GPM_TO_CFS))


def hydraulic_actuation_time(cylinder_volume_ft3: float, flow_gpm: float) -> float:
    """Time (s) for a hydraulic cylinder (ft³) to extend given a flow rate (gpm)."""
    if flow_gpm <= 0:
        return float("inf")
    return cylinder_volume_ft3 / (flow_gpm * GPM_TO_CFS)


__all__ = [
    "INCHES_TO_METERS",
    "FT_TO_METER",
    "FT3_TO_M3",
    "GAL_TO_M3",
    "GAL_TO_FT3",
    "GPM_TO_M3S",
    "GPM_TO_CFS",
    "SCFM_TO_M3S",
    "LB_TO_KG",
    "LB_FT3_TO_KG_M3",
    "LB_FT_S_TO_PA_S",
    "PSI_TO_PASCAL",
    "KPSI_TO_PA",
    "R_AIR",
    "STD_TEMP_K",
    "STD_PRESSURE_PA",
    "STD_AIR_DENSITY",
    "f_to_k",
    "k_to_f",
    "hydrostatic_pressure",
    "absolute_sea_pressure_pa",
    "pipe_area_diam",
    "pipe_area_m2",
    "haaland_friction_factor",
    "darcy_weisbach_drop_pa",
    "solve_pump_system_flow_m3s",
    "solve_pressure_driven_flow_m3s",
    "compressible_orifice_mass_flow",
    "pressure_drop_pipe",
    "pipe_velocity",
    "mass_flow",
    "pressure_drop_pipe_gas",
    "fill_time",
    "pressure_charge_time",
    "hydraulic_actuation_time",
]
