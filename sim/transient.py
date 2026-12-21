"""Transient time-stepped ODE salvo, ATP ejection, and weapon-reload simulator.

Tracks real-time pressures, temperatures, water fill fractions, hydraulic
accumulator state, shared HP air bank / impulse tank blowdown and recharge,
Darcy-Weisbach pipe & valve losses, Water-Ram / Air-Turbine-Pump (ATP) weapon
kinematics, and concurrent 3D stow-to-tube weapon handling animations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

from config.config_manager import ConfigManager
from core.components import BladderAccumulator, GasVessel
from core.physics import (
    FT_TO_METER,
    FT3_TO_M3,
    GAL_TO_M3,
    GPM_TO_M3S,
    INCHES_TO_METERS,
    KPSI_TO_PA,
    LB_FT3_TO_KG_M3,
    LB_TO_KG,
    PSI_TO_PASCAL,
    R_AIR,
    SCFM_TO_M3S,
    STD_AIR_DENSITY,
    absolute_sea_pressure_pa,
    compressible_orifice_mass_flow,
    darcy_weisbach_drop_pa,
    f_to_k,
    solve_pressure_driven_flow_m3s,
    solve_pump_system_flow_m3s,
)


# ---------------------------------------------------------------------------
# 3D Stow-slot & tube coordinate catalog (mirrors ui/torpedo_viewer.py layout)
# ---------------------------------------------------------------------------

# Canonical room geometry constants shared with ui/torpedo_viewer.py
GEOM_VERSION = 3
UPPER_TUBE_Z = 0.20  # 1.70 m above deck (deck_z = -1.50 m)
LOWER_TUBE_Z = -1.00  # 0.50 m above deck


def build_room_kinematics_geometry() -> Dict[str, Any]:
    """Return canonical 3D stow slot coordinates and tube vectors for animation."""
    weapon_radius = 0.25
    weapon_gap = 0.10
    weapon_pitch = 2.0 * weapon_radius + weapon_gap  # 0.60 m
    walkway_width = 0.70
    weapon_length = 3.66

    inboard_ys = [
        -1.5 * weapon_pitch,
        -0.5 * weapon_pitch,
        0.5 * weapon_pitch,
        1.5 * weapon_pitch,
    ]
    inboard_half_width = 1.5 * weapon_pitch + weapon_radius  # 1.15 m

    tube_length = 4.0
    tube_yaw_deg = 5.0
    yaw_rad = math.radians(tube_yaw_deg)
    breech_thick = 0.10
    breech_w = 0.7881

    s_fwd_nose = -(1.50 + breech_thick / 2.0)  # -1.55 m
    s_fwd_tail = s_fwd_nose - weapon_length
    s_aft_nose = s_fwd_tail - weapon_gap
    s_aft_tail = s_aft_nose - weapon_length

    breech_y = (
        (inboard_half_width + walkway_width)
        - s_aft_tail * math.sin(yaw_rad)
        + weapon_radius * math.cos(yaw_rad)
    )
    tube_center_x = 5.0
    breech_center_x = tube_center_x - (tube_length / 2.0) * math.cos(yaw_rad)
    breech_aft_x = (
        tube_center_x
        - (tube_length / 2.0 + breech_thick / 2.0) * math.cos(yaw_rad)
        - (breech_w / 2.0) * math.sin(yaw_rad)
    )
    fwd_inboard_fwd_x = breech_aft_x - 1.5
    aft_inboard_fwd_x = fwd_inboard_fwd_x - weapon_length - weapon_gap

    # Upper tubes & stows sit at 1.70 m above deck (deck_z = -1.50 -> +0.20 m)
    upper_z = UPPER_TUBE_Z
    lower_z = LOWER_TUBE_Z

    # Build the exact 32 stow slots in the same ordering as ui/torpedo_viewer.py
    # Order: Inboard (Fwd Upper[4], Fwd Lower[4], Aft Upper[4], Aft Lower[4]) -> indices 0..15
    #        Outboard (Fwd Port/Stbd Upper/Lower [8], Aft Port/Stbd Upper/Lower [8]) -> indices 16..31
    slots: list[dict[str, Any]] = []
    for bay_label, bay_fwd_x in (("Fwd", fwd_inboard_fwd_x), ("Aft", aft_inboard_fwd_x)):
        bay_cx = bay_fwd_x - weapon_length / 2.0
        for tier_z in (upper_z, lower_z):
            for wy in inboard_ys:
                slots.append({
                    "idx": len(slots),
                    "bay": bay_label,
                    "group": "inboard",
                    "side": 1.0 if wy >= 0 else -1.0,
                    "tier_z": tier_z,
                    "cx": bay_cx,
                    "cy": wy,
                    "cz": tier_z,
                    "yaw_deg": 0.0,
                    "is_aligned": False,
                })

    for bay_label, s_center in (
        ("Fwd", s_fwd_nose - weapon_length / 2.0),
        ("Aft", s_aft_nose - weapon_length / 2.0),
    ):
        for side_sign in (1.0, -1.0):
            yaw_deg = side_sign * tube_yaw_deg
            rad = math.radians(yaw_deg)
            ax_x, ax_y = math.cos(rad), math.sin(rad)
            out_nx, out_ny = -side_sign * math.sin(rad), side_sign * math.cos(rad)
            in_cx = breech_center_x + s_center * ax_x
            in_cy = side_sign * breech_y + s_center * ax_y
            out_cx = in_cx + weapon_pitch * out_nx
            out_cy = in_cy + weapon_pitch * out_ny
            for tier_z in (upper_z, lower_z):
                slots.append({
                    "idx": len(slots),
                    "bay": bay_label,
                    "group": "outboard_inner",
                    "side": side_sign,
                    "tier_z": tier_z,
                    "cx": in_cx,
                    "cy": in_cy,
                    "cz": tier_z,
                    "yaw_deg": yaw_deg,
                    "is_aligned": True,
                })
                slots.append({
                    "idx": len(slots),
                    "bay": bay_label,
                    "group": "outboard_outer",
                    "side": side_sign,
                    "tier_z": tier_z,
                    "cx": out_cx,
                    "cy": out_cy,
                    "cz": tier_z,
                    "yaw_deg": yaw_deg,
                    "is_aligned": False,
                })

    # Per-tube geometry (Tube 1: Port Upper, Tube 2: Stbd Upper, Tube 3: Port Lower, Tube 4: Stbd Lower)
    tubes: dict[int, dict[str, Any]] = {}
    for tid, (side_sign, tz) in enumerate(((1.0, upper_z), (-1.0, upper_z), (1.0, lower_z), (-1.0, lower_z)), 1):
        yaw_deg = side_sign * tube_yaw_deg
        rad = math.radians(yaw_deg)
        ax_x, ax_y = math.cos(rad), math.sin(rad)
        # Loading tray center (1.5 m aft of breech, aligned with tube axis)
        s_tray = s_fwd_nose - weapon_length / 2.0
        # Seated inside tube center (just forward of breech inside barrel)
        s_seated = tube_length / 2.0
        tubes[tid] = {
            "side": side_sign,
            "tier_z": tz,
            "yaw_deg": yaw_deg,
            "ax_x": ax_x,
            "ax_y": ax_y,
            "breech_x": breech_center_x,
            "breech_y": side_sign * breech_y,
            "tray_cx": breech_center_x + s_tray * ax_x,
            "tray_cy": side_sign * breech_y + s_tray * ax_y,
            "seated_cx": breech_center_x + s_seated * ax_x,
            "seated_cy": side_sign * breech_y + s_seated * ax_y,
            "muzzle_exit_s": tube_length + 3.5,  # approximate hull exit distance along axis
            "weapon_length": weapon_length,
        }

    return {"slots": slots, "tubes": tubes}


@dataclass
class TubeState:
    tube_id: int
    side: float  # +1 port, -1 stbd
    tier_z: float
    loaded: bool = True
    phase: str = "IDLE"
    phase_start_t: float = 0.0
    phase_progress: float = 0.0
    phase_duration_est: float = 0.0
    breech_frac: float = 0.0  # 0=closed, 1=open
    breech_locked: bool = True
    muzzle_frac: float = 0.0  # 0=closed, 1=open
    slide_operated: bool = False
    fill_frac: float = 0.0  # 0=dry, 1=full
    pressure_pa: float = 101_325.0
    # Active weapon handling / firing kinematics
    assigned_slot: int | None = None
    slot_start_pose: tuple[float, float, float, float] | None = None
    weapon_disp_m: float = 0.0
    weapon_vel_m_s: float = 0.0
    peak_g: float = 0.0
    peak_dp_psi: float = 0.0
    fire_valve_t: float = 0.0
    # Residual hydraulic volume needed for current hydraulic phase
    hyd_vol_rem_m3: float = 0.0
    hyd_vol_total_m3: float = 0.0
    # Active handling / firing animation pose (cx, cy, cz, yaw_deg)
    active_weapon_pose: list[float] | None = None
    # Crew/prep/hydraulic-loader reservations
    holding_crew: bool = False
    holding_prep: bool = False
    holding_hyd_loader: bool = False
    hyd_wait_s: float = 0.0
    # Round assignment
    queued_rounds: int = 0
    rounds_fired: int = 0
    # Post-launch glide animation (weapon continues clear into water after muzzle exit)
    gliding_weapons: list[dict[str, Any]] = field(default_factory=list)


def _select_next_stow_slot(
    tube_id: int,
    tube_geom: dict[str, Any],
    slots: list[dict[str, Any]],
    occupied: list[bool],
) -> int | None:
    """Pick the closest available stow slot prioritizing same side & same tier."""
    side = tube_geom["side"]
    tz = tube_geom["tier_z"]

    def _priority(slot: dict[str, Any]) -> tuple[int, int, int, int, float]:
        same_side = 0 if slot["side"] == side else 1
        same_tier = 0 if slot["tier_z"] == tz else 1
        grp_rank = {"outboard_inner": 0, "outboard_outer": 1, "inboard": 2}[slot["group"]]
        bay_rank = 0 if slot["bay"] == "Fwd" else 1
        dist = math.hypot(slot["cx"] - tube_geom["tray_cx"], slot["cy"] - tube_geom["tray_cy"])
        return (same_side, same_tier, grp_rank, bay_rank, dist)

    candidates = [s for s in slots if occupied[s["idx"]]]
    if not candidates:
        return None
    candidates.sort(key=_priority)
    return candidates[0]["idx"]


def run_transient_simulation(
    config_path: str = "config/manifest.yaml",
    *,
    scenario: str = "full_salvo",
    target_tube: int = 1,
    manifest_override: Dict[str, Any] | None = None,
    record_timeline: bool = True,
) -> Dict[str, Any]:
    """Run the transient time-stepped ODE torpedo launch & salvo simulation.

    Parameters
    ----------
    config_path:
        Path to ``manifest.yaml``.
    scenario:
        ``"full_salvo"`` (salvo + concurrent reload & recovery),
        ``"prep_tube"`` (single-tube flood/equalize/charge/muzzle/slide),
        ``"fire_tube"`` (single-tube prep + ATP fire + post-fire recovery), or
        ``"reload_tube"`` (single-tube drain/open + stow transfer + ram + close/lock).
    target_tube:
        1-based tube index used by single-tube macro scenarios.
    manifest_override:
        Optional in-memory manifest dictionary to simulate without touching disk.
    """
    if manifest_override is not None:
        raw = manifest_override
    else:
        raw = ConfigManager(config_path)._manifest

    env = raw.get("environment", {})
    weapon = raw.get("weapon", {})
    tube_cfg = raw.get("tube", {})
    sys_cfg = raw.get("system", {})
    hyd = raw.get("hydraulics", {})
    pneu = raw.get("pneumatics", {})
    atp = raw.get("atp", {})
    fl = raw.get("flood_drain", {})
    hand = raw.get("handling", {})
    runs = raw.get("pipe_runs", {})

    # --- Environment (USCS -> internal SI physics) ---
    sea_depth_ft = float(env.get("sea_depth_ft", 150.0))
    rho_w_lb_ft3 = max(float(env.get("water_density_lb_ft3", 63.99)), 10.0)
    mu_w_lb_ft_s = max(float(env.get("water_viscosity_lb_ft_s", 0.000726)), 1e-7)
    g_ft_s2 = max(float(env.get("gravity_ft_s2", 32.174)), 0.5)
    rho_w = rho_w_lb_ft3 * LB_FT3_TO_KG_M3
    g = g_ft_s2 * FT_TO_METER
    p_atm_psi = max(float(env.get("atmospheric_pressure_psi", 14.7)), 1.0)
    p_cabin_psi = max(float(env.get("cabin_pressure_psi", 14.7)), 1.0)
    p_cabin_pa = p_cabin_psi * PSI_TO_PASCAL
    p_sea_pa = absolute_sea_pressure_pa(sea_depth_ft, rho_w_lb_ft3, g_ft_s2, p_atm_psi)
    t_amb_k = f_to_k(float(env.get("ambient_air_temp_f", 71.6)))

    # --- Weapon & Tube ---
    w_diam_m = max(float(weapon.get("diameter_in", 21.0)), 1.0) * INCHES_TO_METERS
    w_len_m = max(float(weapon.get("length_ft", 12.0)), 1.0) * FT_TO_METER
    w_mass_kg = max(float(weapon.get("mass_lb", 2000.0)), 10.0) * LB_TO_KG
    w_cd = max(float(weapon.get("drag_coeff", 0.28)), 0.0)
    w_cm = max(float(weapon.get("added_mass_coeff", 0.12)), 0.0)
    w_mu_g = max(float(weapon.get("guide_friction_coeff", 0.06)), 0.0)
    w_area = math.pi * (w_diam_m / 2.0) ** 2
    w_vol = w_area * w_len_m
    m_eff = w_mass_kg * (1.0 + w_cm)
    submerged_weight_n = max(0.0, w_mass_kg - rho_w * w_vol) * g

    tube_diam_m = max(
        float(tube_cfg.get("inner_diameter_in", 22.0)) * INCHES_TO_METERS,
        w_diam_m + 0.015,
    )
    tube_len_m = max(float(tube_cfg.get("length_ft", 13.5)) * FT_TO_METER, w_len_m + 0.2)
    tube_area = math.pi * (tube_diam_m / 2.0) ** 2
    annular_area = max(tube_area - w_area, 1e-4)
    v_ullage = max(float(tube_cfg.get("ullage_volume_ft3", 4.0)), 0.1) * FT3_TO_M3
    v_tube_empty = tube_area * tube_len_m + v_ullage
    v_flood_loaded = max(0.05, v_tube_empty - w_vol)

    # --- Pneumatics (USCS) ---
    air_gamma = max(float(pneu.get("air_gamma", 1.4)), 1.05)
    poly_n = max(float(pneu.get("polytropic_n", 1.25)), 1.0)
    tau_th = max(float(pneu.get("thermal_tau_s", 90.0)), 1.0)
    cp_air = (air_gamma / (air_gamma - 1.0)) * R_AIR

    v_bank = max(float(pneu.get("air_bank_volume_ft3", 450.0)), 1.0) * FT3_TO_M3
    p_bank_target_pa = max(float(pneu.get("air_bank_target_pressure_psi", 4500.0)), 100.0) * PSI_TO_PASCAL
    p_bank_min_pa = max(float(pneu.get("air_bank_min_pressure_psi", 1800.0)), 50.0) * PSI_TO_PASCAL
    comp_scfm = max(float(pneu.get("compressor_flow_scfm", 84.76)), 0.0)
    comp_eff = max(min(float(pneu.get("compressor_efficiency", 0.78)), 1.0), 0.05)
    comp_mdot_max = comp_scfm * SCFM_TO_M3S * STD_AIR_DENSITY * comp_eff

    v_imp = max(float(pneu.get("impulse_tank_volume_ft3", 176.6)), 1.0) * FT3_TO_M3
    p_imp_target_pa = max(float(pneu.get("impulse_pressure_psi", 1200.0)), 100.0) * PSI_TO_PASCAL

    air_main_len_ft = max(float(pneu.get("air_main_pipe_length_ft", 37.73)), 0.5)
    air_main_diam = max(float(pneu.get("air_main_pipe_diam_in", 1.5)), 0.1)
    air_rough_in = max(float(pneu.get("air_pipe_roughness_in", 0.00177)), 0.0)
    air_k_minor = max(float(pneu.get("air_pipe_k_minor", 6.5)), 0.0)
    air_chg_diam = max(float(pneu.get("air_charge_valve_diam_in", 1.0)), 0.1)
    air_cd = max(float(pneu.get("air_valve_cd", 0.65)), 0.05)

    fire_valve_diam = max(float(pneu.get("flush_valve_diameter_in", 4.0)), 0.2)
    fire_valve_cd = max(float(pneu.get("firing_valve_cd", 0.72)), 0.05)
    imp_pipe_len_ft = max(float(pneu.get("impulse_pipe_length_ft", 12.47)), 0.5)
    imp_pipe_diam = max(float(pneu.get("impulse_pipe_diam_in", 4.0)), 0.2)
    imp_pipe_k = max(float(pneu.get("impulse_pipe_k_minor", 4.2)), 0.0)

    vent_diam = max(float(pneu.get("vent_valve_diam_in", 1.5)), 0.1)
    vent_len_ft = max(float(pneu.get("vent_pipe_length_ft", 8.2)), 0.5)

    # --- ATP (USCS) ---
    eta_atp = max(min(float(atp.get("turbine_efficiency", 0.62)), 1.0), 0.05)
    slug_len_ft = max(float(atp.get("slug_pipe_length_ft", 7.22)), 0.5)
    slug_diam = max(float(atp.get("slug_pipe_diam_in", 12.0)), 0.5)
    slug_k = max(float(atp.get("slug_k_minor", 2.8)), 0.0)
    ann_leak_cd = max(float(atp.get("annular_leak_cd", 0.60)), 0.0)
    max_eject_dp_pa = max(float(atp.get("max_ejection_pressure_psi", 85.0)), 5.0) * PSI_TO_PASCAL
    poppet_open_s = max(float(atp.get("firing_valve_open_time_s", 0.18)), 0.01)

    # --- Flood / Drain (USCS) ---
    flood_head_pa = max(float(fl.get("flood_pump_head_psi", 120.0)), 0.0) * PSI_TO_PASCAL
    flood_qmax_gpm = max(float(fl.get("flood_pump_max_flow_gpm", 924.6)), 1.0)
    flood_qmax_m3s = flood_qmax_gpm * GPM_TO_M3S
    drain_head_pa = max(float(fl.get("drain_pump_head_psi", 95.0)), 0.0) * PSI_TO_PASCAL
    drain_qmax_m3s = max(float(fl.get("drain_pump_max_flow_gpm", 739.7)), 1.0) * GPM_TO_M3S
    fl_len_ft = max(float(fl.get("flood_pipe_length_ft", 21.33)), 0.5)
    fl_diam = max(float(fl.get("flood_pipe_diam_in", 4.0)), 0.1)
    fl_rough_in = max(float(fl.get("flood_pipe_roughness_in", 0.00177)), 0.0)
    fl_k = max(float(fl.get("flood_pipe_k_minor", 5.5)), 0.0)
    fl_cv = max(float(fl.get("flood_valve_cv", 180.0)), 1.0)
    dr_cv = max(float(fl.get("drain_valve_cv", 140.0)), 1.0)
    eq_diam = max(float(fl.get("equalize_valve_diam_in", 2.0)), 0.1)
    eq_tol_pa = max(float(fl.get("equalize_tolerance_psi", 2.0)), 0.1) * PSI_TO_PASCAL
    k_water_pa = max(float(fl.get("water_bulk_modulus_kpsi", 319.1)), 10.0) * KPSI_TO_PA

    # --- Hydraulics (USCS) ---
    hyd_diam = max(float(hyd.get("main_pipe_diameter_in", 2.0)), 0.1)
    hyd_len_ft = max(float(hyd.get("main_pipe_length_ft", 45.93)), 0.5)
    hyd_rough_in = max(float(hyd.get("pipe_roughness_in", 0.00059)), 0.0)
    hyd_k = max(float(hyd.get("pipe_k_minor", 8.0)), 0.0)
    rho_oil_lb_ft3 = max(float(hyd.get("oil_density_lb_ft3", 54.31)), 10.0)
    mu_oil_lb_ft_s = max(float(hyd.get("oil_viscosity_lb_ft_s", 0.0215)), 1e-6)
    act_eff = max(min(float(hyd.get("actuator_efficiency", 0.90)), 1.0), 0.1)
    hpu_gpm = max(float(hyd.get("hpu_flow_gpm", raw.get("hpu_flow_gpm", 158.5))), 0.0)
    hpu_m3s = hpu_gpm * GPM_TO_M3S
    v_acc = max(float(hyd.get("accumulator_volume_ft3", 50.0)), 0.5) * FT3_TO_M3
    p_acc_pre = max(float(hyd.get("accumulator_precharge_psi", 2000.0)), 50.0) * PSI_TO_PASCAL
    p_acc_target = max(
        float(hyd.get("accumulator_target_pressure_psi", 3000.0)) * PSI_TO_PASCAL,
        p_acc_pre + 50.0 * PSI_TO_PASCAL,
    )
    p_acc_min = max(
        float(hyd.get("accumulator_min_pressure_psi", 2200.0)) * PSI_TO_PASCAL,
        p_acc_pre + 20.0 * PSI_TO_PASCAL,
    )
    acc_gamma = max(float(hyd.get("accumulator_gamma", 1.4)), 1.0)
    vol_breech = max(float(hyd.get("breech_actuator_vol_gal", 1.19)), 0.01) * GAL_TO_M3
    vol_lock = max(float(hyd.get("breech_lock_vol_gal", 0.48)), 0.01) * GAL_TO_M3
    vol_muzzle = max(float(hyd.get("muzzle_actuator_vol_gal", 2.11)), 0.01) * GAL_TO_M3
    vol_slide = max(float(hyd.get("slide_valve_actuator_vol_gal", 0.79)), 0.01) * GAL_TO_M3
    muzzle_open_mod = max(float(hyd.get("muzzle_open_time_modifier", 1.0)), 1e-3)
    muzzle_open_min_s = max(float(hyd.get("muzzle_open_min_time_s", 0.0)), 0.0)
    max_conc_hyd_loaders = max(1, int(hyd.get("max_concurrent_hyd_loaders", 1)))

    # --- Per-branch & per-tube pipe run lengths (feet) ---
    air_main_len_port_ft = max(float(runs.get("air_main_to_imp_port_ft", air_main_len_ft)), 0.2)
    air_main_len_stbd_ft = max(float(runs.get("air_main_to_imp_stbd_ft", air_main_len_ft)), 0.2)
    fl_hdr_len_ft = max(float(runs.get("flood_header_ft", fl_len_ft * 0.5)), 0.0)
    dr_hdr_len_ft = max(float(runs.get("drain_header_ft", fl_len_ft * 0.5)), 0.0)
    hyd_bank_console_len_ft = max(float(runs.get("hyd_bank_to_console_ft", hyd_len_ft * 0.6)), 0.0)
    hyd_console_bhd_len_ft = max(float(runs.get("hyd_console_to_bhd_ft", hyd_len_ft * 0.25)), 0.0)

    imp_pipe_len_by_tube: dict[int, float] = {}
    flood_len_by_tube: dict[int, float] = {}
    drain_len_by_tube: dict[int, float] = {}
    hyd_breech_len_by_tube: dict[int, float] = {}
    hyd_muzzle_len_by_tube: dict[int, float] = {}
    vent_len_by_tube: dict[int, float] = {}
    for tid in range(1, 5):
        imp_pipe_len_by_tube[tid] = max(float(runs.get(f"imp_to_tube_{tid}_ft", imp_pipe_len_ft)), 0.2)
        fl_br = max(float(runs.get(f"flood_branch_tube_{tid}_ft", fl_len_ft * 0.5)), 0.2)
        flood_len_by_tube[tid] = max(fl_hdr_len_ft + fl_br, 0.2)
        drain_len_by_tube[tid] = max(dr_hdr_len_ft + fl_br, 0.2)
        hb = max(float(runs.get(f"hyd_breech_tube_{tid}_ft", hyd_len_ft * 0.25)), 0.2)
        hm = max(float(runs.get(f"hyd_muzzle_tube_{tid}_ft", hyd_len_ft * 0.35)), 0.2)
        hyd_breech_len_by_tube[tid] = max(hyd_bank_console_len_ft + hb, 0.2)
        hyd_muzzle_len_by_tube[tid] = max(hyd_bank_console_len_ft + hyd_console_bhd_len_ft + hm, 0.2)
        vent_len_by_tube[tid] = max(float(runs.get(f"vent_tube_{tid}_ft", vent_len_ft)), 0.2)

    # --- Handling & Sequencing (USCS speeds converted to internal m/s for 3D geometry) ---
    t_unstrap = max(float(hand.get("stow_unstrap_time_s", 8.0)), 0.1)
    v_lat = max(float(hand.get("cradle_lateral_speed_ft_s", 0.82)), 0.05) * FT_TO_METER
    v_long = max(float(hand.get("longitudinal_transfer_speed_ft_s", 1.15)), 0.05) * FT_TO_METER
    v_ram_ext = max(float(hand.get("ram_extend_speed_ft_s", 1.31)), 0.05) * FT_TO_METER
    v_ram_ret = max(float(hand.get("ram_retract_speed_ft_s", 1.97)), 0.05) * FT_TO_METER
    t_inspect = max(float(hand.get("breech_inspection_time_s", 5.0)), 0.1)
    crew_teams_max = max(int(hand.get("crew_teams", 2)), 1)

    num_tubes = max(1, min(4, int(sys_cfg.get("num_tubes", 4))))
    salvo_rounds = max(1, min(36, int(sys_cfg.get("salvo_rounds", 8))))
    init_loaded = max(0, min(num_tubes, int(sys_cfg.get("tubes_initially_loaded", 4))))
    max_conc_prep = max(1, min(num_tubes, int(sys_cfg.get("max_concurrent_prep", 4))))
    inter_fire_delay = max(float(sys_cfg.get("salvo_inter_tube_delay_s", 2.0)), 0.0)
    dt = max(0.02, min(0.5, float(sys_cfg.get("sim_dt_s", 0.1))))
    firing_sequence = str(sys_cfg.get("firing_sequence", "alternating_upper_first"))
    round_allocation = str(sys_cfg.get("round_allocation", "balanced"))

    # --- Vessels ---
    air_bank = GasVessel(v_bank, p_bank_target_pa, t_amb_k, poly_n, tau_th)
    # Start target impulse tank lower on prep_tube so charging dynamics are clearly visible
    t_idx = max(1, min(num_tubes, int(target_tube)))
    target_is_port = (t_idx in (1, 3))
    imp_port_init = p_imp_target_pa * (0.72 if (scenario == "prep_tube" and target_is_port) else 0.92)
    imp_stbd_init = p_imp_target_pa * (0.72 if (scenario == "prep_tube" and not target_is_port) else 0.92)
    imp_port = GasVessel(v_imp, imp_port_init, t_amb_k, poly_n, tau_th)
    imp_stbd = GasVessel(v_imp, imp_stbd_init, t_amb_k, poly_n, tau_th)
    hyd_acc = BladderAccumulator(v_acc, p_acc_pre, p_acc_target, acc_gamma)

    # --- Geometry & Stows ---
    geom = build_room_kinematics_geometry()
    slots = geom["slots"]
    tube_geoms = geom["tubes"]
    stows_occupied = [True] * len(slots)

    # --- Initialize Tubes per Scenario ---
    tubes: list[TubeState] = []
    for tid in range(1, num_tubes + 1):
        tg = tube_geoms[tid]
        is_loaded = tid <= init_loaded
        tubes.append(
            TubeState(
                tube_id=tid,
                side=tg["side"],
                tier_z=tg["tier_z"],
                loaded=is_loaded,
                breech_frac=0.0 if is_loaded else 1.0,
                breech_locked=is_loaded,
                pressure_pa=p_cabin_pa,
            )
        )

    # Determine tube priority order based on firing_sequence
    seq_presets: dict[str, list[int]] = {
        "alternating_upper_first": [1, 2, 3, 4],
        "alternating_lower_first": [3, 4, 1, 2],
        "port_then_stbd": [1, 3, 2, 4],
        "stbd_then_port": [2, 4, 1, 3],
    }
    if firing_sequence == "fastest_pipe_first":
        firing_order = sorted(
            range(1, num_tubes + 1),
            key=lambda i: flood_len_by_tube[i] + imp_pipe_len_by_tube[i] + hyd_muzzle_len_by_tube[i],
        )
    else:
        firing_order = [i for i in seq_presets.get(firing_sequence, [1, 2, 3, 4]) if i <= num_tubes]
        for i in range(1, num_tubes + 1):
            if i not in firing_order:
                firing_order.append(i)
    order_rank = {tid: idx for idx, tid in enumerate(firing_order)}
    ordered_tubes = sorted(tubes, key=lambda x: order_rank[x.tube_id])

    # Configure initial tube states per scenario
    if scenario == "prep_tube":
        for tb in tubes:
            if tb.tube_id == t_idx:
                tb.loaded = True
                tb.breech_frac = 0.0
                tb.breech_locked = True
                tb.queued_rounds = 1  # will stop at READY_TO_FIRE
            else:
                tb.queued_rounds = 0
    elif scenario == "fire_tube":
        for tb in tubes:
            if tb.tube_id == t_idx:
                tb.loaded = True
                tb.breech_frac = 0.0
                tb.breech_locked = True
                tb.queued_rounds = 1
            else:
                tb.queued_rounds = 0
    elif scenario == "reload_tube":
        for tb in tubes:
            if tb.tube_id == t_idx:
                # Start right after firing: flooded at sea pressure, muzzle closed
                tb.loaded = False
                tb.fill_frac = 1.0
                tb.pressure_pa = p_sea_pa
                tb.breech_frac = 0.0
                tb.breech_locked = True
                tb.queued_rounds = 1
            else:
                tb.queued_rounds = 0
    else:
        # Full salvo round allocation across tubes
        alloc_order = sorted(ordered_tubes, key=lambda x: (0 if x.loaded else 1, order_rank[x.tube_id]))
        if round_allocation == "bias_fast_tubes" and salvo_rounds > init_loaded:
            # Fire all initially loaded tubes first, then assign extra reloads favoring shorter-branch tubes
            assigned = 0
            for tb in alloc_order:
                if tb.loaded and assigned < salvo_rounds:
                    tb.queued_rounds += 1
                    assigned += 1
            fast_tubes = sorted(
                ordered_tubes,
                key=lambda x: flood_len_by_tube[x.tube_id] + imp_pipe_len_by_tube[x.tube_id] + hyd_muzzle_len_by_tube[x.tube_id],
            )
            # Concentrate reload rounds on the top 2 fastest tubes when crew_teams <= 2 (reduces loader wait)
            reload_pool = fast_tubes[: max(1, min(len(fast_tubes), max(2, crew_teams_max)))]
            rem_idx = 0
            while assigned < salvo_rounds:
                reload_pool[rem_idx % len(reload_pool)].queued_rounds += 1
                assigned += 1
                rem_idx += 1
        else:
            for r_i in range(salvo_rounds):
                alloc_order[r_i % num_tubes].queued_rounds += 1

    # --- Helpers ---
    gantt: list[dict[str, Any]] = []
    launch_events: list[dict[str, Any]] = []
    telemetry: list[dict[str, float]] = []
    timeline: list[dict[str, Any]] = []

    def _set_phase(tb: TubeState, new_phase: str, now_t: float, duration: float = 0.0, hyd_vol: float = 0.0) -> None:
        if record_timeline and tb.phase != "IDLE" and now_t > tb.phase_start_t + 1e-6:
            gantt.append({
                "tube": f"Tube {tb.tube_id}",
                "phase": tb.phase,
                "start_s": round(tb.phase_start_t, 2),
                "end_s": round(now_t, 2),
                "duration_s": round(now_t - tb.phase_start_t, 2),
            })
        tb.phase = new_phase
        tb.phase_start_t = now_t
        tb.phase_progress = 0.0
        tb.phase_duration_est = max(duration, 1e-4)
        tb.hyd_vol_total_m3 = hyd_vol
        tb.hyd_vol_rem_m3 = hyd_vol

    def _hyd_actuation_flow_m3s(run_len_ft: float, *, is_muzzle: bool = False) -> float:
        # Series resistance: hydraulic supply line (Darcy-Weisbach + K_minor) + actuator servo-valve Cv
        dp_avail = max(0.0, (hyd_acc.pressure_pa - p_cabin_pa) * act_eff * 0.25)
        q_eff = solve_pressure_driven_flow_m3s(
            dp_avail,
            hyd_diam,
            run_len_ft,
            hyd_rough_in,
            hyd_k,
            rho_oil_lb_ft3,
            mu_oil_lb_ft_s,
            valve_cv=12.0,
            max_flow_m3s=0.015,
        )
        if is_muzzle:
            q_eff = q_eff / muzzle_open_mod
            if muzzle_open_min_s > 0.0:
                q_eff = min(q_eff, vol_muzzle / muzzle_open_min_s)
        return max(q_eff, 1e-6)

    # Pre-compute per-tube flood & drain pump operating flows (incorporating sea depth & individual pipe runs)
    q_flood_by_tube: dict[int, float] = {}
    q_drain_by_tube: dict[int, float] = {}
    for tid in range(1, 5):
        q_flood_by_tube[tid] = solve_pump_system_flow_m3s(
            flood_head_pa,
            flood_qmax_m3s,
            max(0.0, (p_sea_pa - p_cabin_pa) * 0.5),
            fl_diam,
            flood_len_by_tube[tid],
            fl_rough_in,
            fl_k,
            rho_w_lb_ft3,
            mu_w_lb_ft_s,
            valve_cv=fl_cv,
        )
        q_drain_by_tube[tid] = solve_pump_system_flow_m3s(
            drain_head_pa,
            drain_qmax_m3s,
            0.0,
            fl_diam,
            drain_len_by_tube[tid],
            fl_rough_in,
            fl_k,
            rho_w_lb_ft3,
            mu_w_lb_ft_s,
            valve_cv=dr_cv,
        )
    q_flood_avg = sum(q_flood_by_tube[i] for i in range(1, num_tubes + 1)) / num_tubes
    q_drain_avg = sum(q_drain_by_tube[i] for i in range(1, num_tubes + 1)) / num_tubes

    t = 0.0
    max_sim_time = 2400.0
    last_fire_t = -1e9
    active_crew = 0
    active_prep = 0
    active_hyd_loaders = 0
    min_air_bank_psi = air_bank.pressure_psi
    min_acc_psi = hyd_acc.pressure_psi
    min_imp_p_psi = imp_port.pressure_psi
    min_imp_s_psi = imp_stbd.pressure_psi
    max_eject_dp_seen = 0.0

    # Kick off reload_tube scenario immediately in post-fire VENT_DEPRESSURIZE
    if scenario == "reload_tube":
        tb0 = tubes[t_idx - 1]
        _set_phase(tb0, "VENT_DEPRESSURIZE", 0.0)

    def _snapshot(now_t: float, hyd_gpm: float, air_lb_s: float, flood_gpm: float) -> None:
        max_vel_ft_s = max((tb.weapon_vel_m_s / FT_TO_METER for tb in tubes), default=0.0)
        row: dict[str, float] = {
            "t": round(now_t, 2),
            "air_bank_psi": round(air_bank.pressure_psi, 1),
            "air_bank_temp_f": round(air_bank.temp_f, 1),
            "imp_p_psi": round(imp_port.pressure_psi, 1),
            "imp_s_psi": round(imp_stbd.pressure_psi, 1),
            "acc_psi": round(hyd_acc.pressure_psi, 1),
            "hyd_flow_gpm": round(hyd_gpm, 1),
            "air_flow_lb_s": round(air_lb_s, 3),
            "flood_flow_gpm": round(flood_gpm, 1),
            "weapon_vel_ft_s": round(max_vel_ft_s, 2),
        }
        for tb in tubes:
            row[f"tube_{tb.tube_id}_psi"] = round(tb.pressure_pa / PSI_TO_PASCAL, 1)
            row[f"tube_{tb.tube_id}_fill"] = round(tb.fill_frac, 3)
        telemetry.append(row)

        # Compact 3D animation keyframe
        moving_weapons: list[list[float]] = []
        tube_frames: list[dict[str, Any]] = []
        for tb in tubes:
            if tb.active_weapon_pose is not None:
                moving_weapons.append([round(v, 3) for v in tb.active_weapon_pose] + [tb.tube_id])
            for gw_idx, gw in enumerate(tb.gliding_weapons):
                moving_weapons.append([round(v, 3) for v in gw["pose"]] + [100 * tb.tube_id + gw_idx])
            tube_frames.append({
                "id": tb.tube_id,
                "phase": tb.phase,
                "breech": round(tb.breech_frac, 3),
                "muzzle": round(tb.muzzle_frac, 3),
                "fill": round(tb.fill_frac, 3),
                "loaded": tb.loaded,
                "psi": round(tb.pressure_pa / PSI_TO_PASCAL, 1),
            })

        stow_mask = 0
        for i, occ in enumerate(stows_occupied):
            if occ:
                stow_mask |= 1 << i

        timeline.append({
            "t": round(now_t, 2),
            "tubes": tube_frames,
            "pipes": {
                "hyd": round(min(1.0, hyd_gpm / max(hpu_gpm, 25.0)), 2),
                "air": round(min(1.0, air_lb_s / 26.0), 2),
                "flood": round(min(1.0, flood_gpm / max(flood_qmax_gpm, 100.0)), 2),
            },
            "tanks": {
                "imp_p": round(min(1.0, imp_port.pressure_pa / max(p_imp_target_pa, 1.0)), 3),
                "imp_s": round(min(1.0, imp_stbd.pressure_pa / max(p_imp_target_pa, 1.0)), 3),
                "air_bank": round(min(1.0, air_bank.pressure_pa / max(p_bank_target_pa, 1.0)), 3),
                "acc": round(min(1.0, hyd_acc.pressure_pa / max(p_acc_target, 1.0)), 3),
            },
            "stow_mask": stow_mask,
            "weapons": moving_weapons,
        })

    # Sample interval for telemetry/keyframes (keeps frames ~250–500 even on long salvos)
    sample_dt = 0.25 if scenario in ("prep_tube", "fire_tube") else 0.5
    next_sample_t = 0.0
    if record_timeline:
        _snapshot(0.0, 0.0, 0.0, 0.0)

    while t < max_sim_time:
        # Check completion condition
        if scenario == "prep_tube":
            tb_t = tubes[t_idx - 1]
            if tb_t.phase == "READY_TO_FIRE":
                _set_phase(tb_t, "IDLE", t)
                break
        elif scenario == "reload_tube":
            tb_t = tubes[t_idx - 1]
            if tb_t.loaded and tb_t.breech_locked and tb_t.phase == "IDLE":
                break
        else:
            all_done = all(
                tb.queued_rounds == 0 and tb.phase == "IDLE" and not tb.gliding_weapons
                for tb in tubes
            )
            if all_done:
                break

        hyd_draw_m3s = 0.0
        air_flow_total_kgs = 0.0
        flood_flow_total_m3s = 0.0

        # Track impulse tank mass deltas this step
        dm_bank = 0.0
        dm_imp_p = 0.0
        dm_imp_s = 0.0

        # Continuous background HP air compressor recharge
        if air_bank.pressure_pa < p_bank_target_pa:
            dm_bank += comp_mdot_max * dt
            air_flow_total_kgs += comp_mdot_max

        # Continuous background HPU accumulator recharge
        if hyd_acc.pressure_pa < p_acc_target:
            hyd_acc.add_oil(hpu_m3s * dt)

        # Continuous background impulse tank recharge from air bank when not actively firing
        port_firing = any(tb.side > 0 and tb.phase == "FIRE" for tb in tubes)
        stbd_firing = any(tb.side < 0 and tb.phase == "FIRE" for tb in tubes)
        for is_port, imp_tank, is_firing, side_air_len_ft in (
            (True, imp_port, port_firing, air_main_len_port_ft),
            (False, imp_stbd, stbd_firing, air_main_len_stbd_ft),
        ):
            if (
                not is_firing
                and imp_tank.pressure_pa < p_imp_target_pa * 0.995
                and air_bank.pressure_pa > max(imp_tank.pressure_pa + 10_000.0, p_bank_min_pa * 0.6)
            ):
                mdot_chg, _ = compressible_orifice_mass_flow(
                    air_bank.pressure_pa,
                    air_bank.temp_k,
                    imp_tank.pressure_pa,
                    air_chg_diam,
                    cd=air_cd,
                    pipe_diam_in=air_main_diam,
                    pipe_length_ft=side_air_len_ft,
                    roughness_in=air_rough_in,
                    k_minor=air_k_minor,
                    gamma=air_gamma,
                )
                # Cap mass added so we don't overshoot target pressure in one dt
                m_target = (p_imp_target_pa * imp_tank.volume_m3) / (R_AIR * imp_tank.temp_k)
                dm = min(mdot_chg * dt, max(0.0, m_target - imp_tank.mass_kg))
                dm_bank -= dm
                if is_port:
                    dm_imp_p += dm
                else:
                    dm_imp_s += dm
                air_flow_total_kgs += dm / dt

        def _start_hyd_transfer(tb_in: TubeState, tg_in: dict[str, Any]) -> None:
            sx, sy, _sz, _syaw = tb_in.slot_start_pose  # type: ignore[misc]
            lane_y = tg_in["breech_y"] + (sx - tg_in["breech_x"]) * math.tan(math.radians(tg_in["yaw_deg"]))
            lat_dist = abs(sy - lane_y)
            if lat_dist > 0.08:
                _set_phase(tb_in, "TRANSFER_LATERAL", t, duration=lat_dist / v_lat)
            else:
                long_dist = math.hypot(tg_in["tray_cx"] - sx, tg_in["tray_cy"] - sy)
                _set_phase(tb_in, "TRANSFER_LONGITUDINAL", t, duration=max(0.5, long_dist / v_long))

        # Step each tube state machine in firing_order priority
        for tb in ordered_tubes:
            tg = tube_geoms[tb.tube_id]
            imp_tank = imp_port if tb.side > 0 else imp_stbd
            tb_breech_len = hyd_breech_len_by_tube[tb.tube_id]
            tb_muzzle_len = hyd_muzzle_len_by_tube[tb.tube_id]
            tb_flood_len = flood_len_by_tube[tb.tube_id]
            tb_imp_len = imp_pipe_len_by_tube[tb.tube_id]
            tb_vent_len = vent_len_by_tube[tb.tube_id]

            # Advance any gliding exited weapons out into open water (for 3D animation)
            next_gliding = []
            for gw in tb.gliding_weapons:
                gw["t_rem"] -= dt
                if gw["t_rem"] > 0:
                    gw["pose"][0] += gw["vx"] * dt
                    gw["pose"][1] += gw["vy"] * dt
                    next_gliding.append(gw)
            tb.gliding_weapons = next_gliding

            if tb.phase == "IDLE":
                if tb.queued_rounds > 0:
                    if tb.loaded:
                        if not tb.breech_locked:
                            _set_phase(tb, "CLOSE_BREECH", t, hyd_vol=vol_breech)
                        elif active_prep < max_conc_prep:
                            tb.holding_prep = True
                            active_prep += 1
                            _set_phase(tb, "FLOOD", t)
                    else:
                        # Need to reload from stows
                        if tb.fill_frac > 0.01 or tb.pressure_pa > p_cabin_pa + eq_tol_pa:
                            _set_phase(tb, "VENT_DEPRESSURIZE", t)
                        elif tb.breech_frac < 0.99:
                            _set_phase(tb, "OPEN_BREECH", t, hyd_vol=vol_breech)
                        elif active_crew < crew_teams_max:
                            slot_idx = _select_next_stow_slot(tb.tube_id, tg, slots, stows_occupied)
                            if slot_idx is not None:
                                stows_occupied[slot_idx] = False
                                sl = slots[slot_idx]
                                tb.assigned_slot = slot_idx
                                tb.slot_start_pose = (sl["cx"], sl["cy"], sl["cz"], sl["yaw_deg"])
                                tb.active_weapon_pose = [sl["cx"], sl["cy"], sl["cz"], sl["yaw_deg"]]
                                tb.holding_crew = True
                                active_crew += 1
                                _set_phase(tb, "UNSTRAP", t, duration=t_unstrap)
                            else:
                                # Magazine exhausted
                                tb.queued_rounds = 0

            # --- Reload Phases ---
            elif tb.phase == "UNSTRAP":
                tb.phase_progress += dt / tb.phase_duration_est
                if tb.phase_progress >= 1.0:
                    if active_hyd_loaders < max_conc_hyd_loaders:
                        tb.holding_hyd_loader = True
                        active_hyd_loaders += 1
                        _start_hyd_transfer(tb, tg)
                    else:
                        _set_phase(tb, "WAIT_HYD_LOADER", t)

            elif tb.phase == "WAIT_HYD_LOADER":
                tb.hyd_wait_s += dt
                if active_hyd_loaders < max_conc_hyd_loaders:
                    tb.holding_hyd_loader = True
                    active_hyd_loaders += 1
                    _start_hyd_transfer(tb, tg)

            elif tb.phase == "TRANSFER_LATERAL":
                tb.phase_progress = min(1.0, tb.phase_progress + dt / tb.phase_duration_est)
                sx, sy, sz, syaw = tb.slot_start_pose  # type: ignore[misc]
                lane_y = tg["breech_y"] + (sx - tg["breech_x"]) * math.tan(math.radians(tg["yaw_deg"]))
                f = tb.phase_progress
                cur_y = sy + (lane_y - sy) * f
                cur_z = sz + (tg["tier_z"] - sz) * f
                cur_yaw = syaw + (tg["yaw_deg"] - syaw) * f
                tb.active_weapon_pose = [sx, cur_y, cur_z, cur_yaw]
                if tb.phase_progress >= 1.0:
                    tb.slot_start_pose = (sx, lane_y, tg["tier_z"], tg["yaw_deg"])
                    long_dist = math.hypot(tg["tray_cx"] - sx, tg["tray_cy"] - lane_y)
                    _set_phase(tb, "TRANSFER_LONGITUDINAL", t, duration=max(0.5, long_dist / v_long))

            elif tb.phase == "TRANSFER_LONGITUDINAL":
                tb.phase_progress = min(1.0, tb.phase_progress + dt / tb.phase_duration_est)
                sx, sy, sz, syaw = tb.slot_start_pose  # type: ignore[misc]
                f = tb.phase_progress
                tb.active_weapon_pose = [
                    sx + (tg["tray_cx"] - sx) * f,
                    sy + (tg["tray_cy"] - sy) * f,
                    sz + (tg["tier_z"] - sz) * f,
                    tg["yaw_deg"],
                ]
                if tb.phase_progress >= 1.0:
                    ram_dist = math.hypot(tg["seated_cx"] - tg["tray_cx"], tg["seated_cy"] - tg["tray_cy"])
                    _set_phase(tb, "RAM_IN", t, duration=max(1.0, ram_dist / v_ram_ext))

            elif tb.phase == "RAM_IN":
                tb.phase_progress = min(1.0, tb.phase_progress + dt / tb.phase_duration_est)
                f = tb.phase_progress
                tb.active_weapon_pose = [
                    tg["tray_cx"] + (tg["seated_cx"] - tg["tray_cx"]) * f,
                    tg["tray_cy"] + (tg["seated_cy"] - tg["tray_cy"]) * f,
                    tg["tier_z"],
                    tg["yaw_deg"],
                ]
                if tb.phase_progress >= 1.0:
                    tb.loaded = True
                    tb.active_weapon_pose = None
                    _set_phase(tb, "RAM_RETRACT", t, duration=max(1.0, tube_len_m / v_ram_ret))

            elif tb.phase == "RAM_RETRACT":
                tb.phase_progress += dt / tb.phase_duration_est
                if tb.phase_progress >= 1.0:
                    if tb.holding_hyd_loader:
                        tb.holding_hyd_loader = False
                        active_hyd_loaders = max(0, active_hyd_loaders - 1)
                    _set_phase(tb, "INSPECT", t, duration=t_inspect)

            elif tb.phase == "INSPECT":
                tb.phase_progress += dt / tb.phase_duration_est
                if tb.phase_progress >= 1.0:
                    if tb.holding_crew:
                        tb.holding_crew = False
                        active_crew = max(0, active_crew - 1)
                    _set_phase(tb, "CLOSE_BREECH", t, hyd_vol=vol_breech)

            elif tb.phase == "CLOSE_BREECH":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_breech_len)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    tb.breech_frac = max(0.0, tb.hyd_vol_rem_m3 / max(tb.hyd_vol_total_m3, 1e-6))
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.breech_frac = 0.0
                        _set_phase(tb, "LOCK_BREECH", t, hyd_vol=vol_lock)

            elif tb.phase == "LOCK_BREECH":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_breech_len)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.breech_locked = True
                        if scenario == "reload_tube":
                            tb.queued_rounds = 0
                            _set_phase(tb, "IDLE", t)
                        else:
                            _set_phase(tb, "IDLE", t)

            # --- Prep Phases ---
            elif tb.phase == "FLOOD":
                q_fl_tb = q_flood_by_tube[tb.tube_id]
                dv = q_fl_tb * dt
                flood_flow_total_m3s += q_fl_tb
                tb.fill_frac = min(1.0, tb.fill_frac + dv / v_flood_loaded)
                if tb.fill_frac >= 1.0:
                    _set_phase(tb, "EQUALIZE", t)

            elif tb.phase == "EQUALIZE":
                dp = p_sea_pa - tb.pressure_pa
                if abs(dp) <= eq_tol_pa:
                    tb.pressure_pa = p_sea_pa
                    _set_phase(tb, "CHARGE_IMPULSE", t)
                else:
                    q_eq = solve_pressure_driven_flow_m3s(
                        abs(dp), eq_diam, tb_flood_len * 0.4, fl_rough_in, 3.0, rho_w_lb_ft3, mu_w_lb_ft_s, max_flow_m3s=0.1
                    )
                    flood_flow_total_m3s += q_eq
                    # Effective compressibility of water + small residual gas pocket (2% ullage)
                    c_eff = (v_flood_loaded / k_water_pa) + (0.02 * v_ullage) / max(tb.pressure_pa, p_cabin_pa)
                    dp_step = (q_eq * dt) / max(c_eff, 1e-10)
                    tb.pressure_pa = min(p_sea_pa, tb.pressure_pa + dp_step)

            elif tb.phase == "CHARGE_IMPULSE":
                # Ready once impulse tank reaches >= 96% of target OR equilibrates with bank above minimum firing pressure
                min_launch_p = max(p_sea_pa + 100.0 * PSI_TO_PASCAL, p_imp_target_pa * 0.5)
                equilibrated = (
                    imp_tank.pressure_pa >= min_launch_p
                    and air_bank.pressure_pa <= imp_tank.pressure_pa + 15_000.0
                    and comp_mdot_max <= 0.05
                )
                if imp_tank.pressure_pa >= p_imp_target_pa * 0.96 or equilibrated:
                    _set_phase(tb, "OPEN_MUZZLE", t, hyd_vol=vol_muzzle)

            elif tb.phase == "OPEN_MUZZLE":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_muzzle_len, is_muzzle=True)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    tb.muzzle_frac = min(1.0, 1.0 - tb.hyd_vol_rem_m3 / max(tb.hyd_vol_total_m3, 1e-6))
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.muzzle_frac = 1.0
                        _set_phase(tb, "OPERATE_SLIDE", t, hyd_vol=vol_slide)

            elif tb.phase == "OPERATE_SLIDE":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_muzzle_len)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.slide_operated = True
                        if tb.holding_prep:
                            tb.holding_prep = False
                            active_prep = max(0, active_prep - 1)
                        _set_phase(tb, "READY_TO_FIRE", t)

            elif tb.phase == "READY_TO_FIRE":
                if scenario == "prep_tube":
                    pass  # stop condition handles exit
                elif t - last_fire_t >= inter_fire_delay:
                    last_fire_t = t
                    tb.weapon_disp_m = 0.0
                    tb.weapon_vel_m_s = 0.0
                    tb.peak_g = 0.0
                    tb.peak_dp_psi = 0.0
                    tb.fire_valve_t = 0.0
                    tb.active_weapon_pose = [tg["seated_cx"], tg["seated_cy"], tg["tier_z"], tg["yaw_deg"]]
                    _set_phase(tb, "FIRE", t)

            # --- Water-Ram / ATP Ejection Kinematics ---
            elif tb.phase == "FIRE":
                tb.fire_valve_t += dt
                valve_open_frac = min(1.0, tb.fire_valve_t / poppet_open_s)
                eff_diam = fire_valve_diam * math.sqrt(max(valve_open_frac, 1e-3))
                mdot_air, _ = compressible_orifice_mass_flow(
                    imp_tank.pressure_pa,
                    imp_tank.temp_k,
                    p_sea_pa,
                    eff_diam,
                    cd=fire_valve_cd,
                    pipe_diam_in=imp_pipe_diam,
                    pipe_length_ft=tb_imp_len,
                    roughness_in=air_rough_in,
                    k_minor=imp_pipe_k,
                    gamma=air_gamma,
                )
                dm = mdot_air * dt
                if tb.side > 0:
                    dm_imp_p -= dm
                else:
                    dm_imp_s -= dm
                air_flow_total_kgs += mdot_air

                # Isentropic turbine work converted to water-ram slug power
                pr_ratio = max(1e-4, min(1.0, p_sea_pa / max(imp_tank.pressure_pa, 1.0)))
                w_dot_atp = eta_atp * mdot_air * cp_air * imp_tank.temp_k * (
                    1.0 - pr_ratio ** ((air_gamma - 1.0) / air_gamma)
                )
                # Slug flow = weapon displacement flow + annular bypass leakage
                q_w = max(w_area * tb.weapon_vel_m_s, 0.05)
                q_bypass = ann_leak_cd * annular_area * math.sqrt(
                    2.0 * max(max_eject_dp_pa * 0.5, 1000.0) / rho_w
                )
                q_slug = q_w + q_bypass
                dp_duct = darcy_weisbach_drop_pa(
                    q_slug, slug_diam, slug_len_ft, fl_rough_in, slug_k, rho_w_lb_ft3, mu_w_lb_ft_s
                )
                dp_eject = max(0.0, min(max_eject_dp_pa, (w_dot_atp / max(q_slug, 1e-4)) - dp_duct))
                dp_eject_psi = dp_eject / PSI_TO_PASCAL
                tb.peak_dp_psi = max(tb.peak_dp_psi, dp_eject_psi)
                max_eject_dp_seen = max(max_eject_dp_seen, dp_eject_psi)
                tb.pressure_pa = p_sea_pa + dp_eject

                # Weapon longitudinal acceleration (Newton's 2nd law)
                f_drive = dp_eject * w_area
                f_drag = 0.5 * rho_w * w_cd * w_area * tb.weapon_vel_m_s ** 2
                f_fric = w_mu_g * submerged_weight_n
                accel = max(0.0, (f_drive - f_drag - f_fric) / m_eff)
                tb.peak_g = max(tb.peak_g, accel / g)
                tb.weapon_vel_m_s += accel * dt
                tb.weapon_disp_m += tb.weapon_vel_m_s * dt

                tb.active_weapon_pose = [
                    tg["seated_cx"] + tb.weapon_disp_m * tg["ax_x"],
                    tg["seated_cy"] + tb.weapon_disp_m * tg["ax_y"],
                    tg["tier_z"],
                    tg["yaw_deg"],
                ]

                if tb.weapon_disp_m >= tube_len_m:
                    # Weapon exited muzzle! Hand off to short glide animation out into open water
                    tb.gliding_weapons.append({
                        "pose": list(tb.active_weapon_pose),
                        "vx": tb.weapon_vel_m_s * tg["ax_x"],
                        "vy": tb.weapon_vel_m_s * tg["ax_y"],
                        "t_rem": 0.9,
                    })
                    tb.active_weapon_pose = None
                    tb.loaded = False
                    tb.slide_operated = False
                    tb.queued_rounds = max(0, tb.queued_rounds - 1)
                    tb.rounds_fired += 1
                    tb.pressure_pa = p_sea_pa
                    tb.fill_frac = 1.0  # Tube remains flooded with seawater after water-ram launch
                    launch_events.append({
                        "tube": tb.tube_id,
                        "fire_time_s": round(t, 2),
                        "exit_velocity_ft_s": round(tb.weapon_vel_m_s / FT_TO_METER, 2),
                        "peak_g": round(tb.peak_g, 2),
                        "peak_dp_psi": round(tb.peak_dp_psi, 1),
                    })
                    tb.weapon_vel_m_s = 0.0
                    _set_phase(tb, "CLOSE_MUZZLE", t, hyd_vol=vol_muzzle)

            # --- Post-Fire Recovery Phases ---
            elif tb.phase == "CLOSE_MUZZLE":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_muzzle_len, is_muzzle=True)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    tb.muzzle_frac = max(0.0, tb.hyd_vol_rem_m3 / max(tb.hyd_vol_total_m3, 1e-6))
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.muzzle_frac = 0.0
                        _set_phase(tb, "VENT_DEPRESSURIZE", t)

            elif tb.phase == "VENT_DEPRESSURIZE":
                dp_v = tb.pressure_pa - p_cabin_pa
                if dp_v <= eq_tol_pa:
                    tb.pressure_pa = p_cabin_pa
                    _set_phase(tb, "DRAIN", t)
                else:
                    # Bleed residual compressed water/ullage pressure via vent line
                    mdot_v, _ = compressible_orifice_mass_flow(
                        tb.pressure_pa,
                        t_amb_k,
                        p_cabin_pa,
                        vent_diam,
                        cd=air_cd,
                        pipe_diam_in=vent_diam,
                        pipe_length_ft=tb_vent_len,
                        roughness_in=air_rough_in,
                        k_minor=3.5,
                        gamma=air_gamma,
                    )
                    air_flow_total_kgs += mdot_v
                    # Equivalent mass of pressurized ullage + water elasticity
                    dp_drop = (mdot_v * R_AIR * t_amb_k / max(v_ullage * 0.4, 0.02)) * dt
                    tb.pressure_pa = max(p_cabin_pa, tb.pressure_pa - dp_drop)

            elif tb.phase == "DRAIN":
                q_dr_tb = q_drain_by_tube[tb.tube_id]
                dv = q_dr_tb * dt
                flood_flow_total_m3s += q_dr_tb
                tb.fill_frac = max(0.0, tb.fill_frac - dv / v_tube_empty)
                if tb.fill_frac <= 1e-6:
                    tb.fill_frac = 0.0
                    _set_phase(tb, "UNLOCK_BREECH", t, hyd_vol=vol_lock)

            elif tb.phase == "UNLOCK_BREECH":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_breech_len)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.breech_locked = False
                        _set_phase(tb, "OPEN_BREECH", t, hyd_vol=vol_breech)

            elif tb.phase == "OPEN_BREECH":
                if hyd_acc.pressure_pa >= p_acc_min:
                    q_h = _hyd_actuation_flow_m3s(tb_breech_len)
                    dv = min(q_h * dt, tb.hyd_vol_rem_m3)
                    hyd_acc.add_oil(-dv)
                    hyd_draw_m3s += dv / dt
                    tb.hyd_vol_rem_m3 -= dv
                    tb.breech_frac = min(1.0, 1.0 - tb.hyd_vol_rem_m3 / max(tb.hyd_vol_total_m3, 1e-6))
                    if tb.hyd_vol_rem_m3 <= 1e-7:
                        tb.breech_frac = 1.0
                        _set_phase(tb, "IDLE", t)

        # Update gas vessels
        air_bank.step(dm_bank, dt)
        imp_port.step(dm_imp_p, dt)
        imp_stbd.step(dm_imp_s, dt)

        min_air_bank_psi = min(min_air_bank_psi, air_bank.pressure_psi)
        min_acc_psi = min(min_acc_psi, hyd_acc.pressure_psi)
        min_imp_p_psi = min(min_imp_p_psi, imp_port.pressure_psi)
        min_imp_s_psi = min(min_imp_s_psi, imp_stbd.pressure_psi)

        t += dt
        if record_timeline and t >= next_sample_t - 1e-6:
            _snapshot(
                t,
                hyd_draw_m3s / GPM_TO_M3S,
                air_flow_total_kgs / LB_TO_KG,
                flood_flow_total_m3s / GPM_TO_M3S,
            )
            next_sample_t += sample_dt

    # Always capture final frame
    if record_timeline:
        _snapshot(t, 0.0, 0.0, 0.0)

    # Decimate timeline to <= 450 frames if very long while preserving firing/moving frames & endpoints
    if record_timeline and len(timeline) > 450:
        stride = max(2, len(timeline) // 400)
        compact: list[dict[str, Any]] = []
        for idx_f, fr in enumerate(timeline):
            is_key = (
                idx_f == 0
                or idx_f == len(timeline) - 1
                or (idx_f % stride == 0)
                or any(tb["phase"] == "FIRE" for tb in fr["tubes"])
            )
            if is_key:
                compact.append(fr)
        timeline = compact

    rounds_fired = len(launch_events)
    last_fire_time_s = max((ev["fire_time_s"] for ev in launch_events), default=0.0)
    avg_exit_v_ft_s = (
        sum(ev["exit_velocity_ft_s"] for ev in launch_events) / rounds_fired
        if rounds_fired
        else 0.0
    )
    peak_g = max((ev["peak_g"] for ev in launch_events), default=0.0)
    fire_rate_rpm = (rounds_fired / (t / 60.0)) if t > 0 and rounds_fired > 0 else 0.0
    hyd_loader_wait_s = sum(tb.hyd_wait_s for tb in tubes)
    air_min_limit_psi = p_bank_min_pa / PSI_TO_PASCAL
    acc_min_limit_psi = p_acc_min / PSI_TO_PASCAL
    imp_min_limit_psi = max((p_sea_pa / PSI_TO_PASCAL) + 100.0, (p_imp_target_pa / PSI_TO_PASCAL) * 0.70)
    pressure_margins_ok = (
        min_air_bank_psi >= air_min_limit_psi
        and min_acc_psi >= acc_min_limit_psi
        and min_imp_p_psi >= imp_min_limit_psi
        and min_imp_s_psi >= imp_min_limit_psi
    )

    summary = {
        "scenario": scenario,
        "total_time_s": round(t, 2),
        "last_fire_time_s": round(last_fire_time_s, 2),
        "rounds_fired": rounds_fired,
        "avg_fire_rate_rpm": round(fire_rate_rpm, 2),
        "avg_exit_velocity_ft_s": round(avg_exit_v_ft_s, 2),
        "peak_g": round(peak_g, 2),
        "max_ejection_dp_psi": round(max_eject_dp_seen, 1),
        "min_air_bank_psi": round(min_air_bank_psi, 1),
        "final_air_bank_psi": round(air_bank.pressure_psi, 1),
        "min_imp_p_psi": round(min_imp_p_psi, 1),
        "min_imp_s_psi": round(min_imp_s_psi, 1),
        "min_acc_psi": round(min_acc_psi, 1),
        "air_bank_min_limit_psi": round(air_min_limit_psi, 1),
        "acc_min_limit_psi": round(acc_min_limit_psi, 1),
        "imp_min_limit_psi": round(imp_min_limit_psi, 1),
        "pressure_margins_ok": pressure_margins_ok,
        "hyd_loader_wait_s": round(hyd_loader_wait_s, 2),
        "flood_flow_gpm": round(q_flood_avg / GPM_TO_M3S, 1),
        "drain_flow_gpm": round(q_drain_avg / GPM_TO_M3S, 1),
        "tube_flood_gpm": {i: round(q_flood_by_tube[i] / GPM_TO_M3S, 1) for i in range(1, num_tubes + 1)},
        "ambient_sea_psi": round(p_sea_pa / PSI_TO_PASCAL, 1),
        "stows_remaining": sum(1 for occ in stows_occupied if occ),
        "firing_sequence": firing_sequence,
        "round_allocation": round_allocation,
        "launch_events": launch_events,
    }

    return {
        "geom_version": GEOM_VERSION,
        "summary": summary,
        "telemetry": telemetry,
        "gantt": gantt,
        "timeline": timeline,
    }
