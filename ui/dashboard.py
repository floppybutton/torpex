#!/usr/bin/env python
"""Streamlit engineering dashboard for the Torpex torpedo launch simulator.

Features
--------
* Interactive animated 3D torpedo room viewer (Orbit, Flythrough, Avatar, and
  60 FPS macro playback) in the upper main frame.
* Real-time ECharts engineering telemetry (pressures, temperatures, tube water
  fill, and salvo/reload Gantt timeline with hydraulic loader serialization).
* Engineering optimization suite:
  - Optimize Salvo Sequence (most efficient salvo under current hardware)
  - Optimize Physical Conditions (optimal pipe diameters, pressures, and pump
    capacities given the current pipe run lengths and engineering bounds)
* Tabbed, unbounded engineering parameter editor in the bottom third of the
  main frame exposing every physical, per-branch pipe run, muzzle valve timing,
  thermodynamic, hydraulic, ATP, and handling constraint in ``config/manifest.yaml``.
"""

from __future__ import annotations

import copy
import importlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st
import yaml

import config.config_manager as _cfg_mod
import core.components as _comp_mod
import core.physics as _phys_mod
import sim.transient as _trans_mod
import sim.optimizer as _opt_mod
import sim.engine as _eng_mod

# Reload stale cached modules in dependency order if Streamlit hot-reloaded
# dashboard.py inside an already-running process.
if not hasattr(_phys_mod, "f_to_k"):
    importlib.reload(_phys_mod)
if not hasattr(_comp_mod, "GasVessel") or not hasattr(_comp_mod.GasVessel, "temp_f"):
    importlib.reload(_comp_mod)
if not hasattr(_cfg_mod, "Environment") or "water_density_lb_ft3" not in getattr(_cfg_mod.Environment, "__annotations__", {}):
    importlib.reload(_cfg_mod)
if getattr(_trans_mod, "GEOM_VERSION", 0) != 3 or "record_timeline" not in _trans_mod.run_transient_simulation.__code__.co_varnames:
    importlib.reload(_trans_mod)
    importlib.reload(_opt_mod)
    importlib.reload(_eng_mod)
if not hasattr(_opt_mod, "optimize_physical_conditions") or any(
    b.get("unit") == "L/min" for b in getattr(_opt_mod, "DEFAULT_PHYSICAL_BOUNDS", [])
):
    importlib.reload(_opt_mod)
if "flow_gpm" not in _eng_mod.run.__code__.co_varnames:
    importlib.reload(_eng_mod)

import ui.torpedo_viewer as _viewer_mod

if getattr(_viewer_mod, "VIEWER_REV", 0) != 8 or getattr(_viewer_mod, "GEOM_VERSION", 0) != 3 or not hasattr(_viewer_mod, "_trigger_macro_sim"):
    importlib.reload(_viewer_mod)

from config.config_manager import ConfigManager
from sim.engine import calculate_launch_time, calculate_salvo_time, run
from sim.optimizer import (
    DEFAULT_PHYSICAL_BOUNDS,
    FIRING_SEQUENCES,
    ROUND_ALLOCATIONS,
    optimize_physical_conditions,
    optimize_salvo_sequence,
)
from sim.transient import run_transient_simulation
from ui.torpedo_viewer import render_viewer

DIAGRAM_URL = (
    "https://upload.wikimedia.org/wikipedia/commons/1/1d/Submarine_torpedo_room.svg"
)

# Canonical default engineering manifest (100% US Customary System Units) used by "Reset Defaults"
DEFAULT_MANIFEST: dict[str, Any] = {
    "environment": {
        "sea_depth_ft": 150.0,
        "water_density_lb_ft3": 63.99,
        "water_viscosity_lb_ft_s": 0.000726,
        "water_temp_f": 53.6,
        "gravity_ft_s2": 32.174,
        "atmospheric_pressure_psi": 14.7,
        "cabin_pressure_psi": 14.7,
        "ambient_air_temp_f": 71.6,
    },
    "weapon": {
        "diameter_in": 21.0,
        "length_ft": 12.0,
        "mass_lb": 2000.0,
        "drag_coeff": 0.28,
        "added_mass_coeff": 0.12,
        "guide_friction_coeff": 0.06,
    },
    "tube": {
        "inner_diameter_in": 22.0,
        "length_ft": 13.5,
        "ullage_volume_ft3": 4.0,
    },
    "system": {
        "num_tubes": 4,
        "storage_capacity": 36,
        "salvo_rounds": 8,
        "tubes_initially_loaded": 4,
        "max_concurrent_prep": 4,
        "salvo_inter_tube_delay_s": 2.0,
        "reload_time_per_tube_s": 5.0,
        "sim_dt_s": 0.1,
        "firing_sequence": "alternating_upper_first",
        "round_allocation": "balanced",
    },
    "hydraulics": {
        "operating_pressure_psi": 3000.0,
        "main_pipe_diameter_in": 2.0,
        "main_pipe_length_ft": 45.93,
        "pipe_roughness_in": 0.00059,
        "pipe_k_minor": 8.0,
        "oil_density_lb_ft3": 54.31,
        "oil_viscosity_lb_ft_s": 0.0215,
        "actuator_efficiency": 0.9,
        "hpu_flow_gpm": 158.5,
        "accumulator_volume_ft3": 50.0,
        "accumulator_precharge_psi": 2000.0,
        "accumulator_target_pressure_psi": 3000.0,
        "accumulator_min_pressure_psi": 2200.0,
        "accumulator_gamma": 1.4,
        "breech_actuator_vol_gal": 1.19,
        "breech_lock_vol_gal": 0.48,
        "muzzle_actuator_vol_gal": 2.11,
        "slide_valve_actuator_vol_gal": 0.79,
        "muzzle_open_time_modifier": 1.0,
        "muzzle_open_min_time_s": 0.0,
        "max_concurrent_hyd_loaders": 1,
    },
    "pump_flow_gpm": 158.5,
    "hpu_flow_gpm": 158.5,
    "source_pressure_psi": 4500.0,
    "pneumatics": {
        "impulse_tank_volume_ft3": 176.6,
        "impulse_pressure_psi": 1200.0,
        "air_bank_volume_ft3": 450.0,
        "air_bank_target_pressure_psi": 4500.0,
        "air_bank_min_pressure_psi": 1800.0,
        "compressor_flow_scfm": 84.76,
        "compressor_efficiency": 0.78,
        "air_gamma": 1.4,
        "polytropic_n": 1.25,
        "thermal_tau_s": 90.0,
        "air_viscosity_lb_ft_s": 1.22e-05,
        "air_main_pipe_length_ft": 37.73,
        "air_main_pipe_diam_in": 1.5,
        "air_pipe_roughness_in": 0.00177,
        "air_pipe_k_minor": 6.5,
        "air_charge_valve_diam_in": 1.0,
        "air_valve_cd": 0.65,
        "flush_valve_diameter_in": 4.0,
        "firing_valve_cd": 0.72,
        "impulse_pipe_length_ft": 12.47,
        "impulse_pipe_diam_in": 4.0,
        "impulse_pipe_k_minor": 4.2,
        "vent_valve_diam_in": 1.5,
        "vent_pipe_length_ft": 8.2,
    },
    "atp": {
        "turbine_efficiency": 0.62,
        "slug_pipe_length_ft": 7.22,
        "slug_pipe_diam_in": 12.0,
        "slug_k_minor": 2.8,
        "annular_leak_cd": 0.6,
        "max_ejection_pressure_psi": 85.0,
        "firing_valve_open_time_s": 0.18,
    },
    "flood_drain": {
        "flood_pump_head_psi": 120.0,
        "flood_pump_max_flow_gpm": 924.6,
        "drain_pump_head_psi": 95.0,
        "drain_pump_max_flow_gpm": 739.7,
        "flood_pipe_length_ft": 21.33,
        "flood_pipe_diam_in": 4.0,
        "flood_pipe_roughness_in": 0.00177,
        "flood_pipe_k_minor": 5.5,
        "flood_valve_cv": 180.0,
        "drain_valve_cv": 140.0,
        "equalize_valve_diam_in": 2.0,
        "equalize_tolerance_psi": 2.0,
        "water_bulk_modulus_kpsi": 319.1,
    },
    "handling": {
        "stow_unstrap_time_s": 8.0,
        "cradle_lateral_speed_ft_s": 0.82,
        "longitudinal_transfer_speed_ft_s": 1.15,
        "ram_extend_speed_ft_s": 1.31,
        "ram_retract_speed_ft_s": 1.97,
        "breech_inspection_time_s": 5.0,
        "crew_teams": 2,
    },
    "pipe_runs": {
        "air_main_to_imp_port_ft": 38.71,
        "air_main_to_imp_stbd_ft": 38.71,
        "imp_to_tube_1_ft": 15.75,
        "imp_to_tube_2_ft": 15.75,
        "imp_to_tube_3_ft": 9.51,
        "imp_to_tube_4_ft": 9.51,
        "flood_header_ft": 14.76,
        "drain_header_ft": 17.06,
        "flood_branch_tube_1_ft": 16.73,
        "flood_branch_tube_2_ft": 16.73,
        "flood_branch_tube_3_ft": 9.84,
        "flood_branch_tube_4_ft": 9.84,
        "hyd_bank_to_console_ft": 34.12,
        "hyd_console_to_bhd_ft": 13.78,
        "hyd_breech_tube_1_ft": 17.72,
        "hyd_breech_tube_2_ft": 17.72,
        "hyd_breech_tube_3_ft": 11.15,
        "hyd_breech_tube_4_ft": 11.15,
        "hyd_muzzle_tube_1_ft": 22.31,
        "hyd_muzzle_tube_2_ft": 22.31,
        "hyd_muzzle_tube_3_ft": 13.45,
        "hyd_muzzle_tube_4_ft": 13.45,
        "vent_tube_1_ft": 10.5,
        "vent_tube_2_ft": 10.5,
        "vent_tube_3_ft": 6.89,
        "vent_tube_4_ft": 6.89,
    },
}

# Field specifications per tab: (section_key, field_key, label, step, format_str)
PARAMETER_TABS: list[tuple[str, list[tuple[str, str, str, float, str | None]]]] = [
    (
        "Environment",
        [
            ("environment", "sea_depth_ft", "Sea depth (ft)", 10.0, "%.1f"),
            ("environment", "water_density_lb_ft3", "Seawater density (lb/ft³)", 0.1, "%.2f"),
            ("environment", "water_viscosity_lb_ft_s", "Water viscosity (lb/(ft·s))", 0.00005, "%.6f"),
            ("environment", "water_temp_f", "Seawater temp (°F)", 1.0, "%.1f"),
            ("environment", "gravity_ft_s2", "Gravity (ft/s²)", 0.01, "%.3f"),
            ("environment", "atmospheric_pressure_psi", "Surface pressure (psia)", 0.1, "%.2f"),
            ("environment", "cabin_pressure_psi", "Cabin pressure (psia)", 0.1, "%.2f"),
            ("environment", "ambient_air_temp_f", "Room air temp (°F)", 1.0, "%.1f"),
        ],
    ),
    (
        "Weapon & Tube",
        [
            ("weapon", "diameter_in", "Weapon diameter (in)", 0.5, "%.2f"),
            ("weapon", "length_ft", "Weapon length (ft)", 0.5, "%.2f"),
            ("weapon", "mass_lb", "Weapon mass (lb)", 50.0, "%.1f"),
            ("weapon", "drag_coeff", "Hydrodynamic drag Cd", 0.02, "%.3f"),
            ("weapon", "added_mass_coeff", "Added-mass coeff Cm", 0.02, "%.3f"),
            ("weapon", "guide_friction_coeff", "Guide rail friction μ", 0.01, "%.3f"),
            ("tube", "inner_diameter_in", "Tube bore diameter (in)", 0.5, "%.2f"),
            ("tube", "length_ft", "Tube barrel length (ft)", 0.5, "%.2f"),
            ("tube", "ullage_volume_ft3", "Tube ullage volume (ft³)", 0.5, "%.2f"),
        ],
    ),
    (
        "Pneumatics",
        [
            ("pneumatics", "air_bank_volume_ft3", "HP Air bank volume (ft³)", 10.0, "%.1f"),
            ("pneumatics", "air_bank_target_pressure_psi", "Air bank target P (psi)", 100.0, "%.1f"),
            ("pneumatics", "air_bank_min_pressure_psi", "Air bank min P (psi)", 50.0, "%.1f"),
            ("pneumatics", "compressor_flow_scfm", "Compressor flow (scfm)", 5.0, "%.2f"),
            ("pneumatics", "compressor_efficiency", "Compressor efficiency", 0.02, "%.2f"),
            ("pneumatics", "impulse_tank_volume_ft3", "Impulse tank volume (ft³)", 5.0, "%.1f"),
            ("pneumatics", "impulse_pressure_psi", "Impulse target P (psi)", 50.0, "%.1f"),
            ("pneumatics", "air_gamma", "Air specific heat ratio γ", 0.02, "%.2f"),
            ("pneumatics", "polytropic_n", "Polytropic exponent n", 0.05, "%.2f"),
            ("pneumatics", "thermal_tau_s", "Vessel thermal τ (s)", 5.0, "%.1f"),
            ("pneumatics", "air_main_pipe_diam_in", "Air main pipe diam (in)", 0.1, "%.2f"),
            ("pneumatics", "air_pipe_roughness_in", "Air pipe roughness (in)", 0.0002, "%.5f"),
            ("pneumatics", "air_pipe_k_minor", "Air main minor-loss ΣK", 0.5, "%.2f"),
            ("pneumatics", "air_charge_valve_diam_in", "Charge valve diam (in)", 0.1, "%.2f"),
            ("pneumatics", "air_valve_cd", "Charge/vent valve Cd", 0.05, "%.2f"),
            ("pneumatics", "flush_valve_diameter_in", "Firing poppet diam (in)", 0.25, "%.2f"),
            ("pneumatics", "firing_valve_cd", "Firing poppet Cd", 0.05, "%.2f"),
            ("pneumatics", "impulse_pipe_diam_in", "Impulse discharge diam (in)", 0.25, "%.2f"),
            ("pneumatics", "impulse_pipe_k_minor", "Impulse pipe ΣK", 0.25, "%.2f"),
            ("pneumatics", "vent_valve_diam_in", "Vent valve diam (in)", 0.1, "%.2f"),
        ],
    ),
    (
        "ATP / Water-Ram",
        [
            ("atp", "turbine_efficiency", "ATP turbine-pump eff η", 0.02, "%.2f"),
            ("atp", "slug_pipe_length_ft", "Water-ram duct length (ft)", 0.5, "%.2f"),
            ("atp", "slug_pipe_diam_in", "Water-ram duct diam (in)", 0.5, "%.2f"),
            ("atp", "slug_k_minor", "Water-ram duct ΣK", 0.2, "%.2f"),
            ("atp", "annular_leak_cd", "Annular bypass Cd", 0.05, "%.2f"),
            ("atp", "max_ejection_pressure_psi", "Regulated max eject ΔP (psi)", 5.0, "%.1f"),
            ("atp", "firing_valve_open_time_s", "Poppet opening ramp (s)", 0.02, "%.3f"),
        ],
    ),
    (
        "Flood & Drain",
        [
            ("flood_drain", "flood_pump_head_psi", "Flood pump shutoff head (psi)", 5.0, "%.1f"),
            ("flood_drain", "flood_pump_max_flow_gpm", "Flood pump Q_max (gpm)", 25.0, "%.1f"),
            ("flood_drain", "drain_pump_head_psi", "Drain pump shutoff head (psi)", 5.0, "%.1f"),
            ("flood_drain", "drain_pump_max_flow_gpm", "Drain pump Q_max (gpm)", 25.0, "%.1f"),
            ("flood_drain", "flood_pipe_diam_in", "Flood/drain pipe diam (in)", 0.25, "%.2f"),
            ("flood_drain", "flood_pipe_roughness_in", "Flood pipe roughness (in)", 0.0002, "%.5f"),
            ("flood_drain", "flood_pipe_k_minor", "Flood pipe minor-loss ΣK", 0.5, "%.2f"),
            ("flood_drain", "flood_valve_cv", "Flood valve Cv (gpm/√psi)", 10.0, "%.1f"),
            ("flood_drain", "drain_valve_cv", "Drain valve Cv (gpm/√psi)", 10.0, "%.1f"),
            ("flood_drain", "equalize_valve_diam_in", "Equalize valve diam (in)", 0.25, "%.2f"),
            ("flood_drain", "equalize_tolerance_psi", "Equalize ΔP tol (psi)", 0.5, "%.2f"),
            ("flood_drain", "water_bulk_modulus_kpsi", "Water bulk modulus (kpsi)", 10.0, "%.1f"),
        ],
    ),
    (
        "Hydraulics & Muzzle",
        [
            ("hydraulics", "muzzle_open_time_modifier", "Muzzle valve open time modifier (×)", 0.1, "%.2f"),
            ("hydraulics", "muzzle_open_min_time_s", "Muzzle valve min open time (s)", 0.5, "%.2f"),
            ("hydraulics", "max_concurrent_hyd_loaders", "Max concurrent hyd loaders", 1.0, "%.0f"),
            ("hydraulics", "operating_pressure_psi", "System pressure (psi)", 50.0, "%.1f"),
            ("hydraulics", "main_pipe_diameter_in", "Hydraulic pipe diam (in)", 0.1, "%.2f"),
            ("hydraulics", "pipe_roughness_in", "Hydraulic roughness (in)", 0.0001, "%.5f"),
            ("hydraulics", "pipe_k_minor", "Hydraulic pipe ΣK", 0.5, "%.2f"),
            ("hydraulics", "oil_density_lb_ft3", "Oil density (lb/ft³)", 0.5, "%.2f"),
            ("hydraulics", "oil_viscosity_lb_ft_s", "Oil viscosity (lb/(ft·s))", 0.001, "%.4f"),
            ("hydraulics", "actuator_efficiency", "Actuator efficiency", 0.02, "%.2f"),
            ("hydraulics", "hpu_flow_gpm", "HPU pump flow (gpm)", 10.0, "%.1f"),
            ("hydraulics", "accumulator_volume_ft3", "Accumulator volume (ft³)", 2.0, "%.1f"),
            ("hydraulics", "accumulator_precharge_psi", "Acc precharge N₂ (psi)", 50.0, "%.1f"),
            ("hydraulics", "accumulator_target_pressure_psi", "Acc target P (psi)", 50.0, "%.1f"),
            ("hydraulics", "accumulator_min_pressure_psi", "Acc min operating P (psi)", 50.0, "%.1f"),
            ("hydraulics", "accumulator_gamma", "N₂ gas polytropic γ", 0.05, "%.2f"),
            ("hydraulics", "breech_actuator_vol_gal", "Breech door cyl vol (gal)", 0.1, "%.2f"),
            ("hydraulics", "breech_lock_vol_gal", "Breech lock cyl vol (gal)", 0.05, "%.2f"),
            ("hydraulics", "muzzle_actuator_vol_gal", "Muzzle shutter cyl vol (gal)", 0.1, "%.2f"),
            ("hydraulics", "slide_valve_actuator_vol_gal", "Slide valve cyl vol (gal)", 0.1, "%.2f"),
        ],
    ),
    (
        "Pipe Run Lengths",
        [
            ("pipe_runs", "air_main_to_imp_port_ft", "HP Air → Port Impulse Tank (ft)", 1.0, "%.2f"),
            ("pipe_runs", "air_main_to_imp_stbd_ft", "HP Air → Stbd Impulse Tank (ft)", 1.0, "%.2f"),
            ("pipe_runs", "imp_to_tube_1_ft", "Impulse Tank P → Tube 1 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "imp_to_tube_2_ft", "Impulse Tank S → Tube 2 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "imp_to_tube_3_ft", "Impulse Tank P → Tube 3 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "imp_to_tube_4_ft", "Impulse Tank S → Tube 4 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "flood_header_ft", "Flood Main Header (ft)", 0.5, "%.2f"),
            ("pipe_runs", "drain_header_ft", "Drain Main Header (ft)", 0.5, "%.2f"),
            ("pipe_runs", "flood_branch_tube_1_ft", "Flood/Drain Branch Tube 1 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "flood_branch_tube_2_ft", "Flood/Drain Branch Tube 2 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "flood_branch_tube_3_ft", "Flood/Drain Branch Tube 3 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "flood_branch_tube_4_ft", "Flood/Drain Branch Tube 4 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_bank_to_console_ft", "Hyd Bank → Launch Console (ft)", 1.0, "%.2f"),
            ("pipe_runs", "hyd_console_to_bhd_ft", "Hyd Console → Fwd Bulkhead (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_breech_tube_1_ft", "Hyd Breech Branch Tube 1 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_breech_tube_2_ft", "Hyd Breech Branch Tube 2 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_breech_tube_3_ft", "Hyd Breech Branch Tube 3 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_breech_tube_4_ft", "Hyd Breech Branch Tube 4 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_muzzle_tube_1_ft", "Hyd Muzzle Branch Tube 1 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_muzzle_tube_2_ft", "Hyd Muzzle Branch Tube 2 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_muzzle_tube_3_ft", "Hyd Muzzle Branch Tube 3 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "hyd_muzzle_tube_4_ft", "Hyd Muzzle Branch Tube 4 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "vent_tube_1_ft", "Vent Line Tube 1 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "vent_tube_2_ft", "Vent Line Tube 2 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "vent_tube_3_ft", "Vent Line Tube 3 (ft)", 0.5, "%.2f"),
            ("pipe_runs", "vent_tube_4_ft", "Vent Line Tube 4 (ft)", 0.5, "%.2f"),
        ],
    ),
    (
        "Handling & Salvo",
        [
            ("system", "salvo_rounds", "Total salvo rounds", 1.0, "%.0f"),
            ("system", "tubes_initially_loaded", "Tubes initially loaded", 1.0, "%.0f"),
            ("system", "max_concurrent_prep", "Max concurrent tube preps", 1.0, "%.0f"),
            ("system", "salvo_inter_tube_delay_s", "Inter-tube firing delay (s)", 0.25, "%.2f"),
            ("system", "sim_dt_s", "ODE time step dt (s)", 0.02, "%.3f"),
            ("handling", "crew_teams", "Concurrent crew teams", 1.0, "%.0f"),
            ("handling", "stow_unstrap_time_s", "Stow unstrap time (s)", 1.0, "%.1f"),
            ("handling", "cradle_lateral_speed_ft_s", "Lateral transfer speed (ft/s)", 0.1, "%.2f"),
            ("handling", "longitudinal_transfer_speed_ft_s", "Longitudinal speed (ft/s)", 0.1, "%.2f"),
            ("handling", "ram_extend_speed_ft_s", "Ram extend speed (ft/s)", 0.1, "%.2f"),
            ("handling", "ram_retract_speed_ft_s", "Ram retract speed (ft/s)", 0.1, "%.2f"),
            ("handling", "breech_inspection_time_s", "Breech inspection time (s)", 0.5, "%.1f"),
            ("system", "reload_time_per_tube_s", "Analytical reload time (s)", 0.5, "%.1f"),
        ],
    ),
]

INT_FIELDS = {
    ("system", "num_tubes"),
    ("system", "storage_capacity"),
    ("system", "salvo_rounds"),
    ("system", "tubes_initially_loaded"),
    ("system", "max_concurrent_prep"),
    ("hydraulics", "max_concurrent_hyd_loaders"),
    ("handling", "crew_teams"),
}


def _manifest_path() -> Path:
    return ROOT_DIR / "config" / "manifest.yaml"


def _save_manifest(path: Path, data: dict[str, Any]) -> None:
    hpu_gpm = float(data.get("hydraulics", {}).get("hpu_flow_gpm", 158.5))
    data["hpu_flow_gpm"] = hpu_gpm
    data["pump_flow_gpm"] = hpu_gpm
    data["source_pressure_psi"] = float(
        data.get("pneumatics", {}).get("air_bank_target_pressure_psi", 4500.0)
    )
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _clear_param_widget_state() -> None:
    for k in list(st.session_state.keys()):
        if isinstance(k, str) and (
            k.startswith("param__")
            or k.startswith("opt_lo__")
            or k.startswith("opt_hi__")
            or k in ("seq_select", "alloc_select")
        ):
            del st.session_state[k]


def _render_optimization_section(opt_res: dict[str, Any], manifest_path: Path) -> None:
    """Render before-vs-after optimization summary, trade tables, and apply button."""
    mode = opt_res.get("mode", "salvo_sequence")
    base = opt_res["baseline"]
    best = opt_res["best_sim"]["summary"]
    feasible = opt_res.get("feasible", True)

    with st.container(border=True):
        if mode == "salvo_sequence":
            st.subheader("Optimal Salvo Plan (Current Physical Hardware)")
            st.caption(
                f"Evaluated {opt_res['candidates_evaluated']} operational sequences with current pipe runs, "
                f"pressures, muzzle valve timing, and single-weapon hydraulic loader interlock."
            )
        else:
            st.subheader("Optimal Physical Conditions (Current Pipe Run Layout)")
            st.caption(
                f"Evaluated {opt_res['evaluations']} physical configurations holding all 26 pipe run lengths, "
                f"sea depth, weapon geometry, and hydraulic loader limits fixed."
            )

        if not feasible:
            st.warning(
                "No candidate satisfied every minimum pressure / peak-G margin simultaneously — "
                "showing the closest achievable configuration."
            )

        c1, c2, c3, c4, c5 = st.columns(5)
        dt_s = best["total_time_s"] - base["total_time_s"]
        c1.metric(
            "Total Salvo Time",
            f"{best['total_time_s']:.1f} s",
            delta=f"{dt_s:+.1f} s ({-opt_res['improvement_pct']:+.1f}%)",
            delta_color="inverse",
        )
        c2.metric(
            "Sustained Fire Rate",
            f"{best['avg_fire_rate_rpm']:.2f} rpm",
            delta=f"{best['avg_fire_rate_rpm'] - base['avg_fire_rate_rpm']:+.2f} rpm",
        )
        dw_s = best.get("hyd_loader_wait_s", 0.0) - base.get("hyd_loader_wait_s", 0.0)
        c3.metric(
            "Hyd Loader Queue Wait",
            f"{best.get('hyd_loader_wait_s', 0.0):.1f} s",
            delta=f"{dw_s:+.1f} s",
            delta_color="inverse",
        )
        c4.metric(
            "Peak Ejection G",
            f"{best['peak_g']:.1f} g",
            delta=f"{best['avg_exit_velocity_ft_s']:.1f} ft/s",
            delta_color="off",
        )
        c5.metric(
            "Min HP Air Bank",
            f"{best['min_air_bank_psi']:.0f} psi",
            delta="Margins OK" if best.get("pressure_margins_ok", True) else "Margin violated",
            delta_color="normal" if best.get("pressure_margins_ok", True) else "inverse",
        )

        if mode == "salvo_sequence":
            bm_sys = opt_res["best_manifest"]["system"]
            st.markdown(
                f"**Recommended Schedule:** Sequence `{bm_sys['firing_sequence']}` · "
                f"Allocation `{bm_sys['round_allocation']}` · "
                f"Concurrent Preps `{bm_sys['max_concurrent_prep']}` · "
                f"Inter-Tube Delay `{bm_sys['salvo_inter_tube_delay_s']:.2f} s`"
            )
            if opt_res.get("top_candidates"):
                st.dataframe(pd.DataFrame(opt_res["top_candidates"]), width="stretch", hide_index=True)
            if st.button("Apply Optimal Salvo Settings to Manifest", key="apply_opt_salvo_btn", type="primary"):
                _save_manifest(manifest_path, copy.deepcopy(opt_res["best_manifest"]))
                _clear_param_widget_state()
                st.rerun()
        else:
            if opt_res.get("parameter_changes"):
                st.dataframe(pd.DataFrame(opt_res["parameter_changes"]), width="stretch", hide_index=True)
            if st.button("Apply Optimized Physical Parameters to Manifest", key="apply_opt_phys_btn", type="primary"):
                _save_manifest(manifest_path, copy.deepcopy(opt_res["best_manifest"]))
                _clear_param_widget_state()
                st.rerun()


def _render_telemetry_section(sim_res: dict[str, Any]) -> None:
    """Render KPI metrics and ECharts telemetry & Gantt charts for ``sim_res``."""
    summary = sim_res.get("summary", {})
    telemetry = sim_res.get("telemetry", [])
    gantt = sim_res.get("gantt", [])
    launch_events = summary.get("launch_events", [])

    scenario_label = str(summary.get("scenario", "full_salvo")).replace("_", " ").title()
    st.subheader(f"Engineering Telemetry — {scenario_label}")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Total Duration",
        f"{summary.get('total_time_s', 0.0):.1f} s",
        delta=f"Loader wait {summary.get('hyd_loader_wait_s', 0.0):.1f}s",
        delta_color="off",
    )
    k2.metric(
        "Rounds Fired",
        f"{summary.get('rounds_fired', 0)}",
        delta=f"{summary.get('avg_fire_rate_rpm', 0.0):.2f} rpm",
        delta_color="off",
    )
    k3.metric("Avg Exit Velocity", f"{summary.get('avg_exit_velocity_ft_s', 0.0):.2f} ft/s")
    k4.metric(
        "Peak Launch Accel",
        f"{summary.get('peak_g', 0.0):.1f} g",
        delta=f"ΔP {summary.get('max_ejection_dp_psi', 0.0):.0f} psi",
        delta_color="off",
    )
    k5.metric("Min HP Air Bank", f"{summary.get('min_air_bank_psi', 0.0):.0f} psi")
    k6.metric(
        "Min Accumulator",
        f"{summary.get('min_acc_psi', 0.0):.0f} psi",
        delta=f"{summary.get('stows_remaining', 32)} stows left",
        delta_color="off",
    )

    if not telemetry:
        return

    df = pd.DataFrame(telemetry)
    t_press, t_tubes, t_gantt, t_events = st.tabs(
        [
            "Reservoir Pressures & Temp",
            "Tube Pressures & Water Fill",
            "Salvo & Reload Gantt",
            "Launch Events & Phases",
        ]
    )

    with t_press:
        press_df = df[["t", "air_bank_psi", "imp_p_psi", "imp_s_psi", "acc_psi", "air_bank_temp_f"]]
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 4},
                "grid": {"left": 65, "right": 60, "top": 42, "bottom": 58},
                "dataset": {"source": press_df},
                "xAxis": {"type": "value", "name": "Time (s)", "nameLocation": "middle", "nameGap": 26},
                "yAxis": [
                    {"type": "value", "name": "Pressure (psi)"},
                    {"type": "value", "name": "Air Temp (°F)", "splitLine": {"show": False}},
                ],
                "dataZoom": [
                    {"type": "inside"},
                    {"type": "slider", "height": 18, "bottom": 6},
                ],
                "series": [
                    {"name": "HP Air Bank (psi)", "type": "line", "showSymbol": False, "encode": {"x": "t", "y": "air_bank_psi"}, "lineStyle": {"width": 2.2}},
                    {"name": "Impulse Tank P (psi)", "type": "line", "showSymbol": False, "encode": {"x": "t", "y": "imp_p_psi"}, "lineStyle": {"width": 2}},
                    {"name": "Impulse Tank S (psi)", "type": "line", "showSymbol": False, "encode": {"x": "t", "y": "imp_s_psi"}, "lineStyle": {"width": 2, "type": "dashed"}},
                    {"name": "Hyd Accumulator (psi)", "type": "line", "showSymbol": False, "encode": {"x": "t", "y": "acc_psi"}, "lineStyle": {"width": 2}},
                    {"name": "Air Bank Temp (°F)", "type": "line", "yAxisIndex": 1, "showSymbol": False, "encode": {"x": "t", "y": "air_bank_temp_f"}, "lineStyle": {"width": 1.6, "type": "dotted"}},
                ],
            },
            height=340,
            width="stretch",
            alt=(
                f"Time-series line chart of HP air bank pressure (min {summary.get('min_air_bank_psi', 0):.0f} psi), "
                f"port and starboard impulse tank pressures, hydraulic accumulator pressure, and air bank temperature in degrees Fahrenheit "
                f"over {summary.get('total_time_s', 0):.1f} seconds"
            ),
        )

    with t_tubes:
        tube_cols = ["t"]
        tube_series = []
        for tid in range(1, 5):
            p_col = f"tube_{tid}_psi"
            f_col = f"tube_{tid}_fill"
            if p_col in df.columns and f_col in df.columns:
                pct_col = f"tube_{tid}_fill_pct"
                df[pct_col] = (df[f_col] * 100.0).round(1)
                tube_cols.extend([p_col, pct_col])
                tube_series.append(
                    {"name": f"Tube {tid} P (psia)", "type": "line", "showSymbol": False, "encode": {"x": "t", "y": p_col}}
                )
                tube_series.append(
                    {"name": f"Tube {tid} Fill (%)", "type": "line", "yAxisIndex": 1, "showSymbol": False, "lineStyle": {"type": "dashed"}, "encode": {"x": "t", "y": pct_col}}
                )
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis"},
                "legend": {"top": 4, "type": "scroll"},
                "grid": {"left": 65, "right": 60, "top": 42, "bottom": 58},
                "dataset": {"source": df[tube_cols]},
                "xAxis": {"type": "value", "name": "Time (s)", "nameLocation": "middle", "nameGap": 26},
                "yAxis": [
                    {"type": "value", "name": "Tube Pressure (psia)"},
                    {"type": "value", "name": "Water Fill (%)", "min": 0, "max": 100, "splitLine": {"show": False}},
                ],
                "dataZoom": [
                    {"type": "inside"},
                    {"type": "slider", "height": 18, "bottom": 6},
                ],
                "series": tube_series,
            },
            height=340,
            width="stretch",
            alt=(
                f"Time-series line chart of torpedo tubes 1 through 4 internal pressure in psia and seawater fill "
                f"percentage from 0% to 100% across {summary.get('total_time_s', 0):.1f} seconds"
            ),
        )

    with t_gantt:
        if gantt:
            t_max = max(float(summary.get("total_time_s", 1.0)), 1.0)
            categories = [
                ("Fire (ATP Ejection)", "#ef4444", {"FIRE"}),
                ("Tube Prep", "#0ea5e9", {"FLOOD", "EQUALIZE", "CHARGE_IMPULSE", "OPEN_MUZZLE", "OPERATE_SLIDE", "READY_TO_FIRE"}),
                ("Post-Fire Recovery", "#14b8a6", {"CLOSE_MUZZLE", "VENT_DEPRESSURIZE", "DRAIN", "UNLOCK_BREECH", "OPEN_BREECH"}),
                ("Weapon Reload", "#f59e0b", {"UNSTRAP", "TRANSFER_LATERAL", "TRANSFER_LONGITUDINAL", "RAM_IN", "RAM_RETRACT", "INSPECT", "CLOSE_BREECH", "LOCK_BREECH"}),
                ("Queued: Hyd Loader", "#a855f7", {"WAIT_HYD_LOADER"}),
            ]
            gantt_series = []
            for label, color, phases in categories:
                segs = []
                for item in gantt:
                    if item["phase"] in phases:
                        segs.append(
                            {
                                "coords": [[item["start_s"], item["tube"]], [item["end_s"], item["tube"]]],
                                "name": f"{item['tube']} · {item['phase'].replace('_', ' ')} ({item['start_s']:.1f}s–{item['end_s']:.1f}s, {item['duration_s']:.1f}s)",
                            }
                        )
                if segs:
                    gantt_series.append(
                        {
                            "name": label,
                            "type": "lines",
                            "coordinateSystem": "cartesian2d",
                            "polyline": False,
                            "lineStyle": {"color": color, "width": 16, "opacity": 0.92, "cap": "butt"},
                            "data": segs,
                        }
                    )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "legend": {"top": 4},
                    "grid": {"left": 70, "right": 24, "top": 40, "bottom": 55},
                    "xAxis": {
                        "type": "value",
                        "name": "Simulation Time (s)",
                        "nameLocation": "middle",
                        "nameGap": 26,
                        "min": 0,
                        "max": round(t_max, 2),
                    },
                    "yAxis": {
                        "type": "category",
                        "data": ["Tube 4", "Tube 3", "Tube 2", "Tube 1"],
                    },
                    "dataZoom": [
                        {"type": "inside", "xAxisIndex": 0},
                        {"type": "slider", "xAxisIndex": 0, "height": 18, "bottom": 6},
                    ],
                    "series": gantt_series,
                },
                height=300,
                width="stretch",
                alt=(
                    f"Gantt timeline chart showing concurrent torpedo tube prep, ATP firing, post-fire recovery, "
                    f"weapon reload, and single-weapon hydraulic loader queuing across Tubes 1 to 4 over {t_max:.1f} seconds"
                ),
            )
        else:
            st.info("No phase transitions recorded for this run.")

    with t_events:
        col_ev, col_ph = st.columns(2)
        with col_ev:
            st.markdown("**Launch Events**")
            if launch_events:
                st.dataframe(pd.DataFrame(launch_events), width="stretch", hide_index=True)
            else:
                st.caption("No weapons fired in this macro scenario.")
        with col_ph:
            st.markdown("**Phase Execution Log**")
            if gantt:
                st.dataframe(pd.DataFrame(gantt), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page Setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Torpex — Engineering Salvo Simulator", layout="wide")
st.title("Torpex — Torpedo Launch & Salvo Engineering Simulator")

if st.session_state.get("unit_system") != "USCS":
    _clear_param_widget_state()
    st.session_state["active_sim"] = None
    st.session_state["last_opt"] = None
    st.session_state["unit_system"] = "USCS"

manifest_path = _manifest_path()
cfg = ConfigManager(str(manifest_path))
current_manifest: dict[str, Any] = copy.deepcopy(cfg._manifest)

viewer_section = st.container()
results_section = st.container()

# ---------------------------------------------------------------------------
# Bottom third: Tabbed Unbounded Engineering Parameter & Optimization Controls
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Engineering Parameter & Optimization Controls")
    st.caption(
        "All physical, per-branch pipe run length, muzzle valve timing, hydraulic, pneumatic, ATP, and handling "
        "parameters are unbounded — enter any value to evaluate real-world scenarios."
    )

    edited_manifest: dict[str, Any] = copy.deepcopy(current_manifest)
    tab_objs = st.tabs([tab_name for tab_name, _ in PARAMETER_TABS])

    for tab_ui, (tab_name, fields) in zip(tab_objs, PARAMETER_TABS):
        with tab_ui:
            if tab_name == "Pipe Run Lengths":
                st.caption(
                    "Modify individual header and per-tube pipe run lengths (feet) to model real-world routing "
                    "asymmetry without changing the 3D visual model."
                )
            cols = st.columns(3)
            for idx, (section_key, field_key, label, step, fmt) in enumerate(fields):
                sec = edited_manifest.setdefault(section_key, {})
                default_val = DEFAULT_MANIFEST.get(section_key, {}).get(field_key, 0.0)
                raw_val = sec.get(field_key, default_val)
                widget_key = f"param__{section_key}__{field_key}"
                with cols[idx % 3]:
                    if (section_key, field_key) in INT_FIELDS:
                        val = st.number_input(
                            label,
                            value=int(round(float(raw_val))),
                            step=max(1, int(round(step))),
                            key=widget_key,
                        )
                        sec[field_key] = int(val)
                    else:
                        val = st.number_input(
                            label,
                            value=float(raw_val),
                            step=float(step),
                            format=fmt,
                            key=widget_key,
                        )
                        sec[field_key] = float(val)

            if tab_name == "Handling & Salvo":
                sc1, sc2 = st.columns(2)
                sys_sec = edited_manifest.setdefault("system", {})
                cur_seq = str(sys_sec.get("firing_sequence", "alternating_upper_first"))
                if cur_seq not in FIRING_SEQUENCES:
                    cur_seq = FIRING_SEQUENCES[0]
                cur_alloc = str(sys_sec.get("round_allocation", "balanced"))
                if cur_alloc not in ROUND_ALLOCATIONS:
                    cur_alloc = ROUND_ALLOCATIONS[0]
                with sc1:
                    sys_sec["firing_sequence"] = st.selectbox(
                        "Firing sequence priority",
                        options=list(FIRING_SEQUENCES),
                        index=FIRING_SEQUENCES.index(cur_seq),
                        key="seq_select",
                    )
                with sc2:
                    sys_sec["round_allocation"] = st.selectbox(
                        "Reload round allocation",
                        options=list(ROUND_ALLOCATIONS),
                        index=ROUND_ALLOCATIONS.index(cur_alloc),
                        key="alloc_select",
                    )

    # Collapsible engineering bounds for the Physical Conditions Optimizer
    opt_bounds_override: dict[str, tuple[float, float]] = {}
    with st.expander("Physical Optimizer Engineering Bounds", expanded=False):
        st.caption(
            "Configure allowable min/max envelopes when running **Optimize Physical Conditions** "
            "(all pipe run lengths stay fixed at their values in the Pipe Run Lengths tab)."
        )
        oc1, oc2 = st.columns(2)
        with oc1:
            opt_include_pumps = st.checkbox(
                "Also optimize flood, drain, HPU, and compressor flow rates",
                value=True,
                key="opt_include_pumps",
            )
        with oc2:
            opt_max_peak_g = st.number_input(
                "Max allowable launch acceleration (g)",
                value=18.0,
                step=1.0,
                format="%.1f",
                key="opt_max_peak_g",
            )
        b_cols = st.columns(3)
        for idx, sp in enumerate(DEFAULT_PHYSICAL_BOUNDS):
            if sp["is_pump"] and not opt_include_pumps:
                continue
            full_k = f"{sp['section']}.{sp['key']}"
            with b_cols[idx % 3]:
                st.caption(f"**{sp['label']} ({sp['unit']})**")
                bc_lo, bc_hi = st.columns(2)
                lo_v = bc_lo.number_input(
                    f"Min {sp['label']}",
                    value=float(sp["lo"]),
                    label_visibility="collapsed",
                    key=f"opt_lo__{full_k}",
                )
                hi_v = bc_hi.number_input(
                    f"Max {sp['label']}",
                    value=float(sp["hi"]),
                    label_visibility="collapsed",
                    key=f"opt_hi__{full_k}",
                )
                opt_bounds_override[full_k] = (float(lo_v), float(hi_v))

    with st.container(horizontal=True):
        run_salvo_clicked = st.button(
            "Run Full Salvo + Reload",
            type="primary",
            icon=":material/play_arrow:",
            key="run_full_salvo_btn",
        )
        opt_salvo_clicked = st.button(
            "Optimize Salvo (Current Hardware)",
            icon=":material/tune:",
            key="opt_salvo_btn",
        )
        opt_phys_clicked = st.button(
            "Optimize Physical Conditions",
            icon=":material/engineering:",
            key="opt_phys_btn",
        )
        apply_clicked = st.button(
            "Apply Parameters",
            icon=":material/save:",
            key="apply_params_btn",
        )
        analytical_clicked = st.button(
            "Analytical Estimate",
            icon=":material/calculate:",
            key="analytical_calc_btn",
        )
        reset_clicked = st.button(
            "Reset Defaults",
            icon=":material/restart_alt:",
            key="reset_defaults_btn",
        )
        st.download_button(
            "Download Manifest",
            data=json.dumps(edited_manifest, indent=2),
            file_name="torpex_manifest.json",
            mime="application/json",
            icon=":material/download:",
        )

# ---------------------------------------------------------------------------
# Process bottom-bar actions before rendering upper viewer & telemetry
# ---------------------------------------------------------------------------
action_notice: tuple[str, str] | None = None
analytical_info: dict[str, Any] | None = None

if reset_clicked:
    _save_manifest(manifest_path, copy.deepcopy(DEFAULT_MANIFEST))
    _clear_param_widget_state()
    st.session_state["last_opt"] = None
    st.rerun()

if apply_clicked:
    _save_manifest(manifest_path, edited_manifest)
    action_notice = ("success", "Parameters saved to config/manifest.yaml.")

if run_salvo_clicked:
    _save_manifest(manifest_path, edited_manifest)
    st.session_state["last_opt"] = None
    try:
        sim_out = run_transient_simulation(str(manifest_path), scenario="full_salvo")
        st.session_state["active_sim"] = sim_out
        st.session_state["sim_run_id"] = int(st.session_state.get("sim_run_id", 0)) + 1
        s = sim_out["summary"]
        action_notice = (
            "success",
            f"Transient salvo complete: {s['rounds_fired']} rounds in {s['total_time_s']:.1f}s "
            f"(hyd loader wait {s['hyd_loader_wait_s']:.1f}s, avg exit {s['avg_exit_velocity_ft_s']:.2f} ft/s, "
            f"peak {s['peak_g']:.1f} g, min HP air {s['min_air_bank_psi']:.0f} psi).",
        )
    except Exception as exc:
        action_notice = ("error", f"Transient simulation error: {exc}")

if opt_salvo_clicked:
    _save_manifest(manifest_path, edited_manifest)
    try:
        opt_out = optimize_salvo_sequence(edited_manifest)
        st.session_state["last_opt"] = opt_out
        st.session_state["active_sim"] = opt_out["best_sim"]
        st.session_state["sim_run_id"] = int(st.session_state.get("sim_run_id", 0)) + 1
        s_best = opt_out["best_sim"]["summary"]
        action_notice = (
            "success",
            f"Optimal salvo found ({opt_out['candidates_evaluated']} evaluated): "
            f"{s_best['total_time_s']:.1f}s ({opt_out['improvement_s']:+.1f}s vs baseline, "
            f"loader wait {s_best['hyd_loader_wait_s']:.1f}s).",
        )
    except Exception as exc:
        action_notice = ("error", f"Salvo optimization error: {exc}")

if opt_phys_clicked:
    _save_manifest(manifest_path, edited_manifest)
    try:
        opt_out = optimize_physical_conditions(
            edited_manifest,
            bounds_override=opt_bounds_override,
            include_pumps=bool(opt_include_pumps),
            max_peak_g=float(opt_max_peak_g),
        )
        st.session_state["last_opt"] = opt_out
        st.session_state["active_sim"] = opt_out["best_sim"]
        st.session_state["sim_run_id"] = int(st.session_state.get("sim_run_id", 0)) + 1
        s_best = opt_out["best_sim"]["summary"]
        action_notice = (
            "success",
            f"Optimal physical conditions found ({opt_out['evaluations']} evaluated): "
            f"{s_best['total_time_s']:.1f}s ({opt_out['improvement_s']:+.1f}s / {opt_out['improvement_pct']:.1f}% faster, "
            f"peak {s_best['peak_g']:.1f} g).",
        )
    except Exception as exc:
        action_notice = ("error", f"Physical optimization error: {exc}")

if analytical_clicked:
    _save_manifest(manifest_path, edited_manifest)
    try:
        hpu_gpm = float(edited_manifest["hydraulics"]["hpu_flow_gpm"])
        analytical_info = {
            "steady": run(str(manifest_path), flow_gpm=hpu_gpm),
            "launch": calculate_launch_time(str(manifest_path)),
            "salvo": calculate_salvo_time(str(manifest_path)),
        }
    except Exception as exc:
        action_notice = ("error", f"Analytical model error: {exc}")

# Render 3D viewer first so sidebar macro clicks also populate active_sim
with viewer_section:
    render_viewer(background_image_url=DIAGRAM_URL)

with results_section:
    if action_notice is not None:
        level, msg = action_notice
        if level == "error":
            st.error(msg)
        else:
            st.success(msg)

    last_opt = st.session_state.get("last_opt")
    if last_opt is not None:
        _render_optimization_section(last_opt, manifest_path)

    if analytical_info is not None:
        with st.expander("Analytical Steady-State Estimate", expanded=True):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Single Launch Prep", f"{analytical_info['launch']['total_time_s']:.1f} s")
            c2.metric("Analytical Salvo", f"{analytical_info['salvo']['total_salvo_time_s']:.1f} s")
            c3.metric("Recovery Time", f"{analytical_info['salvo']['recovery_time_s']:.1f} s")
            c4.metric("Overall Total", f"{analytical_info['salvo']['total_time_s']:.1f} s")

    active_sim = st.session_state.get("active_sim")
    if active_sim is not None:
        _render_telemetry_section(active_sim)
    else:
        st.info(
            "Click **Run Full Salvo + Reload**, **Optimize Salvo**, **Optimize Physical Conditions**, or any "
            "sidebar **Prep / Fire / Reload** macro to animate the 3D torpedo room and inspect engineering telemetry."
        )
