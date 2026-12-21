"""Core simulation engine (US Customary Units)."""

from __future__ import annotations

from typing import Dict

from config.config_manager import ConfigManager
from core.components import (
    AirBank,
    HydraulicAccumulator,
    HydraulicPipe,
    ImpulseTank,
    TorpedoTube,
)
from core.physics import (
    fill_time,
    hydrostatic_pressure,
    pressure_drop_pipe,
)
from sim.optimizer import optimize_physical_conditions, optimize_salvo_sequence
from sim.transient import run_transient_simulation


def run(config_path: str = "config/manifest.yaml", flow_gpm: float | None = None) -> Dict[str, float]:
    """Run a steady-state simulation returning US Customary results."""
    cfg = ConfigManager(config_path)
    env = cfg.environment
    hydraulics = cfg.hydraulics
    pneumatics = cfg.pneumatics
    weapon = cfg.weapon

    tube = TorpedoTube(**weapon)
    tank = ImpulseTank(
        volume_ft3=pneumatics["impulse_tank_volume_ft3"],
        pressure_psi=pneumatics["impulse_pressure_psi"],
    )
    pipe = HydraulicPipe(
        diameter_in=hydraulics["main_pipe_diameter_in"],
        operating_pressure_psi=hydraulics["operating_pressure_psi"],
    )

    ambient_psi = hydrostatic_pressure(
        env["sea_depth_ft"], env["water_density_lb_ft3"], env["gravity_ft_s2"]
    )

    flow_gpm = flow_gpm if flow_gpm is not None else 158.5
    pressure_drop_psi = pressure_drop_pipe(
        flow_gpm,
        pipe.diameter_in,
        viscosity_lb_ft_s=env.get("water_viscosity_lb_ft_s", 0.000726),
        density_lb_ft3=env.get("water_density_lb_ft3", 63.99),
    )

    return {
        "ambient_pressure_psi": ambient_psi,
        "pipe_area_ft2": pipe.area_ft2,
        "pressure_drop_psi": pressure_drop_psi,
        "flow_gpm": flow_gpm,
        "tube_volume_ft3": tube.volume_ft3,
        "tube_mass_lb": tube.mass_lb,
        "tank_volume_ft3": tank.volume_ft3,
        "tank_pressure_psi": tank.pressure_psi,
        "pipe_operating_pressure_psi": pipe.operating_pressure_psi,
    }


def calculate_launch_time(config_path: str = "config/manifest.yaml") -> Dict[str, float]:
    """Estimate the total time to launch a single torpedo using US Customary parameters."""
    cfg = ConfigManager(config_path)
    hydraulics = cfg.hydraulics
    pneumatics = cfg.pneumatics
    weapon = cfg.weapon

    tube = TorpedoTube(**weapon)
    tank = ImpulseTank(
        volume_ft3=pneumatics["impulse_tank_volume_ft3"],
        pressure_psi=pneumatics["impulse_pressure_psi"],
    )
    pipe = HydraulicPipe(
        diameter_in=hydraulics["main_pipe_diameter_in"],
        operating_pressure_psi=hydraulics["operating_pressure_psi"],
    )

    source_pressure_psi = float(cfg._manifest.get("source_pressure_psi", 4500.0))
    pump_flow_gpm = float(cfg._manifest.get("pump_flow_gpm", hydraulics.get("hpu_flow_gpm", 158.5)))
    hpu_flow_gpm = float(cfg._manifest.get("hpu_flow_gpm", hydraulics.get("hpu_flow_gpm", 158.5)))

    flood_time = fill_time(tube.volume_ft3, pump_flow_gpm)
    charge_time = tank.charge_time(source_pressure_psi, pump_flow_gpm)
    muzzle_act_time = pipe.actuation_time(tube.volume_ft3, hpu_flow_gpm)
    slide_act_time = pipe.actuation_time(tube.volume_ft3, hpu_flow_gpm)
    fire_time = 0.5
    total = flood_time + charge_time + muzzle_act_time + slide_act_time + fire_time
    return {
        "flood_time_s": flood_time,
        "charge_time_s": charge_time,
        "muzzle_act_time_s": muzzle_act_time,
        "slide_act_time_s": slide_act_time,
        "fire_time_s": fire_time,
        "total_time_s": total,
    }


def calculate_salvo_time(config_path: str = "config/manifest.yaml") -> Dict[str, float]:
    """Estimate the total time to fire a full salvo of all tubes (USCS)."""
    cfg = ConfigManager(config_path)
    hydraulics = cfg.hydraulics
    pneumatics = cfg.pneumatics
    weapon = cfg.weapon
    system = cfg._manifest.get("system", {})

    pump_flow_gpm = float(cfg._manifest.get("pump_flow_gpm", hydraulics.get("hpu_flow_gpm", 158.5)))
    hpu_flow_gpm = float(cfg._manifest.get("hpu_flow_gpm", hydraulics.get("hpu_flow_gpm", 158.5)))

    air_bank = AirBank(
        volume_ft3=pneumatics.get("air_bank_volume_ft3", 450.0),
        target_pressure_psi=pneumatics.get("air_bank_target_pressure_psi", 4500.0),
        compressor_flow_scfm=pneumatics.get("compressor_flow_scfm", 84.76),
    )
    accumulator = HydraulicAccumulator(
        volume_ft3=hydraulics.get("accumulator_volume_ft3", 50.0),
        target_pressure_psi=hydraulics.get("accumulator_target_pressure_psi", 3000.0),
        pump_flow_gpm=pump_flow_gpm,
    )

    num_tubes = system.get("num_tubes", 4)
    inter_tube_delay_s = system.get("salvo_inter_tube_delay_s", 2.0)
    reload_time_per_tube_s = system.get("reload_time_per_tube_s", 5.0)

    tube = TorpedoTube(**weapon)
    tank = ImpulseTank(
        volume_ft3=pneumatics["impulse_tank_volume_ft3"],
        pressure_psi=pneumatics["impulse_pressure_psi"],
    )
    pipe = HydraulicPipe(
        diameter_in=hydraulics["main_pipe_diameter_in"],
        operating_pressure_psi=hydraulics["operating_pressure_psi"],
    )
    source_pressure_psi = float(cfg._manifest.get("source_pressure_psi", 4500.0))

    flood_time = fill_time(tube.volume_ft3, pump_flow_gpm)
    charge_time = tank.charge_time(source_pressure_psi, pump_flow_gpm)
    muzzle_act_time = pipe.actuation_time(tube.volume_ft3, hpu_flow_gpm)
    slide_act_time = pipe.actuation_time(tube.volume_ft3, hpu_flow_gpm)
    fire_time = 0.5
    single_launch_time = flood_time + charge_time + muzzle_act_time + slide_act_time + fire_time

    air_volume_per_launch_ft3 = tank.volume_ft3 * 0.05
    accumulator_volume_per_launch_ft3 = pipe.area_ft2 * tube.length_ft * 0.01

    current_air_pressure = air_bank.target_pressure_psi
    current_acc_pressure = accumulator.target_pressure_psi
    total_salvo_time = 0.0
    for i in range(num_tubes):
        total_salvo_time += single_launch_time
        delta_air = air_volume_per_launch_ft3 / air_bank.volume_ft3
        current_air_pressure -= air_bank.target_pressure_psi * delta_air
        delta_acc = accumulator_volume_per_launch_ft3 / accumulator.volume_ft3
        current_acc_pressure -= accumulator.target_pressure_psi * delta_acc
        if i < num_tubes - 1:
            total_salvo_time += inter_tube_delay_s + reload_time_per_tube_s

    air_recharge = air_bank.recharge_time(source_pressure_psi, current_air_pressure)
    acc_recharge = accumulator.recharge_time(hpu_flow_gpm, current_acc_pressure)
    recovery_time = air_recharge + acc_recharge + num_tubes * reload_time_per_tube_s
    total_time = total_salvo_time + recovery_time

    return {
        "total_salvo_time_s": total_salvo_time,
        "recovery_time_s": recovery_time,
        "shots_per_second": num_tubes / total_salvo_time if total_salvo_time else 0.0,
        "total_time_s": total_time,
    }


__all__ = [
    "run",
    "calculate_launch_time",
    "calculate_salvo_time",
    "run_transient_simulation",
    "optimize_salvo_sequence",
    "optimize_physical_conditions",
]
