"""Component models used by both the analytical and transient simulation engines (US Customary Units)."""

from __future__ import annotations

import math
from typing import Any

from .physics import (
    FT3_TO_M3,
    GPM_TO_CFS,
    PSI_TO_PASCAL,
    R_AIR,
    hydraulic_actuation_time,
    k_to_f,
    pipe_area_diam,
    pressure_charge_time,
)


class TorpedoTube:
    """Represents a single torpedo tube and weapon geometric parameters (USCS)."""

    def __init__(
        self,
        diameter_in: float,
        length_ft: float,
        mass_lb: float,
        drag_coeff: float = 0.28,
        added_mass_coeff: float = 0.12,
        guide_friction_coeff: float = 0.06,
        **_: Any,
    ):
        self.diameter_in = float(diameter_in)
        self.length_ft = float(length_ft)
        self.mass_lb = float(mass_lb)
        self.drag_coeff = float(drag_coeff)
        self.added_mass_coeff = float(added_mass_coeff)
        self.guide_friction_coeff = float(guide_friction_coeff)

    @property
    def radius_ft(self) -> float:
        return (self.diameter_in / 12.0) / 2.0

    @property
    def area_ft2(self) -> float:
        return math.pi * self.radius_ft ** 2

    @property
    def volume_ft3(self) -> float:
        """Volume of the weapon/tube envelope in cubic feet (ft³)."""
        return math.pi * self.radius_ft ** 2 * self.length_ft


class ImpulseTank:
    """Represents an impulse tank used for pneumatic/ATP propulsion (USCS)."""

    def __init__(self, volume_ft3: float, pressure_psi: float):
        self.volume_ft3 = float(volume_ft3)
        self.pressure_psi = float(pressure_psi)

    @property
    def volume_m3(self) -> float:
        return self.volume_ft3 * FT3_TO_M3

    @property
    def pressure_pa(self) -> float:
        return self.pressure_psi * PSI_TO_PASCAL

    def charge_time(
        self, source_pressure_psi: float, flow_gpm: float, initial_pressure_psi: float = 0.0
    ) -> float:
        """Return the time (s) to charge the tank to its design pressure."""
        return pressure_charge_time(
            self.volume_ft3, self.pressure_psi, source_pressure_psi, flow_gpm, initial_pressure_psi
        )


class HydraulicPipe:
    """Simple hydraulic pipe representation (USCS)."""

    def __init__(self, diameter_in: float, operating_pressure_psi: float):
        self.diameter_in = float(diameter_in)
        self.operating_pressure_psi = float(operating_pressure_psi)

    @property
    def area_ft2(self) -> float:
        return pipe_area_diam(self.diameter_in)

    @property
    def operating_pressure_pa(self) -> float:
        return self.operating_pressure_psi * PSI_TO_PASCAL

    def actuation_time(self, cylinder_volume_ft3: float, flow_gpm: float) -> float:
        """Return the time (s) for a hydraulic cylinder (ft³) to extend through the pipe."""
        return hydraulic_actuation_time(cylinder_volume_ft3, flow_gpm)


class AirBank:
    """Represents a high-pressure air reservoir that powers impulse tanks (USCS)."""

    def __init__(self, volume_ft3: float, target_pressure_psi: float, compressor_flow_scfm: float):
        self.volume_ft3 = float(volume_ft3)
        self.target_pressure_psi = float(target_pressure_psi)
        self.compressor_flow_scfm = float(compressor_flow_scfm)

    def recharge_time(self, source_pressure_psi: float, current_pressure_psi: float) -> float:
        """Time (s) to raise the bank from ``current_pressure_psi`` to ``target_pressure_psi``."""
        if current_pressure_psi >= self.target_pressure_psi:
            return 0.0
        if self.compressor_flow_scfm <= 0 or source_pressure_psi <= 0:
            return float("inf")
        delta_p = self.target_pressure_psi - current_pressure_psi
        flow_cfs = self.compressor_flow_scfm / 60.0
        return (delta_p / source_pressure_psi) * (self.volume_ft3 / flow_cfs)


class HydraulicAccumulator:
    """High-pressure accumulator for rapid hydraulic actuation (USCS)."""

    def __init__(self, volume_ft3: float, target_pressure_psi: float, pump_flow_gpm: float):
        self.volume_ft3 = float(volume_ft3)
        self.target_pressure_psi = float(target_pressure_psi)
        self.pump_flow_gpm = float(pump_flow_gpm)

    def recharge_time(self, pump_flow_gpm: float, current_pressure_psi: float) -> float:
        """Time (s) to recharge the accumulator from ``current_pressure_psi`` to target."""
        if current_pressure_psi >= self.target_pressure_psi:
            return 0.0
        if pump_flow_gpm <= 0:
            return float("inf")
        delta_p = self.target_pressure_psi - current_pressure_psi
        flow_cfs = pump_flow_gpm * GPM_TO_CFS
        return (delta_p / self.target_pressure_psi) * (self.volume_ft3 / flow_cfs)


# ---------------------------------------------------------------------------
# Stateful transient thermodynamic & hydraulic vessel models
# ---------------------------------------------------------------------------


class GasVessel:
    """Fixed-volume ideal-gas pressure vessel with polytropic T(t) + thermal relaxation."""

    def __init__(
        self,
        volume_m3: float,
        initial_pressure_pa: float,
        ambient_temp_k: float = 295.15,
        polytropic_n: float = 1.25,
        thermal_tau_s: float = 90.0,
        gas_r: float = R_AIR,
    ):
        self.volume_m3 = max(float(volume_m3), 1e-4)
        self.ambient_temp_k = max(float(ambient_temp_k), 100.0)
        self.temp_k = self.ambient_temp_k
        self.polytropic_n = max(float(polytropic_n), 1.0)
        self.thermal_tau_s = max(float(thermal_tau_s), 1.0)
        self.gas_r = float(gas_r)
        p0 = max(float(initial_pressure_pa), 1000.0)
        self.mass_kg = (p0 * self.volume_m3) / (self.gas_r * self.temp_k)

    @property
    def pressure_pa(self) -> float:
        return (self.mass_kg * self.gas_r * self.temp_k) / self.volume_m3

    @property
    def pressure_psi(self) -> float:
        return self.pressure_pa / PSI_TO_PASCAL

    @property
    def temp_f(self) -> float:
        return k_to_f(self.temp_k)

    def step(self, dm_kg: float, dt: float) -> None:
        """Update vessel mass and temperature over ``dt`` with net mass inflow ``dm_kg``."""
        m_prev = max(self.mass_kg, 1e-6)
        new_m = max(1e-5, self.mass_kg + dm_kg)
        dt_poly = ((self.polytropic_n - 1.0) * self.temp_k * (new_m - m_prev)) / m_prev
        dt_relax = ((self.ambient_temp_k - self.temp_k) / self.thermal_tau_s) * dt
        self.mass_kg = new_m
        self.temp_k = max(160.0, min(650.0, self.temp_k + dt_poly + dt_relax))


class BladderAccumulator:
    """Nitrogen-precharged hydraulic accumulator obeying P * V_gas^gamma = const."""

    def __init__(
        self,
        total_volume_m3: float,
        precharge_pa: float,
        initial_pressure_pa: float,
        gamma: float = 1.4,
    ):
        self.total_volume_m3 = max(float(total_volume_m3), 1e-4)
        self.precharge_pa = max(float(precharge_pa), 1000.0)
        self.gamma = max(float(gamma), 1.0)
        p_init = max(float(initial_pressure_pa), self.precharge_pa)
        v_gas_init = self.total_volume_m3 * (self.precharge_pa / p_init) ** (1.0 / self.gamma)
        self.oil_volume_m3 = max(0.0, self.total_volume_m3 - v_gas_init)

    @property
    def gas_volume_m3(self) -> float:
        return max(self.total_volume_m3 * 0.05, self.total_volume_m3 - self.oil_volume_m3)

    @property
    def pressure_pa(self) -> float:
        return self.precharge_pa * (self.total_volume_m3 / self.gas_volume_m3) ** self.gamma

    @property
    def pressure_psi(self) -> float:
        return self.pressure_pa / PSI_TO_PASCAL

    def add_oil(self, dv_m3: float) -> None:
        max_oil = self.total_volume_m3 * 0.92
        self.oil_volume_m3 = max(0.0, min(max_oil, self.oil_volume_m3 + dv_m3))
