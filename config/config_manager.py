#!/usr/bin/env python
from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field
from .manifest_loader import load_manifest

class Environment(BaseModel):
    sea_depth_ft: float = Field(..., gt=0, description="Sea depth in feet")
    water_density_lb_ft3: float = Field(..., gt=0, description="Density of seawater (lb/ft³)")
    gravity_ft_s2: float = Field(..., gt=0, description="Acceleration due to gravity (ft/s²)")

class Weapon(BaseModel):
    diameter_in: float
    length_ft: float
    mass_lb: float

class System(BaseModel):
    num_tubes: int
    storage_capacity: int

class Hydraulics(BaseModel):
    operating_pressure_psi: float
    main_pipe_diameter_in: float
    actuator_efficiency: float

class Pneumatics(BaseModel):
    impulse_tank_volume_ft3: float
    impulse_pressure_psi: float
    flush_valve_diameter_in: float

class SystemManifest(BaseModel):
    environment: Environment
    weapon: Weapon
    system: System
    hydraulics: Hydraulics
    pneumatics: Pneumatics

class ConfigManager:
    def __init__(self, path: str = "config/manifest.yaml"):
        # Load the raw YAML into a dictionary – we avoid the heavy Pydantic
        # machinery to keep the stub lightweight.
        raw = load_manifest(path)
        self._manifest = raw

    @property
    def environment(self) -> Dict[str, Any]:
        return self._manifest.get("environment", {})

    @property
    def weapon(self) -> Dict[str, Any]:
        return self._manifest.get("weapon", {})

    @property
    def system(self) -> Dict[str, Any]:
        return self._manifest.get("system", {})

    @property
    def hydraulics(self) -> Dict[str, Any]:
        return self._manifest.get("hydraulics", {})

    @property
    def pneumatics(self) -> Dict[str, Any]:
        return self._manifest.get("pneumatics", {})

    @property
    def tube(self) -> Dict[str, Any]:
        return self._manifest.get("tube", {})

    @property
    def atp(self) -> Dict[str, Any]:
        return self._manifest.get("atp", {})

    @property
    def flood_drain(self) -> Dict[str, Any]:
        return self._manifest.get("flood_drain", {})

    @property
    def handling(self) -> Dict[str, Any]:
        return self._manifest.get("handling", {})

    @property
    def pipe_runs(self) -> Dict[str, Any]:
        return self._manifest.get("pipe_runs", {})

    def __repr__(self) -> str:
        import json
        return f"ConfigManager({json.dumps(self._manifest, sort_keys=True)})"