#!/usr/bin/env python
"""Top-level simulation driver (US Customary Units)."""

from config.config_manager import ConfigManager
from core.physics import hydrostatic_pressure


def main() -> None:
    cfg = ConfigManager()
    env = cfg.environment
    weapon = cfg.weapon
    system = cfg.system
    ambient_psi = hydrostatic_pressure(
        env["sea_depth_ft"], env["water_density_lb_ft3"], env["gravity_ft_s2"]
    )
    print(f"Ambient sea pressure at {env['sea_depth_ft']} ft: {ambient_psi:.2f} psi")
    print(
        f"Weapon dimensions: {weapon['diameter_in']} in diameter, "
        f"{weapon['length_ft']} ft long, {weapon['mass_lb']} lb mass"
    )
    print(
        f"Number of tubes: {system['num_tubes']}, "
        f"Storage capacity: {system['storage_capacity']}"
    )


if __name__ == "__main__":
    main()
