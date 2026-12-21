"""Unit tests for the expanded engineering physics, vessels, and transient ODE solver."""

from __future__ import annotations

import copy
import json
import unittest

from config.config_manager import ConfigManager
from core.components import BladderAccumulator, GasVessel
from core.physics import (
    PSI_TO_PASCAL,
    absolute_sea_pressure_pa,
    compressible_orifice_mass_flow,
    darcy_weisbach_drop_pa,
    haaland_friction_factor,
    solve_pump_system_flow_m3s,
)
from sim.transient import build_room_kinematics_geometry, run_transient_simulation


class TestEngineeringPhysics(unittest.TestCase):
    def test_haaland_laminar_and_turbulent(self) -> None:
        self.assertAlmostEqual(haaland_friction_factor(1000.0, 0.00177, 4.0), 64.0 / 1000.0, places=6)
        f_smooth = haaland_friction_factor(2e5, 0.0004, 4.0)
        f_rough = haaland_friction_factor(2e5, 0.04, 4.0)
        self.assertGreater(f_rough, f_smooth)
        self.assertTrue(0.01 < f_smooth < 0.03)

    def test_darcy_weisbach_pipe_length_and_diameter_sensitivity(self) -> None:
        dp_short = darcy_weisbach_drop_pa(0.05, 4.0, 16.4, 0.00177, 4.0, 63.99, 0.000726)
        dp_long = darcy_weisbach_drop_pa(0.05, 4.0, 82.0, 0.00177, 4.0, 63.99, 0.000726)
        dp_narrow = darcy_weisbach_drop_pa(0.05, 2.0, 16.4, 0.00177, 4.0, 63.99, 0.000726)
        self.assertGreater(dp_long, dp_short)
        self.assertGreater(dp_narrow, dp_short)

    def test_compressible_flow_choked_vs_subsonic_and_pipe_length(self) -> None:
        mdot_choked, is_choked = compressible_orifice_mass_flow(
            p_up_pa=3000.0 * PSI_TO_PASCAL,
            t_up_k=295.0,
            p_down_pa=100.0 * PSI_TO_PASCAL,
            valve_diam_in=1.0,
            pipe_diam_in=1.5,
            pipe_length_ft=16.4,
        )
        mdot_sub, is_sub_choked = compressible_orifice_mass_flow(
            p_up_pa=120.0 * PSI_TO_PASCAL,
            t_up_k=295.0,
            p_down_pa=100.0 * PSI_TO_PASCAL,
            valve_diam_in=1.0,
            pipe_diam_in=1.5,
            pipe_length_ft=16.4,
        )
        mdot_long_pipe, _ = compressible_orifice_mass_flow(
            p_up_pa=3000.0 * PSI_TO_PASCAL,
            t_up_k=295.0,
            p_down_pa=100.0 * PSI_TO_PASCAL,
            valve_diam_in=1.0,
            pipe_diam_in=1.5,
            pipe_length_ft=131.2,
        )
        self.assertTrue(is_choked)
        self.assertFalse(is_sub_choked)
        self.assertGreater(mdot_choked, mdot_sub)
        self.assertGreater(mdot_choked, mdot_long_pipe)

    def test_gas_vessel_polytropic_heating_and_cooling(self) -> None:
        v = GasVessel(volume_m3=5.0, initial_pressure_pa=1200.0 * PSI_TO_PASCAL, ambient_temp_k=295.0)
        p0, t0 = v.pressure_pa, v.temp_k
        v.step(-20.0, 0.5)  # blowdown cools gas and drops pressure
        self.assertLess(v.pressure_pa, p0)
        self.assertLess(v.temp_k, t0)
        t_cool = v.temp_k
        v.step(0.0, 30.0)  # thermal relaxation warms gas back toward ambient
        self.assertGreater(v.temp_k, t_cool)

    def test_bladder_accumulator_gas_law(self) -> None:
        acc = BladderAccumulator(
            total_volume_m3=1.4,
            precharge_pa=2000.0 * PSI_TO_PASCAL,
            initial_pressure_pa=3000.0 * PSI_TO_PASCAL,
            gamma=1.4,
        )
        self.assertAlmostEqual(acc.pressure_psi, 3000.0, delta=1.0)
        acc.add_oil(-0.05)
        self.assertLess(acc.pressure_psi, 3000.0)
        self.assertGreater(acc.pressure_psi, 2000.0)

    def test_absolute_sea_pressure_and_pump_solver(self) -> None:
        p0 = absolute_sea_pressure_pa(0.0)
        p300 = absolute_sea_pressure_pa(300.0)
        self.assertAlmostEqual(p0 / PSI_TO_PASCAL, 14.7, places=2)
        self.assertGreater(p300, p0)
        q_short = solve_pump_system_flow_m3s(120.0 * PSI_TO_PASCAL, 0.05, 0.0, 4.0, 16.4, 0.00177, 5.0, 63.99, 0.000726)
        q_long = solve_pump_system_flow_m3s(120.0 * PSI_TO_PASCAL, 0.05, 0.0, 4.0, 131.2, 0.00177, 5.0, 63.99, 0.000726)
        self.assertGreater(q_short, q_long)


class TestTransientSimulation(unittest.TestCase):
    def test_room_kinematics_geometry_counts(self) -> None:
        geom = build_room_kinematics_geometry()
        self.assertEqual(len(geom["slots"]), 32)
        self.assertEqual(len(geom["tubes"]), 4)

    def test_all_four_scenarios_complete_cleanly(self) -> None:
        full = run_transient_simulation("config/manifest.yaml", scenario="full_salvo")
        self.assertEqual(full["summary"]["rounds_fired"], 8)
        self.assertLess(full["summary"]["total_time_s"], 600.0)
        self.assertGreater(full["summary"]["avg_exit_velocity_ft_s"], 16.0)
        self.assertEqual(full["summary"]["stows_remaining"], 28)
        self.assertGreater(len(full["telemetry"]), 20)
        self.assertGreater(len(full["gantt"]), 20)
        self.assertGreater(len(full["timeline"]), 20)

        prep = run_transient_simulation("config/manifest.yaml", scenario="prep_tube", target_tube=1)
        self.assertEqual(prep["summary"]["rounds_fired"], 0)
        self.assertLess(prep["summary"]["total_time_s"], 120.0)

        fire = run_transient_simulation("config/manifest.yaml", scenario="fire_tube", target_tube=2)
        self.assertEqual(fire["summary"]["rounds_fired"], 1)
        self.assertLess(fire["summary"]["total_time_s"], 120.0)

        reld = run_transient_simulation("config/manifest.yaml", scenario="reload_tube", target_tube=3)
        self.assertEqual(reld["summary"]["stows_remaining"], 31)
        self.assertLess(reld["summary"]["total_time_s"], 200.0)

    def test_physical_constraint_sensitivity(self) -> None:
        base = ConfigManager("config/manifest.yaml")._manifest
        r_base = run_transient_simulation(manifest_override=copy.deepcopy(base), scenario="fire_tube", target_tube=1)

        # Longer, narrower flood pipe must reduce flood flow rate
        mod_pipe = copy.deepcopy(base)
        mod_pipe["pipe_runs"]["flood_header_ft"] = 115.0
        mod_pipe["pipe_runs"]["flood_branch_tube_1_ft"] = 82.0
        mod_pipe["flood_drain"]["flood_pipe_diam_in"] = 2.0
        r_pipe = run_transient_simulation(manifest_override=mod_pipe, scenario="fire_tube", target_tube=1)
        self.assertLess(r_pipe["summary"]["flood_flow_gpm"], r_base["summary"]["flood_flow_gpm"])
        self.assertGreater(r_pipe["summary"]["total_time_s"], r_base["summary"]["total_time_s"])

        # Higher regulated ejection pressure must raise exit velocity and peak G
        mod_eject = copy.deepcopy(base)
        mod_eject["atp"]["max_ejection_pressure_psi"] = 140.0
        r_eject = run_transient_simulation(manifest_override=mod_eject, scenario="fire_tube", target_tube=1)
        self.assertGreater(r_eject["summary"]["avg_exit_velocity_ft_s"], r_base["summary"]["avg_exit_velocity_ft_s"])
        self.assertGreater(r_eject["summary"]["peak_g"], r_base["summary"]["peak_g"])

    def test_three_scene_serialization_with_animation(self) -> None:
        from ui.torpedo_viewer import DEFAULT_STATE, _serialize_three_scene, build_3d_figure

        fig = build_3d_figure(DEFAULT_STATE.copy())
        sim = run_transient_simulation("config/manifest.yaml", scenario="prep_tube", target_tube=1)
        raw = _serialize_three_scene(fig, sim_result=sim, run_id=7)
        data = json.loads(raw)
        self.assertEqual(len(data["anim_meta"]["stows"]), 32)
        self.assertEqual(len(data["anim_meta"]["tubes"]), 4)
        self.assertEqual(data["anim"]["run_id"], 7)
        self.assertGreater(len(data["anim"]["timeline"]), 5)
        # Ensure redundant static combined Stowed Weapons mesh was skipped
        self.assertNotIn("Stowed Weapons", [m["name"] for m in data["meshes"]])


if __name__ == "__main__":
    unittest.main()
