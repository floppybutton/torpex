"""Unit tests for single-weapon hydraulic loader mutex, muzzle modifier, pipe runs, and optimizers."""

from __future__ import annotations

import copy
import unittest

from config.config_manager import ConfigManager
from sim.optimizer import optimize_physical_conditions, optimize_salvo_sequence
from sim.transient import run_transient_simulation


class TestSalvoRealismAndOptimizers(unittest.TestCase):
    def setUp(self) -> None:
        self.base = ConfigManager("config/manifest.yaml")._manifest

    def test_single_weapon_hydraulic_loader_mutex(self) -> None:
        res = run_transient_simulation(manifest_override=copy.deepcopy(self.base), scenario="full_salvo")
        loading_phases = {"TRANSFER_LATERAL", "TRANSFER_LONGITUDINAL", "RAM_IN", "RAM_RETRACT"}
        max_simultaneous = max(
            sum(1 for tb in frame["tubes"] if tb["phase"] in loading_phases)
            for frame in res["timeline"]
        )
        self.assertLessEqual(max_simultaneous, 1)
        self.assertGreater(res["summary"]["hyd_loader_wait_s"], 0.0)
        self.assertEqual(res["summary"]["rounds_fired"], 8)

    def test_muzzle_open_time_modifier_and_min_floor(self) -> None:
        nom = run_transient_simulation(
            manifest_override=copy.deepcopy(self.base), scenario="prep_tube", target_tube=1
        )
        mod_mult = copy.deepcopy(self.base)
        mod_mult["hydraulics"]["muzzle_open_time_modifier"] = 3.0
        r_mult = run_transient_simulation(manifest_override=mod_mult, scenario="prep_tube", target_tube=1)

        mod_floor = copy.deepcopy(self.base)
        mod_floor["hydraulics"]["muzzle_open_min_time_s"] = 12.0
        r_floor = run_transient_simulation(manifest_override=mod_floor, scenario="prep_tube", target_tube=1)

        muzzle_nom = sum(g["duration_s"] for g in nom["gantt"] if g["phase"] == "OPEN_MUZZLE")
        muzzle_mult = sum(g["duration_s"] for g in r_mult["gantt"] if g["phase"] == "OPEN_MUZZLE")
        muzzle_floor = sum(g["duration_s"] for g in r_floor["gantt"] if g["phase"] == "OPEN_MUZZLE")

        self.assertGreater(muzzle_mult, muzzle_nom * 2.2)
        self.assertGreaterEqual(muzzle_floor, 11.8)

    def test_per_tube_pipe_run_length_asymmetry(self) -> None:
        mod = copy.deepcopy(self.base)
        mod["pipe_runs"]["flood_branch_tube_1_ft"] = 200.0
        mod["pipe_runs"]["flood_branch_tube_3_ft"] = 6.5
        res = run_transient_simulation(manifest_override=mod, scenario="full_salvo", record_timeline=False)
        flows = res["summary"]["tube_flood_gpm"]
        self.assertLess(flows[1], flows[3])

    def test_optimize_salvo_sequence_improves_suboptimal_schedule(self) -> None:
        subopt = copy.deepcopy(self.base)
        subopt["system"]["salvo_inter_tube_delay_s"] = 35.0
        subopt["system"]["round_allocation"] = "bias_fast_tubes"
        out = optimize_salvo_sequence(subopt)
        self.assertTrue(out["feasible"])
        self.assertLess(out["best_sim"]["summary"]["total_time_s"], out["baseline"]["total_time_s"])
        self.assertGreater(out["improvement_s"], 10.0)
        # Hardware and pipe runs must remain untouched
        self.assertEqual(out["best_manifest"]["pipe_runs"], subopt["pipe_runs"])
        self.assertEqual(out["best_manifest"]["hydraulics"], subopt["hydraulics"])

    def test_optimize_physical_conditions_respects_fixed_pipe_runs_and_bounds(self) -> None:
        bounds = {
            "flood_drain.flood_pipe_diam_in": (3.0, 6.0),
            "atp.max_ejection_pressure_psi": (50.0, 110.0),
        }
        out = optimize_physical_conditions(
            copy.deepcopy(self.base),
            bounds_override=bounds,
            include_pumps=True,
            max_peak_g=16.0,
        )
        self.assertTrue(out["feasible"])
        self.assertLess(out["best_sim"]["summary"]["total_time_s"], out["baseline"]["total_time_s"])
        self.assertLessEqual(out["best_sim"]["summary"]["peak_g"], 16.05)
        # All 26 pipe run lengths must remain strictly unchanged
        self.assertEqual(out["best_manifest"]["pipe_runs"], self.base["pipe_runs"])
        # Custom bounds honored
        opt_fl_diam = out["best_manifest"]["flood_drain"]["flood_pipe_diam_in"]
        opt_dp = out["best_manifest"]["atp"]["max_ejection_pressure_psi"]
        self.assertTrue(3.0 <= opt_fl_diam <= 6.0)
        self.assertTrue(50.0 <= opt_dp <= 110.0)


if __name__ == "__main__":
    unittest.main()
