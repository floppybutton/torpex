"""Integration tests for the simulation engine."""

import os
import sys
# Ensure the repository root is in the import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)))
from sim.engine import run


import unittest


class TestEngine(unittest.TestCase):
    def test_engine_output_keys(self):
        # Use the repository's manifest
        result = run("config/manifest.yaml", flow_gpm=158.5)
        expected_keys = {
            "ambient_pressure_psi",
            "pipe_area_ft2",
            "pressure_drop_psi",
            "flow_gpm",
            "tube_volume_ft3",
            "tube_mass_lb",
            "tank_volume_ft3",
            "tank_pressure_psi",
            "pipe_operating_pressure_psi",
        }
        self.assertEqual(set(result.keys()), expected_keys)
        self.assertEqual(result["flow_gpm"], 158.5)
