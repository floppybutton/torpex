"""Unit tests for the physics module using the standard library's unittest."""

import math
import unittest
from core import physics


class TestPhysics(unittest.TestCase):
    def test_hydrostatic_pressure_zero_depth(self):
        self.assertEqual(physics.hydrostatic_pressure(0), 0)

    def test_pipe_area_diam_known_value(self):
        area = physics.pipe_area_diam(1)
        self.assertTrue(math.isclose(area, math.pi * (1.0 / 24.0) ** 2, rel_tol=1e-4))

    def test_pressure_drop_pipe_zero_flow(self):
        self.assertEqual(physics.pressure_drop_pipe(0, 2), 0)

    def test_pipe_velocity(self):
        vel = physics.pipe_velocity(158.5, 2)
        self.assertGreater(vel, 0)

    def test_mass_flow(self):
        # 448.831 gpm = 1.0 ft³/s -> 62.43 lb/s for fresh water (62.43 lb/ft³)
        mflow = physics.mass_flow(448.831, 62.43, 2)
        self.assertTrue(math.isclose(mflow, 62.43, rel_tol=1e-3))

    def test_pressure_drop_pipe_gas(self):
        pd = physics.pressure_drop_pipe_gas(158.5, 2, 0.075, 1.22e-5)
        self.assertGreater(pd, 0)


if __name__ == "__main__":
    unittest.main()