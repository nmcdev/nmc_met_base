import unittest

import numpy as np

from nmc_met_base.moisture import cal_ivt


class IVTTests(unittest.TestCase):
    def setUp(self):
        self.lon = np.array([100., 101., 102., 103.])
        self.lat = np.array([30., 31.])
        self.lev = np.array([1000., 900., 800.])
        self.field = np.ones((3, 2, 4))

    def test_single_level_field_does_not_match_pressure_axis(self):
        field = self.field[:1]
        with self.assertRaisesRegex(ValueError, 'q.*nlev'):
            cal_ivt(field, field, field, self.lon, self.lat, self.lev)

    def test_surface_pressure_has_no_level_axis(self):
        with self.assertRaisesRegex(ValueError, 'surf_pres'):
            cal_ivt(self.field, self.field, self.field, self.lon, self.lat,
                    self.lev, surf_pres=self.field)

    def test_constant_wind_on_non_square_grid(self):
        east, north = cal_ivt(self.field, self.field, -self.field,
                              self.lon, self.lat, self.lev)
        self.assertEqual(east.shape, (2, 4))
        expected = 200 * 0.1 / 9.8
        np.testing.assert_allclose(east, expected)
        np.testing.assert_allclose(north, -expected)
