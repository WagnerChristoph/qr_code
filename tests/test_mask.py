"""Tests for QR data-mask penalty rules."""

from unittest import TestCase

import numpy as np

from qr_code.geom import QRGeom
from qr_code.util import QRVersion


class TestMaskPenalties(TestCase):
    """Verify the run-pattern and dark-module mask penalty calculations."""

    def setUp(self):
        self.mask = QRGeom(QRVersion(1)).get_data_mask()

    def test_penalty3_checks_light_runs_on_both_sides(self):
        before_pattern = np.array(
            [False] * 4 + [True, False, True, True, True, False, True],
            dtype=bool,
        )
        after_pattern = np.array(
            [True, False, True, True, True, False, True] + [False] * 4,
            dtype=bool,
        )

        self.assertEqual(self.mask._mask_penalty3_line(before_pattern), 40)
        self.assertEqual(self.mask._mask_penalty3_line(after_pattern), 40)

    def test_penalty4_uses_actual_dark_module_percentage(self):
        balanced = np.zeros((10, 10), dtype=bool)
        balanced.flat[:50] = True
        five_percent_off = np.zeros((10, 10), dtype=bool)
        five_percent_off.flat[:55] = True

        self.assertEqual(self.mask._mask_penalty4(balanced), 0)
        self.assertEqual(self.mask._mask_penalty4(five_percent_off), 10)
