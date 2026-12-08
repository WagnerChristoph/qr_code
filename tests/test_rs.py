"""Tests for finite-field and polynomial arithmetic primitives."""

from unittest import TestCase

from qr_code.ec.rs_math import GF2n, BinPoly
import numpy as np


class Test_GF(TestCase):
    """Check Galois-field arithmetic used by QR error correction."""

    def test_mul(self):
        aes_field = GF2n(0x11B, 3)
        self.assertEqual(aes_field.mul_fast(0x57, 0x83), 0xC1)
        self.assertEqual(aes_field.mul(0x57, 0x83), 0xC1)

    def test_inv_eea(self):
        aes_field = GF2n(0x11B, 3)
        self.assertEqual(aes_field.mul_fast(aes_field.inverse(0x57), 0x57), 1)

    
    def test_inv(self):
        aes_field = GF2n(0x11B, 3)
        self.assertTrue(all(map(lambda l: l == 1,
                                (aes_field.mul_fast(k, aes_field.inverse(k)) for k in range(1, 256)))))

    def test_exp1(self):
        qr_field  = GF2n(285, 2)
        self.assertEqual(qr_field.g_pow(25), 3)

    def test_exp2(self):
        qr_field  = GF2n(285, 2)
        # verify multiplication through addition on exponents
        self.assertEqual(qr_field.mul(3, 116), qr_field.g_pow((qr_field.g_log(3) + qr_field.g_log(116)) % 255))

class Test_Poly(TestCase):
    """Check polynomial operations over GF(2^8)."""

    def test_lagrange(self):
        qr_field  = GF2n(285, 2)
        lr = BinPoly.lagrange(np.array([[2, 4], [5, 3], [1, 7]]), qr_field)
        self.assertEqual(lr(2), 4)

    def test_polydiv(self):
        qr_field  = GF2n(285, 2)
        a = BinPoly(qr_field, [3, 1, 4, 5])
        b = BinPoly(qr_field, [1, 2])
        c, d = divmod(a, b)
        self.assertEqual(a, b * c + d)
