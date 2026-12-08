
"""Regression tests for QR Reed–Solomon and codeword encoding."""

from unittest import TestCase

from qr_code.ec.ec_code import Code
from qr_code.ec.rs_code import EC_Code


class TestEncode(TestCase):
    """Verify Reed–Solomon parity generation and error correction."""

    def test_encode(self):
        # using the example from: https://en.wikipedia.org/wiki/QR_code#Error_correction_bytes
        q = EC_Code(26, 19, 7, 2)
        d = bytes.fromhex("41 17 77 77 72 E7 76 96 B6 97 06 56 46 96 12 E6 F7 26 70")
        self.assertEqual(q.generate_ec_bytes(d), bytes.fromhex("AE AD EF 06 97 8F 25"))

    def test_ec(self):
        q = EC_Code(26, 16, 10, 4)
        pl: bytearray = bytearray((x for x in range(16)))
    
        ec = bytearray(q.generate_ec_bytes(bytes(pl)))

        # simluate error vector
        d = pl.copy()
        d[13] += 5
        d[0] += 150
        d[2] += 7
        ec[9] += 5
    
        self.assertEqual(q.decode(bytes(d), bytes(ec)), pl)

    def test_zero_payload_produces_full_length_zero_ec_block(self):
        q = EC_Code(26, 19, 7, 2)

        self.assertEqual(q.generate_ec_bytes(bytes(19)), bytes(7))


class TestQRCodeCodewordEncoding(TestCase):
    """Check QR block interleaving across versions and correction levels."""

    def test_encode_decode_round_trip_across_error_correction_levels(self):
        cases = [(1, level) for level in ("L", "M", "Q", "H")]
        cases.extend([(5, "Q"), (16, "H")])

        for version, ec_level in cases:
            with self.subTest(version=version, ec_level=ec_level):
                code = Code.factory(version, ec_level)
                data = bytes((index * 73 + 11) % 256 for index in range(code.num_data_codewords))

                encoded = code.encode(data)

                self.assertEqual(len(encoded), code.num_codewords)
                self.assertEqual(code.decode(encoded), data)

    def test_all_zero_data_keeps_parity_blocks_at_full_length(self):
        cases = [(1, level) for level in ("L", "M", "Q", "H")]
        cases.extend([(5, "Q"), (16, "H")])

        for version, ec_level in cases:
            with self.subTest(version=version, ec_level=ec_level):
                code = Code.factory(version, ec_level)
                data = bytes(code.num_data_codewords)

                encoded = code.encode(data)

                self.assertEqual(len(encoded), code.num_codewords)
                self.assertEqual(code.decode(encoded), data)