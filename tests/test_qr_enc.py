"""Tests for payload encoding, symbol metadata, and image output."""

from unittest import TestCase

import numpy as np

from qr_code.ec.ec_code import Code
from qr_code.build import QRCodeSymbolBuilder
from qr_code.bitstream import BitStream
from qr_code.data import (
    BinaryDataEncoder,
    DataDecoder,
    SimpleStringEncoder,
    UTF8StringEncoder,
)
from qr_code.encoder import QRCodeEncoder
from qr_code.util import ECLevel, QRVersion, VersionCoder


class TestBitStreamCursor(TestCase):
    """Check bitstream cursor state and reset behavior."""

    def test_cursor_starts_at_zero_and_clear_resets_it(self):
        stream = BitStream(b"\x80")

        self.assertEqual(stream.position, 0)
        self.assertEqual(stream.pull_bit(), 1)
        stream.clear()

        self.assertEqual(stream.position, 0)
        self.assertEqual(stream.remaining_bits, 0)


class TestQREncoders(TestCase):
    """Round-trip the supported Latin-1, UTF-8, and binary payloads."""

    def setUp(self):
        self.decoder = DataDecoder()

    def test_byte_mode_segment_uses_expected_mode_count_and_payload_bits(self):
        result = SimpleStringEncoder(escape_backslash=False).encode("A")

        self.assertEqual(result.data[:3], b"\x40\x14\x10")

    def test_simple_string_round_trips_latin1_and_escaped_backslash(self):
        text = "café"
        result = SimpleStringEncoder().encode(text)

        decoded = self.decoder.decode(
            BitStream(result.data), result.version, result.ec_level)

        self.assertEqual(decoded, text)

    def test_utf8_string_round_trips(self):
        text = "QR café 🔒\\"
        result = UTF8StringEncoder().encode(text)

        decoded = self.decoder.decode(
            BitStream(result.data), result.version, result.ec_level,
            unescape_backslash=True,
        )

        self.assertEqual(decoded, text)

    def test_binary_payload_round_trips_without_losing_arbitrary_bytes(self):
        payload = b"\x00\\\xff"
        result = BinaryDataEncoder().encode(payload)

        decoded = self.decoder.decode(
            BitStream(result.data), result.version, result.ec_level,
            unescape_backslash=True,
        )

        self.assertEqual(decoded, payload)


class TestQRCodeSymbolOutput(TestCase):
    """Verify rendered symbols contain correctly ordered metadata."""

    def test_format_information_vertical_copy_uses_lsb_first_order(self):
        ec_level = ECLevel.Q
        code = Code.factory(1, ec_level)
        builder = QRCodeSymbolBuilder(QRVersion(1))
        symbol = builder.encode(code.encode(bytes(code.num_data_codewords)), ec_level)
        
        image = symbol.with_pattern(0).with_function_pattern().with_version_information().as_image()

        modules = ~np.asarray(image.convert("1"), dtype=bool)[4:-4, 4:-4]
        rows = [0, 1, 2, 3, 4, 5, 7, 8]
        expected = [(0x355F >> bit) & 1 for bit in range(8)]
        actual = modules[rows, 8].astype(int).tolist()

        self.assertEqual(actual, expected)

    def test_encoder_main_exports_multiple_pixels_per_module(self):
        image = QRCodeEncoder().encode_text("A")

        self.assertEqual(image.size, (290, 290))

    def test_version_information_uses_standard_bit_order(self):
        for version in (7, 8, 40):
            with self.subTest(version=version):
                qr_version = QRVersion(version)
                ec_level = ECLevel.Q
                code = Code.factory(qr_version, ec_level)
                symbol = QRCodeSymbolBuilder(qr_version).encode(
                    code.encode(bytes(code.num_data_codewords)), ec_level
                )
                symbol.with_pattern(0).with_function_pattern().with_version_information()

                version_bits = symbol._m[:6, -11:-8].flatten()[::-1]
                encoded_version = int(
                    "".join(version_bits.astype(int).astype(str)), 2
                )

                self.assertEqual(VersionCoder().decode(encoded_version), version)
                np.testing.assert_array_equal(
                    symbol._m[-11:-8, :6], symbol._m[:6, -11:-8].T
                )

