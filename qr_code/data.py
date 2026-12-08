
"""QR payload modes, byte-segment encoders, and matching payload decoder.

The implementation supports top-level Byte mode and ECI-wrapped Byte segments;
symbol layout and error correction are handled by other modules.
"""

import abc
from dataclasses import dataclass
from enum import IntEnum

from qr_code.bitstream import BitStream
from qr_code.util import ECLevel, QRVersion

# (version, error-correction level) -> (data codewords, data bits, byte mode capacity (non-ECI)).
QR_TABLE_7 = {
    (1, "L"): (19, 152, 17),
    (1, "M"): (16, 128, 14),
    (1, "Q"): (13, 104, 11),
    (1, "H"): (9, 72, 7),
    (2, "L"): (34, 272, 32),
    (2, "M"): (28, 224, 26),
    (2, "Q"): (22, 176, 20),
    (2, "H"): (16, 128, 14),
    (3, "L"): (55, 440, 53),
    (3, "M"): (44, 352, 42),
    (3, "Q"): (34, 272, 32),
    (3, "H"): (26, 208, 24),
    (4, "L"): (80, 640, 78),
    (4, "M"): (64, 512, 62),
    (4, "Q"): (48, 384, 46),
    (4, "H"): (36, 288, 34),
    (5, "L"): (108, 864, 106),
    (5, "M"): (86, 688, 84),
    (5, "Q"): (62, 496, 60),
    (5, "H"): (46, 368, 44),
    (6, "L"): (136, 1088, 134),
    (6, "M"): (108, 864, 106),
    (6, "Q"): (76, 608, 74),
    (6, "H"): (60, 480, 58),
    (7, "L"): (156, 1248, 154),
    (7, "M"): (124, 992, 122),
    (7, "Q"): (88, 704, 86),
    (7, "H"): (66, 528, 64),
    (8, "L"): (194, 1552, 192),
    (8, "M"): (154, 1232, 152),
    (8, "Q"): (110, 880, 108),
    (8, "H"): (86, 688, 84),
    (9, "L"): (232, 1856, 230),
    (9, "M"): (182, 1456, 180),
    (9, "Q"): (132, 1056, 130),
    (9, "H"): (100, 800, 98),
    (10, "L"): (274, 2192, 271),
    (10, "M"): (216, 1728, 213),
    (10, "Q"): (154, 1232, 151),
    (10, "H"): (122, 976, 119),
    (11, "L"): (324, 2592, 321),
    (11, "M"): (254, 2032, 251),
    (11, "Q"): (180, 1440, 177),
    (11, "H"): (140, 1120, 137),
    (12, "L"): (370, 2960, 367),
    (12, "M"): (290, 2320, 287),
    (12, "Q"): (206, 1648, 203),
    (12, "H"): (158, 1264, 155),
    (13, "L"): (428, 3424, 425),
    (13, "M"): (334, 2672, 331),
    (13, "Q"): (244, 1952, 241),
    (13, "H"): (180, 1440, 177),
    (14, "L"): (461, 3688, 458),
    (14, "M"): (365, 2920, 362),
    (14, "Q"): (261, 2088, 258),
    (14, "H"): (197, 1576, 194),
    (15, "L"): (523, 4184, 520),
    (15, "M"): (415, 3320, 412),
    (15, "Q"): (295, 2360, 292),
    (15, "H"): (223, 1784, 220),
    (16, "L"): (589, 4712, 586),
    (16, "M"): (453, 3624, 450),
    (16, "Q"): (325, 2600, 322),
    (16, "H"): (253, 2024, 250),
    (17, "L"): (647, 5176, 644),
    (17, "M"): (507, 4056, 504),
    (17, "Q"): (367, 2936, 364),
    (17, "H"): (283, 2264, 280),
    (18, "L"): (721, 5768, 718),
    (18, "M"): (563, 4504, 560),
    (18, "Q"): (397, 3176, 394),
    (18, "H"): (313, 2504, 310),
    (19, "L"): (795, 6360, 792),
    (19, "M"): (627, 5016, 624),
    (19, "Q"): (445, 3560, 442),
    (19, "H"): (341, 2728, 338),
    (20, "L"): (861, 6888, 858),
    (20, "M"): (669, 5352, 666),
    (20, "Q"): (485, 3880, 482),
    (20, "H"): (385, 3080, 382),
    (21, "L"): (932, 7456, 929),
    (21, "M"): (714, 5712, 711),
    (21, "Q"): (512, 4096, 509),
    (21, "H"): (406, 3248, 403),
    (22, "L"): (1006, 8048, 1003),
    (22, "M"): (782, 6256, 779),
    (22, "Q"): (568, 4544, 565),
    (22, "H"): (442, 3536, 439),
    (23, "L"): (1094, 8752, 1091),
    (23, "M"): (860, 6880, 857),
    (23, "Q"): (614, 4912, 611),
    (23, "H"): (464, 3712, 461),
    (24, "L"): (1174, 9392, 1171),
    (24, "M"): (914, 7312, 911),
    (24, "Q"): (664, 5312, 661),
    (24, "H"): (514, 4112, 511),
    (25, "L"): (1276, 10208, 1273),
    (25, "M"): (1000, 8000, 997),
    (25, "Q"): (718, 5744, 715),
    (25, "H"): (538, 4304, 535),
    (26, "L"): (1370, 10960, 1367),
    (26, "M"): (1062, 8496, 1059),
    (26, "Q"): (754, 6032, 751),
    (26, "H"): (596, 4768, 593),
    (27, "L"): (1468, 11744, 1465),
    (27, "M"): (1128, 9024, 1125),
    (27, "Q"): (808, 6464, 805),
    (27, "H"): (628, 5024, 625),
    (28, "L"): (1531, 12248, 1528),
    (28, "M"): (1193, 9544, 1190),
    (28, "Q"): (871, 6968, 868),
    (28, "H"): (661, 5288, 658),
    (29, "L"): (1631, 13048, 1628),
    (29, "M"): (1267, 10136, 1264),
    (29, "Q"): (911, 7288, 908),
    (29, "H"): (701, 5608, 698),
    (30, "L"): (1735, 13880, 1732),
    (30, "M"): (1373, 10984, 1370),
    (30, "Q"): (985, 7880, 982),
    (30, "H"): (745, 5960, 742),
    (31, "L"): (1843, 14744, 1840),
    (31, "M"): (1455, 11640, 1452),
    (31, "Q"): (1033, 8264, 1030),
    (31, "H"): (793, 6344, 790),
    (32, "L"): (1955, 15640, 1952),
    (32, "M"): (1541, 12328, 1538),
    (32, "Q"): (1115, 8920, 1112),
    (32, "H"): (845, 6760, 842),
    (33, "L"): (2071, 16568, 2068),
    (33, "M"): (1631, 13048, 1628),
    (33, "Q"): (1171, 9368, 1168),
    (33, "H"): (901, 7208, 898),
    (34, "L"): (2191, 17528, 2188),
    (34, "M"): (1725, 13800, 1722),
    (34, "Q"): (1231, 9848, 1228),
    (34, "H"): (961, 7688, 958),
    (35, "L"): (2306, 18448, 2303),
    (35, "M"): (1812, 14496, 1809),
    (35, "Q"): (1286, 10288, 1283),
    (35, "H"): (986, 7888, 983),
    (36, "L"): (2434, 19472, 2431),
    (36, "M"): (1914, 15312, 1911),
    (36, "Q"): (1354, 10832, 1351),
    (36, "H"): (1054, 8432, 1051),
    (37, "L"): (2566, 20528, 2563),
    (37, "M"): (1992, 15936, 1989),
    (37, "Q"): (1426, 11408, 1423),
    (37, "H"): (1096, 8768, 1093),
    (38, "L"): (2702, 21616, 2699),
    (38, "M"): (2102, 16816, 2099),
    (38, "Q"): (1502, 12016, 1499),
    (38, "H"): (1142, 9136, 1139),
    (39, "L"): (2812, 22496, 2809),
    (39, "M"): (2216, 17728, 2213),
    (39, "Q"): (1582, 12656, 1579),
    (39, "H"): (1222, 9776, 1219),
    (40, "L"): (2956, 23648, 2953),
    (40, "M"): (2334, 18672, 2331),
    (40, "Q"): (1666, 13328, 1663),
    (40, "H"): (1276, 10208, 1273),
}

class ECIModeIndicator(IntEnum):
    """QR mode-indicator values used by the supported payload formats."""

    ECI = 7
    NUMERIC = 1
    ALPHANUMERIC = 2
    BYTE = 4
    KANJI = 8
    STRUCTURED_APPEND = 3
    FNC1_1 = 5
    FNC1_2 = 9

@dataclass
class EncodingResult:
    """Encoded QR data codewords and associated symbol parameters."""

    data: bytes
    version: QRVersion
    ec_level: ECLevel

class QREncoder(abc.ABC):
    """Shared configuration for QR payload encoders."""

    def __init__(self, version: QRVersion | None = None, ec_level: ECLevel = ECLevel.M, escape_backslash: bool = True) -> None:
        """
        Configure a QR payload encoder, that encodes input data into a bitstream suitable as input for error-correction coding.

        :param version: QR version 1-40, or None to choose the smallest version
            that can hold the encoded payload at the selected error-correction level.
        :param ec_level: Error-correction level used for capacity calculation.
        :param escape_backslash: Whether to apply backslash-escaping in ECI-mode payloads.
        """
        super().__init__()
        self._version: QRVersion | None = version
        self._ec_level: ECLevel = ec_level
        self._escape_backslash: bool = escape_backslash
        
class StringEncoder(QREncoder):
    """Base class for encoders that accept strings as input data."""

    @abc.abstractmethod
    def encode(self, s: str) -> EncodingResult:
        """
        Encode a string into QR data codewords.

        If no version was configured, choose the smallest version that fits.
        The result includes the version and error-correction level required by
        the subsequent QR error-correction step.
        """

class DataEncoder(QREncoder):
    """Base class for encoders that accept raw bytes."""

    @abc.abstractmethod
    def encode(self, data: bytes) -> EncodingResult:
        """Encode raw bytes into data codewords and return their symbol settings."""
            
class SimpleStringEncoder(StringEncoder):
    """Encode a Latin-1 string as one top-level QR Byte-mode segment.

    This omits an ECI header, and provided the smallest overhad for text encoding.
    """

    def encode(self, s: str) -> EncodingResult:
        try:
            data: bytes = s.encode("latin-1")
        except UnicodeEncodeError as e:
            raise ValueError("invalid character") from e

        version: QRVersion
        if self._version is None:
            version = self._find_min_version_byte_mode(len(data))
        else:
            if not self._check_version_byte_mode(len(data), self._version):
                raise ValueError("insufficient version")
            version = self._version

        enc: bytes = ByteModeGenerator(version, self._ec_level).encode(data)
        return EncodingResult(enc, version, self._ec_level)

    def _find_min_version_byte_mode(self, payload_len: int) -> QRVersion:
        """Return the smallest version whose Byte-mode capacity fits the payload."""
        for version in range(1, 41):
            # simply lookup the capacity in byte mode
            # (byte mode overhead is 4 + 8 bits = 2 bytes in version <= 9
            # and 4 + 16 bits = 3 bytes else)
            if payload_len <= QR_TABLE_7[((version, self._ec_level))][2]:
                return QRVersion(version)
        raise ValueError("data exceeds maximum length")

    def _check_version_byte_mode(self, payload_len: int, version: QRVersion) -> bool:
        """Return whether ``version`` can hold this Byte-mode payload."""
        return payload_len <= QR_TABLE_7[((version, self._ec_level))][2]

class ECIByteModeEncoder(QREncoder):
    """Shared encoder for a Byte-mode segment embedded by an custom ECI assignment."""

    def __init__(self, eci_designator: int, version: QRVersion | None = None, ec_level: ECLevel = ECLevel.M, escape_backslash: bool = True) -> None:
        """
        Baseclass for generating bitstreams that encode the payload in Byte mode embedded in a ECI mode with customizable
        ECI designator.
        :param eci_designator: The ECI designator to use in the top-level ECI header.
        """
        super().__init__(version, ec_level, escape_backslash)
        self._eci_designator: int = eci_designator

    def _find_min_version_eci(self, payload_len: int) -> QRVersion:
        """Return the smallest version that fits the ECI and Byte-mode headers and payload."""
        eci_designator_bits: int = 8 if self._eci_designator <= 127 else (16 if self._eci_designator <= 16383 else 24)
        payload_bits: int = payload_len * 8
        for version in range(1, 41):
            # ECI: 4 + 8 bits (supporting only 8-bit ECI designators)
            # + byte mode indicator (4 bits) = 16 bits
            # byte (character) count indicator: 8 bits (version 1-9) or 16 bits (version 10-40)
            # (+ optional 4 bits terminator, if space remains)
            header_bits: int = (8 if version <= 9 else 24) + eci_designator_bits
            total_bits: int = header_bits + payload_bits
            if total_bits <= QR_TABLE_7[(version, self._ec_level)][1]:
                return QRVersion(version)
        raise ValueError("data exceeds maximum length")

    def _check_version_eci(self, payload_len: int, version: QRVersion) -> bool:
        """Return whether ``version`` can hold the ECI and Byte-mode payload."""
        eci_designator_bits: int = 8 if self._eci_designator <= 127 else (16 if self._eci_designator <= 16383 else 24)
        payload_bits: int = payload_len * 8
        header_bits: int = (8 if version <= 9 else 24) + eci_designator_bits
        total_bits: int = header_bits + payload_bits
        return total_bits <= QR_TABLE_7[(version, self._ec_level)][1]

    def _encode(self, data: bytes) -> EncodingResult:
        payload: bytes = data
        if self._escape_backslash:
            payload = payload.replace(b"\\", b"\\\\")

        version: QRVersion
        if self._version is None:
            version = self._find_min_version_eci(len(payload))
        else:
            if not self._check_version_eci(len(payload), self._version):
                raise ValueError("insufficient version")
            version = self._version
        enc: bytes = ECIByteModeGenerator(self._eci_designator, version, self._ec_level).encode(data)
        return EncodingResult(enc, version, self._ec_level)

class UTF8StringEncoder(StringEncoder, ECIByteModeEncoder):
    """Encode a Unicode string as UTF-8 in one ECI 26 Byte-mode segment."""

    def __init__(self, version: QRVersion | None = None, ec_level: ECLevel = ECLevel.M, escape_backslash: bool = True) -> None:
        super().__init__(26, version, ec_level, escape_backslash)

    def encode(self, s: str) -> EncodingResult:
        return self._encode(s.encode("utf-8"))

class BinaryDataEncoder(DataEncoder, ECIByteModeEncoder):
    """
    Encoder for generating a bitstream that contains the input data as raw bytes
    """
    def __init__(self, version: QRVersion | None = None, ec_level: ECLevel = ECLevel.M, escape_backslash: bool = True) -> None:
        super().__init__(899, version, ec_level, escape_backslash)

    def encode(self, data: bytes) -> EncodingResult:
        return self._encode(data)


class PayloadGenerator(abc.ABC):
    """
    Class implementing QR-code bitstream generation. Currently supports only Byte Mode and ECI mode with embedded Byte Mode.
    """

    def __init__(self, version: QRVersion, ec_level: ECLevel) -> None:
        self._version: QRVersion = version
        self._stream: BitStream = BitStream()
        self._bit_capacity: int = QR_TABLE_7[(version, ec_level)][1]
        self._byte_capacity: int = QR_TABLE_7[(version, ec_level)][0]

    @abc.abstractmethod
    def encode(self, data: bytes) -> bytes:
        """Encode the payload and return data codewords, before error correction."""

    def _write_byte_segment(self, data: bytes):
        self._stream.put_bits(ECIModeIndicator.BYTE, 4)
        self._stream.put_bits(len(data), 8 if self._version <= 9 else 16)
        self._stream.put_bytes(data)

    def _write_eci_header(self, eci_designator: int):
        self._stream.put_bits(ECIModeIndicator.ECI, 4)
        self._stream.put_eci_designator(eci_designator)  # variable length (1-3 bytes)

    def _finalize(self) -> bytes:
        """Add a terminator, byte alignment, and alternating QR pad codewords."""
        written_bits: int = len(self._stream)
        terminator_len: int = min(4, self._bit_capacity - written_bits)  # append up to 4 terminator bits
        self._stream.put_bits(0, terminator_len)
        self._stream.put_bits(0, -len(self._stream) % 8)

        data: bytearray = bytearray(self._stream.to_bytes())
        data.extend(self._generate_padding(self._byte_capacity - len(data)))  # append padding to symbol data capacity
        self._stream.clear()  # reset
        return bytes(data)

    def _generate_padding(self, num_bytes: int) -> bytes:
        pattern: bytes = b'\xec\x11'
        # repeat the 2-byte pattern enough times to cover num_bytes, then slice
        return (pattern * ((num_bytes // 2) + 1))[:num_bytes]

class ByteModeGenerator(PayloadGenerator):
    """Class for encoding the data as single and top-level Byte mode segment"""
    def encode(self, data: bytes) -> bytes:
        self._write_byte_segment(data)
        return self._finalize()

class ECIByteModeGenerator(PayloadGenerator):
    """Class for encoding the data as single Byte mode segment embedded in a customizable top-level ECI mode"""
    def __init__(self, eci_designator: int, version: QRVersion, ec_level: ECLevel) -> None:
        super().__init__(version, ec_level)
        self._eci_designator: int = eci_designator

    def encode(self, data: bytes) -> bytes:
        self._write_eci_header(self._eci_designator)
        self._write_byte_segment(data)
        return self._finalize()

class DataDecoder:
    """Parse supported Byte-mode and ECI Byte-mode data codewords."""

    def decode(self, bs: BitStream, version: QRVersion, ec_level: ECLevel, unescape_backslash: bool = False) -> str | bytes:
        """
        Decodes the bitstream of a QR-code as it may result from the error correction. Supports decoding bitstreams containing either (single, top-level) Byte mode segments,
        which can only contain Latin-1 encoded strings or or Byte mode segments embedded in a UTF-8/binary data ECI header.
        The return type depends on whether a string or binary data was decoded.

        :param bs: The complete bitstream (with optional padding) resulting from the error-correction processing of a QR-code symbol.
        :param version: The version of the QR-code symbol of this bitstream (needed for padding/capacity calculation).
        :param ec_level: The error correction level of the QR-code symbol of this bitstream (needed for padding/capacity calculation).
        :param unescape_backslash: Whether the encoder backslash-escaped any ECI payload.
        :return: The decoded string, if either Latin-1 or UTF-8 string was decoded, the decoded binary data else
        """
        bit_capacity: int = QR_TABLE_7[(version, ec_level)][1]  # needed to determine end/padding

        mode_raw: int = bs.pull_bits(4)
        try:
            mode: ECIModeIndicator = ECIModeIndicator(mode_raw)
        except ValueError as e:
            raise ValueError("invalid ECI mode") from e

        payload: bytearray = bytearray()
        payload_len: int

        if mode is ECIModeIndicator.BYTE:
            # read simple byte mode latin-1 string
            payload_len: int = bs.pull_bits(8 if version <= 9 else 16)
            payload.extend(bs.pull_bytes(payload_len))
            s: str = payload.decode("latin-1")  # not expecting to raise exceptions, since every byte is valid in latin-1
            return s
        
        elif mode is ECIModeIndicator.ECI:
            # read ECI header
            eci_designator: int = bs.pull_eci_designator()  # top-level ECI designator, 8-24 bits

            # read segments
            while bs.remaining_bits >= 4:  # terminator is up to 4 zero bits (may be abbreviated), segment header is at least 12 bits
                if bs.position == bit_capacity:  # reached exactly the bit capacity, terminator is omitted
                    break
                raw_mode: int = bs.pull_bits(4)
                if raw_mode == 0:  # terminator
                    break
                try:
                    segment_mode: ECIModeIndicator = ECIModeIndicator(raw_mode)
                except ValueError as e:
                    raise ValueError("invalid ECI mode") from e
                
                if segment_mode is not ECIModeIndicator.BYTE:  # support only byte mode
                    raise ValueError(f"unsupported segment type '{segment_mode.name}'")
                payload_len = bs.pull_bits(8 if version <= 9 else 16)
                payload.extend(bs.pull_bytes(payload_len))  # read segment payload

            # decode
            if unescape_backslash:
                payload = payload.replace(b"\\\\", b"\\")
            match eci_designator:
                case 26:  # utf-8
                    try:
                        s: str = payload.decode("utf-8")
                    except UnicodeDecodeError as e:
                        raise ValueError("error decoding UTF-8 string") from e
                    return s
                case 899:  # raw bytes
                    return bytes(payload)
                case _:
                    raise ValueError(f"unsupported ECI designator '{eci_designator}'")
        else:
            # do not support numeric/Kanji, etc
            raise ValueError(f"unsupported mode '{mode.name}'")
