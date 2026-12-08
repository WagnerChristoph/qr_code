"""QR version, error-correction, metadata, and capacity definitions."""

import itertools
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import ClassVar

import numpy as np


class QRVersion(IntEnum):
    """QR symbol version, from 1 through 40."""

    # due do static type checking, cannot use dynamic (functional API) enum
    V1 = 1
    V2 = 2
    V3 = 3
    V4 = 4
    V5 = 5
    V6 = 6
    V7 = 7
    V8 = 8
    V9 = 9
    V10 = 10
    V11 = 11
    V12 = 12
    V13 = 13
    V14 = 14
    V15 = 15
    V16 = 16
    V17 = 17
    V18 = 18
    V19 = 19
    V20 = 20
    V21 = 21
    V22 = 22
    V23 = 23
    V24 = 24
    V25 = 25
    V26 = 26
    V27 = 27
    V28 = 28
    V29 = 29
    V30 = 30
    V31 = 31
    V32 = 32
    V33 = 33
    V34 = 34
    V35 = 35
    V36 = 36
    V37 = 37
    V38 = 38
    V39 = 39
    V40 = 40

    @property
    def modules(self) -> int:
        """Returns the number of modules per side for this QR-code version."""
        return 17 + 4 * self.value


class ECLevel(StrEnum):
    """QR error-correction level and its format-information bit value."""


    M = "M"
    L = "L"
    H = "H"
    Q = "Q"

    # convert to encoding used in the format information
    def to_bits(self) -> int:
        return _EC_LEVEL_TO_BITS[self]

    # get EC level from bits used in the format information
    @classmethod
    def from_bits(cls, bits: int) -> ECLevel:
        try:
            return _BITS_TO_EC_LEVEL[bits]
        except KeyError as e:
            raise ValueError("invalid error correction bitsequence")

_EC_LEVEL_TO_BITS: dict[ECLevel, int] = {
    ECLevel.M: 0b00,
    ECLevel.L: 0b01,
    ECLevel.H: 0b10,
    ECLevel.Q: 0b11
}
# reverse
_BITS_TO_EC_LEVEL: dict[int, ECLevel] = {bits: level for level, bits in _EC_LEVEL_TO_BITS.items()}

class FormatCoder:
    """Encode and error-tolerantly decode QR format information."""


    _LUT: np.ndarray = np.array([
            0b000000000000000,
            0b000010100110111,
            0b000101001101110,
            0b000111101011001,
            0b001000111101011,
            0b001010011011100,
            0b001101110000101,
            0b001111010110010,
            0b010001111010110,
            0b010011011100001,
            0b010100110111000,
            0b010110010001111,
            0b011001000111101,
            0b011011100001010,
            0b011100001010011,
            0b011110101100100,
            0b100001010011011,
            0b100011110101100,
            0b100100011110101,
            0b100110111000010,
            0b101001101110000,
            0b101011001000111,
            0b101100100011110,
            0b101110000101001,
            0b110000101001101,
            0b110010001111010,
            0b110101100100011,
            0b110111000010100,
            0b111000010100110,
            0b111010110010001,
            0b111101011001000,
            0b111111111111111])



    def encode(self, ec_level: ECLevel, pattern: int) -> int:
        d: int = ((ec_level.to_bits() & 0x03) << 3) | (pattern & 0x07)
        return self._LUT[d] ^ 0x5412

    def decode(self, c: int) -> tuple[ECLevel, int]:
        c ^= 0x5412  # unmask
        # return index (=databits) of closest codeword
        d: np.ndarray = np.bitwise_count(c ^ self._LUT)  # calculate number of bit differences as popcount of xor
        if np.min(d) > 3:  # max 3 errors can be corrected
            raise ValueError("invalid format sequence")
        v: int = int(np.argmin(d))
        raw_ec_level: int = (v & 0x18) >> 3
        if not (0 <= raw_ec_level <= 3):
            raise ValueError("invalid error correction level")
        raw_pattern_idx: int = v & 0x07
        if not (0 <= raw_pattern_idx <= 7):
            raise ValueError("invalid pattern index")
        return ECLevel.from_bits(raw_ec_level), raw_pattern_idx

class VersionCoder:
    """Encode and error-tolerantly decode QR version information."""

    _LUT: np.ndarray = np.array([
            0b000111110010010100,
            0b001000010110111100,
            0b001001101010011001,
            0b001010010011010011,
            0b001011101111110110,
            0b001100011101100010,
            0b001101100001000111,
            0b001110011000001101,
            0b001111100100101000,
            0b010000101101111000,
            0b010001010001011101,
            0b010010101000010111,
            0b010011010100110010,
            0b010100100110100110,
            0b010101011010000011,
            0b010110100011001001,
            0b010111011111101100,
            0b011000111011000100,
            0b011001000111100001,
            0b011010111110101011,
            0b011011000010001110,
            0b011100110000011010,
            0b011101001100111111,
            0b011110110101110101,
            0b011111001001010000,
            0b100000100111010101,
            0b100001011011110000,
            0b100010100010111010,
            0b100011011110011111,
            0b100100101100001011,
            0b100101010000101110,
            0b100110101001100100,
            0b100111010101000001,
            0b101000110001101001])

    def encode(self, version: int) -> int:
        if not (7 <= version <= 40):
            raise ValueError("invalid version")
        return self._LUT[version - 7]

    def decode(self, c: int) -> int:
        # return index (=databits) of closest codeword
        d: np.ndarray = np.bitwise_count(c ^self._LUT)  # calculate number of bit differences as popcount of xor
        if np.min(d) > 3:  # max 3 errors can be corrected
            raise ValueError("invalid version sequence")
        return int(np.argmin(d)) + 7



class AlignmentPatterns:
    """Provide standard alignment-pattern center coordinates by version."""

    # table of alignment pattern center positions
    # indexed by version, a list of row/column alignment pattern center coordinates
    # note: the total number of patterns per version is k^2 - 3 with k being the number of coordinates for that version
    # as the 3 alignment patterns are always blocked by the finder patterns

    _LUT: list[list[int]] = [[],  # version 0: invalid, but present for indexing
            [],  # version 1
            [6, 18],
            [6, 22],
            [6, 26],
            [6, 30],
            [6, 34],
            [6, 22, 38],
            [6, 24, 42],
            [6, 26, 46],
            [6, 28, 50],
            [6, 30, 54],
            [6, 32, 58],
            [6, 34, 62],
            [6, 26, 46, 66],
            [6, 26, 48, 70],
            [6, 26, 50, 74],
            [6, 30, 54, 78],
            [6, 30, 56, 82],
            [6, 30, 58, 86],
            [6, 34, 62, 90],
            [6, 28, 50, 72, 94],
            [6, 26, 50, 74, 98],
            [6, 30, 54, 78, 102],
            [6, 28, 54, 80, 106],
            [6, 32, 58, 84, 110],
            [6, 30, 58, 86, 114],
            [6, 34, 62, 90, 118],
            [6, 26, 50, 74, 98, 122],
            [6, 30, 54, 78, 102, 126],
            [6, 26, 52, 78, 104, 130],
            [6, 30, 56, 82, 108, 134],
            [6, 34, 60, 86, 112, 138],
            [6, 30, 58, 86, 114, 142],
            [6, 34, 62, 90, 118, 146],
            [6, 30, 54, 78, 102, 126, 150],
            [6, 24, 50, 76, 102, 128, 154],
            [6, 28, 54, 80, 106, 132, 158],
            [6, 32, 58, 84, 110, 136, 162],
            [6, 26, 54, 82, 110, 138, 166],
            [6, 30, 58, 86, 114, 142, 170]]  # version 40

    # generate the coordinates of the alignment patterns' centers for a given version,
    # returning as (N, 2)-shaped 2D array, where every row is the (column, row) (or swapped, since symmetric) of a single alignment pattern
    @classmethod
    def gen_alignment_centers(cls, version: int):
        if not (1 <= version <= 40):
            raise ValueError("invalid version")
        center_rc: list[int] = cls._LUT[version]
        if not center_rc:
            return np.array([])
        # the alignment patterns are positioned symetrically to the top-left to bottom-right diagonal,
        # therefore we can generate all center coordinates as the cartesian products (all possible combinations)
        # of the row/column coordinates in the form of a 2D coordinate grid (shape: (2^k, 2))
        ccs = np.array(list(itertools.product(center_rc, repeat=2)))
        # note: alternatively something like:
        # np.stack(np.meshgrid([6, 22, 38], [6, 22, 38]), axis=-1).reshape(-1, 2)

        # mask out aligment pattern positions occupied by the 3 finder patterns,
        # at the 3 corners (depends on the fixed iteration order of the cartesian product)
        ma = np.ones(ccs.shape[0], dtype=bool)
        ma[0] = 0  # top-left
        ma[len(center_rc) -1] = 0  # bottom-left (first x value and last y value)
        ma[ccs.shape[0] - len(center_rc)] = 0  # top-right (last x value and first y value)
        ccs = ccs[ma]
        if ccs.shape[0] != len(center_rc)**2 - 3:
            raise ValueError("alignment pattern generation error")
        return ccs


# specification/stats of QR code symbols of a specific size/version
@dataclass
class QRCodeSymSpecs:
    """Derived module and codeword capacities for a QR symbol version."""

    # number of function pattern modules (finder/alignment/timing patterns) per version
    _TAB: ClassVar[list[int]] = [
        0,  # version 0: dummy
        202,
        235,
        243,
        251,
        259,
        267,
        390,
        398,
        406,
        414,
        422,
        430,
        438,
        611,
        619,
        627,
        635,
        643,
        651,
        659,
        882,
        890,
        898,
        906,
        914,
        922,
        930,
        1203,
        1211,
        1219,
        1227,
        1235,
        1243,
        1251,
        1574,
        1582,
        1590,
        1598,
        1606,
        1614]  # version 40

    version: int
    no_modules_per_side: int = field(init=False)  # number of modules/side
    no_function_modules: int = field(init=False)  # number of function pattern modules
    no_format_version_modules: int = field(init=False)  # number of format and version information modules
    no_data_modules: int = field(init=False)  # number of data modules (modules for encoding data/ec codewords)
    data_codewords_capacity: int = field(init=False)  # capacity of data/ec codewords
    remainder_bits: int = field(init=False)  # number of remainder bits


    def __post_init__(self):
        v: int = self.version
        if not(1 <= v <= 40):
            raise ValueError("invalid version")

        # derive most fields through calculation
        self.no_modules_per_side = 17 + 4 * v
        self.no_function_modules = self._TAB[v]  # lookup
        self.no_format_version_modules = 31 if v <= 6 else 67
        self.no_data_modules = self.no_modules_per_side**2 - self.no_function_modules - self.no_format_version_modules
        self.data_codewords_capacity = self.no_data_modules // 8
        self.remainder_bits = self.no_data_modules % 8


