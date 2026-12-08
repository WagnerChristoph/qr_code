

"""QR-version-specific Reed–Solomon block layouts and codeword interleaving."""

import itertools
from dataclasses import InitVar, dataclass, field
from typing import Iterator, Literal, Self

from qr_code.ec.rs_code import EC_Code
from qr_code.util import ECLevel

# code specification, where the values are:
# total number of codewords, ec codewords, list of (number of data blocks, triplet describing the code used for the data blocks)
_CODE_SPEC: dict[tuple[int|str, Literal["L", "M", "Q", "H"]], tuple[int, int, list[tuple[int, tuple[int, int, int]]]]] = {
    (1, 'L'): (26, 7, [(1, (26, 19, 2))]),
    (1, 'M'): (26, 10, [(1, (26, 16, 4))]),
    (1, 'Q'): (26, 13, [(1, (26, 13, 6))]),
    (1, 'H'): (26, 17, [(1, (26, 9, 8))]),
    (2, 'L'): (44, 10, [(1, (44, 34, 4))]),
    (2, 'M'): (44, 16, [(1, (44, 28, 8))]),
    (2, 'Q'): (44, 22, [(1, (44, 22, 11))]),
    (2, 'H'): (44, 28, [(1, (44, 16, 14))]),
    (3, 'L'): (70, 15, [(1, (70, 55, 7))]),
    (3, 'M'): (70, 26, [(1, (70, 44, 13))]),
    (3, 'Q'): (70, 36, [(2, (35, 17, 9))]),
    (3, 'H'): (70, 44, [(2, (35, 13, 11))]),
    (4, 'L'): (100, 20, [(1, (100, 80, 10))]),
    (4, 'M'): (100, 36, [(2, (50, 32, 9))]),
    (4, 'Q'): (100, 52, [(2, (50, 24, 13))]),
    (4, 'H'): (100, 64, [(4, (25, 9, 8))]),
    (5, 'L'): (134, 26, [(1, (134, 108, 13))]),
    (5, 'M'): (134, 48, [(2, (67, 43, 12))]),
    (5, 'Q'): (134, 72, [(2, (33, 15, 9)), (2, (34, 16, 9))]),
    (5, 'H'): (134, 88, [(2, (33, 11, 11)), (2, (34, 12, 11))]),
    (6, 'L'): (172, 36, [(2, (86, 68, 9))]),
    (6, 'M'): (172, 64, [(4, (43, 27, 8))]),
    (6, 'Q'): (172, 96, [(4, (43, 19, 12))]),
    (6, 'H'): (172, 112, [(4, (43, 15, 14))]),
    (7, 'L'): (196, 40, [(2, (98, 78, 10))]),
    (7, 'M'): (196, 72, [(4, (49, 31, 9))]),
    (7, 'Q'): (196, 108, [(2, (32, 14, 9)), (4, (33, 15, 9))]),
    (7, 'H'): (196, 130, [(4, (39, 13, 13)), (1, (40, 14, 13))]),
    (8, 'L'): (242, 48, [(2, (121, 97, 12))]),
    (8, 'M'): (242, 88, [(2, (60, 38, 11)), (2, (61, 39, 11))]),
    (8, 'Q'): (242, 132, [(4, (40, 18, 11)), (2, (41, 19, 11))]),
    (8, 'H'): (242, 156, [(4, (40, 14, 13)), (2, (41, 15, 13))]),
    (9, 'L'): (292, 60, [(2, (146, 116, 15))]),
    (9, 'M'): (292, 110, [(3, (58, 36, 11)), (2, (59, 37, 11))]),
    (9, 'Q'): (292, 160, [(4, (36, 16, 10)), (4, (37, 17, 10))]),
    (9, 'H'): (292, 192, [(4, (36, 12, 12)), (4, (37, 13, 12))]),
    (10, 'L'): (346, 72, [(2, (86, 68, 9)), (2, (87, 69, 9))]),
    (10, 'M'): (346, 130, [(4, (69, 43, 13)), (1, (70, 44, 13))]),
    (10, 'Q'): (346, 192, [(6, (43, 19, 12)), (2, (44, 20, 12))]),
    (10, 'H'): (346, 224, [(6, (43, 15, 14)), (2, (44, 16, 14))]),
    (11, 'L'): (404, 80, [(4, (101, 81, 10))]),
    (11, 'M'): (404, 150, [(1, (80, 50, 15)), (4, (81, 51, 15))]),
    (11, 'Q'): (404, 224, [(4, (50, 22, 14)), (4, (51, 23, 14))]),
    (11, 'H'): (404, 264, [(3, (36, 12, 12)), (8, (37, 13, 12))]),
    (12, 'L'): (466, 96, [(2, (116, 92, 12)), (2, (117, 93, 12))]),
    (12, 'M'): (466, 176, [(6, (58, 36, 11)), (2, (59, 37, 11))]),
    (12, 'Q'): (466, 260, [(4, (46, 20, 13)), (6, (47, 21, 13))]),
    (12, 'H'): (466, 308, [(7, (42, 14, 14)), (4, (43, 15, 14))]),
    (13, 'L'): (532, 104, [(4, (133, 107, 13))]),
    (13, 'M'): (532, 198, [(8, (59, 37, 11)), (1, (60, 38, 11))]),
    (13, 'Q'): (532, 288, [(8, (44, 20, 12)), (4, (45, 21, 12))]),
    (13, 'H'): (532, 352, [(12, (33, 11, 11)), (4, (34, 12, 11))]),
    (14, 'L'): (581, 120, [(3, (145, 115, 15)), (1, (146, 116, 15))]),
    (14, 'M'): (581, 216, [(4, (64, 40, 12)), (5, (65, 41, 12))]),
    (14, 'Q'): (581, 320, [(11, (36, 16, 10)), (5, (37, 17, 10))]),
    (14, 'H'): (581, 384, [(11, (36, 12, 12)), (5, (37, 13, 12))]),
    (15, 'L'): (655, 132, [(5, (109, 87, 11)), (1, (110, 88, 11))]),
    (15, 'M'): (655, 240, [(5, (65, 41, 12)), (5, (66, 42, 12))]),
    (15, 'Q'): (655, 360, [(5, (54, 24, 15)), (7, (55, 25, 15))]),
    (15, 'H'): (655, 432, [(11, (36, 12, 12)), (7, (37, 13, 12))]),
    (16, 'L'): (733, 144, [(5, (122, 98, 12)), (1, (123, 99, 12))]),
    (16, 'M'): (733, 280, [(7, (73, 45, 14)), (3, (74, 46, 14))]),
    (16, 'Q'): (733, 408, [(15, (43, 19, 12)), (2, (44, 20, 12))]),
    (16, 'H'): (733, 480, [(3, (45, 15, 15)), (13, (46, 16, 15))]),
    (17, 'L'): (815, 168, [(1, (135, 107, 14)), (5, (136, 108, 14))]),
    (17, 'M'): (815, 308, [(10, (74, 46, 14)), (1, (75, 47, 14))]),
    (17, 'Q'): (815, 448, [(1, (50, 22, 14)), (15, (51, 23, 14))]),
    (17, 'H'): (815, 532, [(2, (42, 14, 14)), (17, (43, 15, 14))]),
    (18, 'L'): (901, 180, [(5, (150, 120, 15)), (1, (151, 121, 15))]),
    (18, 'M'): (901, 338, [(9, (69, 43, 13)), (4, (70, 44, 13))]),
    (18, 'Q'): (901, 504, [(17, (50, 22, 14)), (1, (51, 23, 14))]),
    (18, 'H'): (901, 588, [(2, (42, 14, 14)), (19, (43, 15, 14))]),
    (19, 'L'): (991, 196, [(3, (141, 113, 14)), (4, (142, 114, 14))]),
    (19, 'M'): (991, 364, [(3, (70, 44, 13)), (11, (71, 45, 13))]),
    (19, 'Q'): (991, 546, [(17, (47, 21, 13)), (4, (48, 22, 13))]),
    (19, 'H'): (991, 650, [(9, (39, 13, 13)), (16, (40, 14, 13))]),
    (20, 'L'): (1085, 224, [(3, (135, 107, 14)), (5, (136, 108, 14))]),
    (20, 'M'): (1085, 416, [(3, (67, 41, 13)), (13, (68, 42, 13))]),
    (20, 'Q'): (1085, 600, [(15, (54, 24, 15)), (5, (55, 25, 15))]),
    (20, 'H'): (1085, 700, [(15, (43, 15, 14)), (10, (44, 16, 14))]),
    (21, 'L'): (1156, 224, [(4, (144, 116, 14)), (4, (145, 117, 14))]),
    (21, 'M'): (1156, 442, [(17, (68, 42, 13))]),
    (21, 'Q'): (1156, 644, [(17, (50, 22, 14)), (6, (51, 23, 14))]),
    (21, 'H'): (1156, 750, [(19, (46, 16, 15)), (6, (47, 17, 15))]),
    (22, 'L'): (1258, 252, [(2, (139, 111, 14)), (7, (140, 112, 14))]),
    (22, 'M'): (1258, 476, [(17, (74, 46, 14))]),
    (22, 'Q'): (1258, 690, [(7, (54, 24, 15)), (16, (55, 25, 15))]),
    (22, 'H'): (1258, 816, [(34, (37, 13, 12))]),
    (23, 'L'): (1364, 270, [(4, (151, 121, 15)), (5, (152, 122, 15))]),
    (23, 'M'): (1364, 504, [(4, (75, 47, 14)), (14, (76, 48, 14))]),
    (23, 'Q'): (1364, 750, [(11, (54, 24, 15)), (14, (55, 25, 15))]),
    (23, 'H'): (1364, 900, [(16, (45, 15, 15)), (14, (46, 16, 15))]),
    (24, 'L'): (1474, 300, [(6, (147, 117, 15)), (4, (148, 118, 15))]),
    (24, 'M'): (1474, 560, [(6, (73, 45, 14)), (14, (74, 46, 14))]),
    (24, 'Q'): (1474, 810, [(11, (54, 24, 15)), (16, (55, 25, 15))]),
    (24, 'H'): (1474, 960, [(30, (46, 16, 15)), (2, (47, 17, 15))]),
    (25, 'L'): (1588, 312, [(8, (132, 106, 13)), (4, (133, 107, 13))]),
    (25, 'M'): (1588, 588, [(8, (75, 47, 14)), (13, (76, 48, 14))]),
    (25, 'Q'): (1588, 870, [(7, (54, 24, 15)), (22, (55, 25, 15))]),
    (25, 'H'): (1588, 1050, [(22, (45, 15, 15)), (13, (46, 16, 15))]),
    (26, 'L'): (1706, 336, [(10, (142, 114, 14)), (2, (143, 115, 14))]),
    (26, 'M'): (1706, 644, [(19, (74, 46, 14)), (4, (75, 47, 14))]),
    (26, 'Q'): (1706, 952, [(28, (50, 22, 14)), (6, (51, 23, 14))]),
    (26, 'H'): (1706, 1110, [(33, (46, 16, 15)), (4, (47, 17, 15))]),
    (27, 'L'): (1828, 360, [(8, (152, 122, 15)), (4, (153, 123, 15))]),
    (27, 'M'): (1828, 700, [(22, (73, 45, 14)), (3, (74, 46, 14))]),
    (27, 'Q'): (1828, 1020, [(8, (53, 23, 15)), (26, (54, 24, 15))]),
    (27, 'H'): (1828, 1200, [(12, (45, 15, 15)), (28, (46, 16, 15))]),
    (28, 'L'): (1921, 390, [(3, (147, 117, 15)), (10, (148, 118, 15))]),
    (28, 'M'): (1921, 728, [(3, (73, 45, 14)), (23, (74, 46, 14))]),
    (28, 'Q'): (1921, 1050, [(4, (54, 24, 15)), (31, (55, 25, 15))]),
    (28, 'H'): (1921, 1260, [(11, (45, 15, 15)), (31, (46, 16, 15))]),
    (29, 'L'): (2051, 420, [(7, (146, 116, 15)), (7, (147, 117, 15))]),
    (29, 'M'): (2051, 784, [(21, (73, 45, 14)), (7, (74, 46, 14))]),
    (29, 'Q'): (2051, 1140, [(1, (53, 23, 15)), (37, (54, 24, 15))]),
    (29, 'H'): (2051, 1350, [(19, (45, 15, 15)), (26, (46, 16, 15))]),
    (30, 'L'): (2185, 450, [(5, (145, 115, 15)), (10, (146, 116, 15))]),
    (30, 'M'): (2185, 812, [(19, (75, 47, 14)), (10, (76, 48, 14))]),
    (30, 'Q'): (2185, 1200, [(15, (54, 24, 15)), (25, (55, 25, 15))]),
    (30, 'H'): (2185, 1440, [(23, (45, 15, 15)), (25, (46, 16, 15))]),
    (31, 'L'): (2323, 480, [(13, (145, 115, 15)), (3, (146, 116, 15))]),
    (31, 'M'): (2323, 868, [(2, (74, 46, 14)), (29, (75, 47, 14))]),
    (31, 'Q'): (2323, 1290, [(42, (54, 24, 15)), (1, (55, 25, 15))]),
    (31, 'H'): (2323, 1530, [(23, (45, 15, 15)), (28, (46, 16, 15))]),
    (32, 'L'): (2465, 510, [(17, (145, 115, 15))]),
    (32, 'M'): (2465, 924, [(10, (74, 46, 14)), (23, (75, 47, 14))]),
    (32, 'Q'): (2465, 1350, [(10, (54, 24, 15)), (35, (55, 25, 15))]),
    (32, 'H'): (2465, 1620, [(19, (45, 15, 15)), (35, (46, 16, 15))]),
    (33, 'L'): (2611, 540, [(17, (145, 115, 15)), (1, (146, 116, 15))]),
    (33, 'M'): (2611, 980, [(14, (74, 46, 14)), (21, (75, 47, 14))]),
    (33, 'Q'): (2611, 1440, [(29, (54, 24, 15)), (19, (55, 25, 15))]),
    (33, 'H'): (2611, 1710, [(11, (45, 15, 15)), (46, (46, 16, 15))]),
    (34, 'L'): (2761, 570, [(13, (145, 115, 15)), (6, (146, 116, 15))]),
    (34, 'M'): (2761, 1036, [(14, (74, 46, 14)), (23, (75, 47, 14))]),
    (34, 'Q'): (2761, 1530, [(44, (54, 24, 15)), (7, (55, 25, 15))]),
    (34, 'H'): (2761, 1800, [(59, (46, 16, 15)), (1, (47, 17, 15))]),
    (35, 'L'): (2876, 570, [(12, (151, 121, 15)), (7, (152, 122, 15))]),
    (35, 'M'): (2876, 1064, [(12, (75, 47, 14)), (26, (76, 48, 14))]),
    (35, 'Q'): (2876, 1590, [(39, (54, 24, 15)), (14, (55, 25, 15))]),
    (35, 'H'): (2876, 1890, [(22, (45, 15, 15)), (41, (46, 16, 15))]),
    (36, 'L'): (3034, 600, [(6, (151, 121, 15)), (14, (152, 122, 15))]),
    (36, 'M'): (3034, 1120, [(6, (75, 47, 14)), (34, (76, 48, 14))]),
    (36, 'Q'): (3034, 1680, [(46, (54, 24, 15)), (10, (55, 25, 15))]),
    (36, 'H'): (3034, 1980, [(2, (45, 15, 15)), (64, (46, 16, 15))]),
    (37, 'L'): (3196, 630, [(17, (152, 122, 15)), (4, (153, 123, 15))]),
    (37, 'M'): (3196, 1204, [(29, (74, 46, 14)), (14, (75, 47, 14))]),
    (37, 'Q'): (3196, 1770, [(49, (54, 24, 15)), (10, (55, 25, 15))]),
    (37, 'H'): (3196, 2100, [(24, (45, 15, 15)), (46, (46, 16, 15))]),
    (38, 'L'): (3362, 660, [(4, (152, 122, 15)), (18, (153, 123, 15))]),
    (38, 'M'): (3362, 1260, [(13, (74, 46, 14)), (32, (75, 47, 14))]),
    (38, 'Q'): (3362, 1860, [(48, (54, 24, 15)), (14, (55, 25, 15))]),
    (38, 'H'): (3362, 2220, [(42, (45, 15, 15)), (32, (46, 16, 15))]),
    (39, 'L'): (3532, 720, [(20, (147, 117, 15)), (4, (148, 118, 15))]),
    (39, 'M'): (3532, 1316, [(40, (75, 47, 14)), (7, (76, 48, 14))]),
    (39, 'Q'): (3532, 1950, [(43, (54, 24, 15)), (22, (55, 25, 15))]),
    (39, 'H'): (3532, 2310, [(10, (45, 15, 15)), (67, (46, 16, 15))]),
    (40, 'L'): (3706, 750, [(19, (148, 118, 15)), (6, (149, 119, 15))]),
    (40, 'M'): (3706, 1372, [(18, (75, 47, 14)), (31, (76, 48, 14))]),
    (40, 'Q'): (3706, 2040, [(34, (54, 24, 15)), (34, (55, 25, 15))]),
    (40, 'H'): (3706, 2430, [(20, (45, 15, 15)), (61, (46, 16, 15))]),
    }


@dataclass
class EC_CodeSpec:
    """Parameters describing one QR Reed–Solomon block group."""

    n: int  # total number of codewords
    k: int  # number of data codewords -> number of error correction codewords is n-k
    # implement the optionally provided r value as two fields
    # (one optional init-only and the second, assigned in __post_init__),
    # because the default value of r is based on the object's other fields
    #
    # error correction capacity (number of correctable errors), which as default
    # is half the number of ec codewords (n-k)/2, but some specifications dedicate some
    # p (1-3) extra ec codewords for extended error *detection* only
    r: int = field(init=False)
    r_init: InitVar[int|None] = None

    n_ec: int = field(init=False)  # number of (total) ec codewords, automatically assigned to be n-k

    def __post_init__(self, r_init: int | None):
        # calculate r if not user-provided
        self.r = r_init if r_init is not None else (self.n - self.k) // 2
        self.n_ec = self.n - self.k

    @property
    def p(self) -> int:
        """Calculate the 'p' value of this code, that is the number of additional error correction codewords
        used exclusively for enhanced error *detection*, besides the error correction codewords already used
        for error correction of up to (n-k)/2 errors"""
        return self.n_ec - 2 * self.r


@dataclass
class Code:
    """Encode or correct interleaved codewords for a QR version and EC level."""

    num_codewords: int  # total number of codewords
    num_ec_codewords: int  # total number of ec codewords

    version: int | str
    ec_level: ECLevel

    # a list of code specifications used to encode the total number of codewords,
    # where each entry describes a code specification and the number of data blocks that code is used for,
    # the order is the order in which the codes are used to generate said blocks
    # currently, at most 2 different codes are used 
    codes: list[tuple[int, EC_CodeSpec]] = field(default_factory=list)

    @property
    def num_data_codewords(self) -> int:
        return self.num_codewords - self.num_ec_codewords

    @classmethod
    def factory(cls, version: int | str, ec_level: str) -> Self:
        # Lookup from version + error correction level

        ec: ECLevel = ECLevel(ec_level)
        l = _CODE_SPEC.get((version, ec.value))
        if l is None:
            raise ValueError()
        codes: list[tuple[int, EC_CodeSpec]] = [(k[0], EC_CodeSpec(*k[1]))  for k in l[2]]  # map codes
        return cls(l[0], l[1], version, ec, codes)

    def encode(self, data: bytes) -> bytes:
        # generate the final message codeword sequence from a payload

        if len(data) != self.num_data_codewords:
            raise ValueError(f"invalid data length ({len(data)} bytes), expected {self.num_data_codewords} bytes")

        data_blocks: list[bytes] = []
        ec_blocks: list[bytes] = []

        pos: int = 0
        # iterate over all different codes and their associated block count used
        for count, c in self.codes:
            qc: EC_Code = EC_Code(c.n, c.k, c.n_ec, c.r)  # create code object

            # encode the n blocks with that code
            for _ in range(count):
                # divide into data codeword blocks matching the input length of the code
                b: bytes = data[pos : pos + c.k]
                pos += c.k  # advance input buffer
                data_blocks.append(b)  # append data codewords
                # generate ec bytes
                ec_bytes: bytes = qc.generate_ec_bytes(b)
                if len(ec_bytes) != c.n_ec:
                    raise ValueError("unexpected ec bytes length")
                ec_blocks.append(ec_bytes)
        # iterate 'column'-wise (codeword from each block in turn) and concatenate columns into single 1D bytes object (filtering None elements from the column tuples),
        # handling short block via zip_longest
        interleaved_data: bytes = bytes(byte for col in itertools.zip_longest(*data_blocks) for byte in col if byte is not None)

        interleaved_ec: bytes = b"".join(bytes(d) for d in zip(*ec_blocks))  # same for ec blocks

        return interleaved_data + interleaved_ec

    def decode(self, raw_data: bytes) -> bytes:
        if len(raw_data) != self.num_codewords:
            raise ValueError(f"invalid data length {len(raw_data)} bytes, expected {self.num_codewords} bytes")
        num_blocks: int = sum(count for count, _ in self.codes)

        # split into data/ec codewords blocks
        data_codewords: Iterator[int] = iter(raw_data[:self.num_data_codewords])
        ec_codewords: Iterator[int] = iter(raw_data[self.num_data_codewords:])

        # create list of all expected block lengths
        data_block_lengths: list[int] = list(itertools.chain.from_iterable(([code.k] * count) for count, code in self.codes))

        # note: do not use '[bytearray()] * num_blocks' as it seems to not different objects, but refer to the same one
        data_blocks: list[bytearray] = [bytearray() for _ in range(num_blocks)]
        ec_blocks: list[bytearray] = [bytearray() for _ in range(num_blocks)]

        # deal data codewords round-robin to data blocks (up until their lengths)
        max_col: int = max(code.k for _, code in self.codes)
        for col in range(max_col):
            for i, k in enumerate(data_block_lengths):
                if col < k:
                    data_blocks[i].append(next(data_codewords))

        # for c in data_blocks:
        # deal ec codewords round robin to ec blocks
        ec_len: int = self.codes[0][1].n_ec  # all codes must have identical ec lengths
        for _ in range(ec_len):
            for i in range(num_blocks):
                ec_blocks[i].append(next(ec_codewords))

        d: bytearray = bytearray()
        # decode (error-correct) matching data and ec blocks pairwise and concatenate resulting data blocks
        i: int = 0  # current block count
        for count, c in self.codes:
            qc: EC_Code = EC_Code(c.n, c.k, c.n_ec, c.r)  # create code object
            for _ in range(count):
                d.extend(qc.decode(bytes(data_blocks[i]), bytes(ec_blocks[i])))
                i += 1
        return bytes(d)



        


def check_codes():
    # sanity check for all codes whether their sequence of codes is valid
    for a, b in itertools.product(range(1, 41), ["Q", "M", "L", "H"]):
        c = Code.factory(a, b)
        # check sum of all codes' number of codewords multiplied with the block count to be equal to 
        # the total number of codewords
        assert c.num_codewords == sum(map(lambda cs: cs[0] * cs[1].n, c.codes))
        assert c.num_ec_codewords == sum(map(lambda cs: cs[0] * cs[1].n_ec, c.codes))  # same, but for ec codewords
        # ensure that the codes' codelength is increasing (the shortest blocks are come first)
        assert all(i <= j for i, j in itertools.pairwise(map(lambda cs: cs[1].n, c.codes)))
        # ensure that all codes have identical number of ec codewords
        assert len(set(b[1].n_ec for b in c.codes)) == 1
