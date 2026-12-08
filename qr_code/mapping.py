
"""Place data and error-correction codeword bits into QR symbol modules."""

from abc import ABC, abstractmethod
from numbers import Integral
from typing import Generator, Iterator, Self
from collections.abc import Sequence

import numpy as np

from qr_code.geom import QRGeom, ReservedPredicate
from qr_code.util import QRCodeSymSpecs, QRVersion


class ModuleMapping(Sequence["PlacedSymbol"]):
    """Map QR codeword bits to data modules and extract them in placement order."""

    def __init__(self, geom: QRGeom) -> None:
        """Class implementing the mapping of codwords to modules in a QR-code symbol of a specific version

        :param geom: Helper class for generating the mapping. It's version will be used as this object's version.
        """
        self._version: QRVersion = geom.version
        self._specs: QRCodeSymSpecs = QRCodeSymSpecs(self._version)
        # the mapping of codewords to modules:
        # for each codeword that can be contained in the QR-code symbol, the respective PlacedSymbol object
        # contains its bits' module positions
        # note: last symbol may be partial (remainder bits)
        self._mapping: list[PlacedSymbol] = self._sym_placement(geom)  # generate mapping


    def __len__(self) -> int:
        return self._mapping.__len__()

    def __getitem__(self, index):
        return self._mapping.__getitem__(index)

    def __iter__(self) -> Iterator[PlacedSymbol]:
        return self._mapping.__iter__()
    

    def encode_data(self, data: bytes) -> np.ndarray:
        """Generate a data matrix representing the data area of a QR-code symbol of this object's version with the provided
        data encoded by setting the respective modules.

        :param data: The data to encode. Must match the codeword capacity of QR-code symbols of this object's version
        :rtype: A 2D, square boolean array representing the data matrix of a QR-code symbol with the modules set (=True) to represent
        the input data.
        """
        num_modules: int = self._specs.no_modules_per_side
        # ensure matching length
        if len(data) != (len(self._mapping) - (1 if self._specs.remainder_bits else 0)):
            raise ValueError("invalid data length")

        # encode data by matching each byte with its respective codeword
        m: np.ndarray = np.ones((num_modules, ) * 2, dtype=bool)
        for s, b in zip(self._mapping, data):
            s.encode(m, b)

        # set potential remainder bits to 0
        if self._specs.remainder_bits:
            self._mapping[-1].encode(m, 0)
        return m
    
    def decode_data(self, m: np.ndarray) -> bytes:
        """From a data matrix representing a QR-code symbol of this object's version, decode from its data area
        the contained codewords.

        :param m: A 2D square boolean array representing the QR-code symbol, from which to decode (extract) the contained codewords
        :return: The decoded codewords
        """
        if not np.isdtype(m.dtype, "bool"):
            raise ValueError("invalid dtype")
        if m.ndim != 2 or m.shape != (self._specs.no_modules_per_side, self._specs.no_modules_per_side):
            raise ValueError("invalid array shape")
        
        # read codewords in correct order from array
        return bytes(c.decode(m) for c in (self._mapping[:-1] if self._specs.remainder_bits else self._mapping))  # ignore remainder bits
        

    def _sym_placement(self, geom: QRGeom) -> list[PlacedSymbol]:
            # generate the mapping of (data-/ec-) codewords' bits to modules (aggregated as 8-bit symbols) in the QR code's
            # data region (=non format/version, function region) by generating the bit/module-position stream in the right order
            # and splitting it up into the symbol sequence.
            # The iterating order of the bit/module positions is in two-module-wide symbol columns (with right before left modules)
            # with alternating direction starting at the bottom-right continuing leftwards to the top-left, where all function patterns are skipped.
            # As an optimization the symbol columns are not regarded to extend over the full QR code's height, but only the area
            # between the first non-function module at the top and the last non-function module at the bottom (directly skipping
            # e.g. the finder patterns)

            # generate the module-column-wise top- and bottom-indices, signaling the index of the first (inclusive) and last (exclusive)
            # row occupied by a data/ec module 
            # note: column 6 is invalid, since it is the all-function-pattern vertical timing pattern column
            num_mod: int = geom.version.modules
            sym_top: np.ndarray = np.zeros(num_mod, dtype=int)
            sym_top[:9] = 9  # upper-left finder pattern + separator + format information
            sym_top[-8:] = 9  # upper-right finder pattern + separator + format information
            sym_top[6] = 0  # vertical timing pattern
            if self._version >= 7:
                sym_top[-11:-8] = 7  # version information 1

            sym_bottom: np.ndarray = np.full(num_mod, num_mod, dtype=int)
            sym_bottom[0:9] -= 8  # lower-left finder pattern + separator + format information
            sym_bottom[6] = 0  # vertical timing pattern
            if self._version >= 7:
                sym_bottom[0:6] -= 3  # version information 2

            # # alternate (deprecated) implementation: lookup from mask
            # # find the extent (upper/lower boundary) of the symbol character region per column as row-index of the first/last
            # # non-zero element (per column), as it excludes the fixed-position function patterns + format/version information
            # # therefore, these boundaries are the row-indices of first/last (inclusive) symbol character modules per column
            # sym_top = (m!=0).argmax(axis=0)  # note: column 6 is invalid (since it is all black --> timing pattern)
            # # flip array upside-down, find the first non-zero element from top, subtract last row index to convert back to original row coordinate
            # sym_bottom = m.shape[0] - (np.flip(m, axis=0) != 0).argmax(axis=0)  # exclusive

            # resulting sequence of data/ec codeword symbols with their assigned bit positions (mapping of data bits -> module positions)
            symbols: list[PlacedSymbol] = []

            # current symbol column index as the right-hand module column index
            cur_col: int = num_mod - 1  # start at most-right column
            # extent of the current symbol column: common min/max of the extents of the 2 module (pixel) columns
            col_top: int = int(min(sym_top[cur_col], sym_top[cur_col - 1]))
            col_bottom: int = int(max(sym_bottom[cur_col], sym_bottom[cur_col - 1]))
            # current symbol column
            symcol: SymbolColumn = SymbolColumnUp(geom, cur_col, col_top, col_bottom)
            cur_symbol: PlacedSymbol = PlacedSymbol()  # currently active symbol

            while cur_col > 0:
                # iterate over all the column's module position in the right order
                for pos_x, pos_y in symcol.get_positions():
                    # append to current symbol until full
                    if cur_symbol.full:
                        symbols.append(cur_symbol)  # enjoin the symbol to the symbol sequence
                        cur_symbol = PlacedSymbol()  # go to next symbol
                    cur_symbol.push(pos_x, pos_y)

                cur_col -= 2  # advance leftwards
                if cur_col == 6:  # skip verticial timing pattern at column 6
                    cur_col = 5

                # calculate next symbol column's extent
                col_top = int(min(sym_top[cur_col], sym_top[cur_col - 1]))
                col_bottom = int(max(sym_bottom[cur_col], sym_bottom[cur_col - 1]))
                symcol = symcol.next_col(cur_col, col_top, col_bottom)  # create next symbol column with alternating direction

            symbols.append(cur_symbol)  # append trailing (potentially remainder bits) symbol


            # check against reference
            spec: QRCodeSymSpecs = QRCodeSymSpecs(self._version)
            if spec.remainder_bits:  # check number of remainder bits
                if len(symbols[-1]) != spec.remainder_bits:
                    raise ValueError("symbol sequence generation error: remainder bits mismatch")
            # check symbol codeword capacity (accounting for potentially trailing partial symbol of remainder bits)
            if len(symbols) != spec.data_codewords_capacity + (1 if spec.remainder_bits else 0):
                raise ValueError("symbol sequence generation error: length mismatch")
            return symbols

class SymbolColumn(ABC):
    """Iterate one two-module-wide QR data column in its placement direction."""

    def __init__(self, pred: ReservedPredicate, right_col_idx: int, top: int, bottom: int, init_row: int) -> None:
        """
        A two-module-wide symbol column, able to generate the correct order of data module positions within.
        
        :param pred: A predicate for determining whether a module is reserved by being occupied by a
        function pattern (e.g. alignemnt pattern)
        :param right_col_idx: The column index (within the total QR code) of this symbol column's right hand module column,
        must match the column index references used by the ReservedPredicate object
        :param top: The index of this symbol column's top row (inclusive)
        :param bottom: The index of this symbol column's bottom row (exclusive), using the convention of
        downward row orientation, i.e. bottom >= top
        :param init_row: The initial row from which on to iterate this symbol column's positions
        """
        self._pred: ReservedPredicate = pred
        self._col_idx: int = right_col_idx  # note: negative column indices may be permissible
        if top > bottom:
            raise ValueError("invalid column extent")
        self._top: int = top  # inclusive
        self._bottom: int = bottom  # exclusive
        if not (top <= init_row < bottom):
            raise ValueError("invalid initial row")
        self._cur_row: int = init_row
        self._init_row: int = init_row

    def get_positions(self) -> Generator[tuple[int, int]]:  # yield (x, y)
        """
        A generator yielding this symbol column's data modules coordinates/positions in the correct order.
        
        :return: (x, y) coordinate tuples specifying (in the correct order) the data module's position of this symbol column.
        The coordinates reference is identical to the provided extents, i.e. x is one of [right_col_idx, right_col_idx - 1]
        and top <= y < bottom.
        """
        # note: as the vertical timing pattern at column 6 is always skipped, leaving exactly 3 symbol columns to its left;
        # and also all alignment patterns' right column being aligned with symbol columns (and being 5 modules wide) and
        # with version/format information at fixed positions, it is guaranteed that of every symbol column,
        # either both module columns are blocked by non-data patterns or only the right one, but never the left one alone.
        # The standard specifies symbol columns to extend between either the top/bottom QR-code symbol's boundaries or
        # format/version information or separator in both columns (whichever comes first) and continuing to the next symbol
        # column to the left and
        # to skip the intermediate non-data modules like alignment patterns or the timing patterns (and continuing below/above),
        # which can be, as described above, only be encountered in the right or both module columns.


        self._cur_row = self._init_row  # reset
        while self._top <= self._cur_row < self._bottom:  # iterate vertically within bounds
            # at first, check if right hand module of current row is reserved
            if self._pred.is_data_module(self._col_idx, self._cur_row):
                # if not, the left hand module is also guaranteed to not be reserved,
                # therefore yielding both modules of the current row
                yield (self._col_idx, self._cur_row)
                yield (self._col_idx - 1, self._cur_row)

            # else, check left hand module at current row
            elif self._pred.is_data_module(self._col_idx - 1, self._cur_row):
                yield (self._col_idx - 1, self._cur_row)  # yield only left module
            self._cur_row += self.step_vertical()  # go to next row

    @abstractmethod
    def step_vertical(self) -> int:
        ...

    @abstractmethod
    def next_col(self, right_col_idx: int, top: int, bottom: int) -> Self:
        ...

class SymbolColumnUp(SymbolColumn):
    """Symbol-column iterator that traverses from bottom to top."""

    def __init__(self, pred: ReservedPredicate, right_col_idx: int, top: int, bottom: int) -> None:
        super().__init__(pred, right_col_idx, top, bottom, init_row=bottom - 1)

    def step_vertical(self) -> int:
        return -1

    def next_col(self, right_col_idx: int, top: int, bottom: int) -> SymbolColumn:
        return SymbolColumnDown(self._pred, right_col_idx, top, bottom)

class SymbolColumnDown(SymbolColumn):
    """Symbol-column iterator that traverses from top to bottom."""

    def __init__(self, pred: ReservedPredicate, right_col_idx: int, top: int, bottom: int) -> None:
        super().__init__(pred, right_col_idx, top, bottom, init_row=top)

    def next_col(self, right_col_idx: int, top: int, bottom: int) -> SymbolColumn:
        return SymbolColumnUp(self._pred, right_col_idx, top, bottom)

    def step_vertical(self) -> int:
        return +1


class PlacedSymbol(Sequence):
    """Ordered module coordinates for the bits of one codeword-sized unit."""

    def __init__(self) -> None:
        """
        A class modeling a single, up to 8-bits long, codeword with assigned bit positions (modules) inside a QR-code symbol.
        Models the Sequence interface of (x, y)-tuples of the assigned bit-positions in the MSB-first order, i.e. position 0 is the
        7th bit's position.
        """
    
        self._arr = np.zeros((8, 2), dtype=int)  # init empty array
        self._cur_len: int = 0 

    def push(self, x: int, y: int):
        """
        Append a new bit coordinate at the end of already existing coordinates (i.e. repesenting a bit with lower
        significance than the previous ones)
        """
        if x < 0 or y < 0:
            raise IndexError("invalid negative index")
        if self._cur_len < 8:
            self._arr[self._cur_len, 0] = x
            self._arr[self._cur_len, 1] = y
            self._cur_len += 1
        else:
            raise ValueError("PlacedSymbol is full")

    @property
    def full(self) -> bool:
        return not (self._cur_len <= 7)

    def __len__(self) -> int:
        return self._cur_len

    def __getitem__(self, key) -> tuple[int, int]:
        if not isinstance(key, Integral):
            return NotImplemented
        val: int = int(key)
        if not (0 <= val < self._cur_len):
            raise IndexError("index out of range")
        return int(self._arr[val, 0]), int(self._arr[val, 1])

    def encode(self, m: np.ndarray, b: int):
        # mark the modules corresponding to the bits of this symbol on the provided matrix according
        # to the bits of the provided byte value (MSB first)
        # If this symbol has less than 8 bit positions, only those positions are marked
        # (according to the n MSB bits of the value)

        if m.ndim != 2:
            raise ValueError("invalid array dimensions")
        if not np.isdtype(m.dtype, "bool"):
            raise ValueError("invalid dtype")
        # check array dimensions
        if np.max(self._arr[:self._cur_len, 0]) >= m.shape[0] or\
            np.max(self._arr[:self._cur_len, 1]) >= m.shape[1]:
            raise ValueError("insufficient array size")
        
        mask: int = 0x80  # start with LSB
        for i in range(self._cur_len):
            if b & mask:
                m[self._arr[i, 1], self._arr[i, 0]] = True
            else:
                m[self._arr[i, 1], self._arr[i, 0]] = False
            mask >>= 1

    def decode(self, m: np.ndarray) -> int:
        if m.ndim != 2:
            raise ValueError("invalid array dimensions")
        if not np.isdtype(m.dtype, "bool"):
            raise ValueError("invalid dtype")
        # check array dimensions
        if np.max(self._arr[:self._cur_len, 0]) >= m.shape[0] or\
            np.max(self._arr[:self._cur_len, 1]) >= m.shape[1]:
            raise ValueError("insufficient array size")
        # read all bits and concatenate into int
        return int("".join(m[self._arr[:self._cur_len, 1], self._arr[:self._cur_len, 0]].astype(int).astype(str)), 2)
