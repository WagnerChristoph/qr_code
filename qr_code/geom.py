"""QR symbol geometry, reserved modules, and data-mask penalty evaluation."""

from abc import ABC, abstractmethod

import numpy as np

from qr_code.util import AlignmentPatterns, QRCodeSymSpecs, QRVersion


class ReservedPredicate(ABC):
    """Interface for determining whether a symbol coordinate carries data."""
    @abstractmethod
    def is_data_module(self, x: int, y: int) -> bool:
        """Determine whether the module at the given (x, y)-position is
        a data module (=not occupied by a fixed-position function pattern).
        """


class DataMask:
    """Apply QR data-mask patterns and calculate their selection penalties."""

    def __init__(self, version: QRVersion, data_area_mask: np.ndarray) -> None:
        """Class implementing the data mask functionality: applying one of several
        fixed-pattern data masks to the data area of a QR-code symbol.

        :param version: The QR-code symbol version for which this data mask should be applicable
        :param data_area_mask: Mask of the data area of QR-code symbols of this version
        """
        self._version: QRVersion = version
        num_modules: int = version.modules
        if data_area_mask.ndim != 2 or data_area_mask.shape != ((num_modules, ) * 2):
            raise ValueError("invalid array shape")
        if not np.isdtype(data_area_mask.dtype, "bool"):
            raise ValueError("invalid dtype")
        self._data_area_mask: np.ndarray = data_area_mask  # mask of the data encoding area of QR code symbols of this version

    def _gen_masking_pattern(self, pattern: int) -> np.ndarray:
        """Generate the data mask specified by the pattern index of a size matching this object's version
        """

        num_mod: int = self._version.modules

        # x/y grid coordinates
        gx, gy = np.meshgrid(np.arange(num_mod), np.arange(num_mod))
        
        d: np.ndarray  # boolean pattern array
        if pattern == 0x00:
            d = (gx + gy) % 2 == 0
        elif pattern == 0x01:
            d = gy % 2 == 0
        elif pattern == 0x02:
            d = gx % 3 == 0
        elif pattern == 0x03:
            d = (gx + gy) % 3 == 0
        elif pattern == 0x04:
            d = (gy // 2 + gx // 3) % 2 == 0
        elif pattern == 0x05:
            d = (gy * gx) % 2 + (gy * gx) % 3 == 0
        elif pattern == 0x06:
            d = ((gy * gx) % 2 + (gy * gx) % 3) % 2 == 0
        elif pattern == 0x07:
            d = ((gy + gx) % 2 + (gy * gx) % 3) % 2 == 0
        else:
            raise ValueError("invalid pattern")
    
        mask: np.ndarray = np.zeros((num_mod, ) * 2, dtype=bool)
        mask[d] = True  # set to dark at calculated positions
        return mask

    def apply_data_mask(self, m: np.ndarray, pattern_idx: int) -> np.ndarray:
        """Apply the data mask specified by the pattern index to the input array m.

        :param m: The data array (with dimensions matching this object's version) to which to apply the selected data mask.
        :param pattern_idx: The index of the pattern of the data mask to apply.
        :return: The modified input data array.
        """
        if not (0 <= pattern_idx <= 7):
            raise ValueError("invalid pattern index")
        if not np.isdtype(m.dtype, "bool"):
            raise ValueError("invalid dtype")
        if m.ndim != 2 or m.shape != (self._version.modules, self._version.modules):
            raise ValueError("invalid shape")
        
        # create the data mask pattern with the pattern masked out at non-data areas
        pattern_matrix: np.ma.MaskedArray = np.ma.array(self._gen_masking_pattern(pattern_idx),
                                                 mask=~self._data_area_mask, dtype=bool)
        # apply pattern through XOR (modules where pattern is True (=dark), the data matrix is flipped/reversed)
        # only to the data area, and leave the function-pattern area unchanged (back-filled)
        # return (pattern_matrix ^ m).filled(m)  # type: ignore
        return (pattern_matrix ^ m).filled(False)  # type: ignore

    def _run_lengths(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # alternative run-length implementation

        # extend with opposite-value sentinels to bound runs at either end
        padded: np.ndarray = np.concat([[not arr[0]], arr, [not arr[-1]]])
        changes: np.ndarray = np.diff(padded)  # calculate whether a change occurs at each position
        change_idx: np.ndarray = np.flatnonzero(changes)  # calculate indices of said changes
        run_lengths: np.ndarray = np.diff(change_idx)  # calculate runs' lengths as difference between subsequent change indices
        run_vals: np.ndarray = arr[change_idx[:-1]]
        return run_lengths, run_vals

    def _mask_penalty1_line(self, l: np.ndarray) -> int:
        run_lens, _ = self._run_lengths(l)
        long_runs: np.ndarray = run_lens[run_lens >= 5]  # filter runs with length >= 5
        return int(np.sum((long_runs - 5) + 3))  # summarize penalty points

    def _mask_penalty1(self, m: np.ndarray) -> int:
        s: int = 0
        for r in range(m.shape[0]):
            s += self._mask_penalty1_line(m[r, :])
        for c in range(m.shape[1]):
            s += self._mask_penalty1_line(m[:, c])
        return s

    def _mask_penalty3_line(self, l: np.ndarray) -> int:
        s: int = 0
        run_lens, run_vals = self._run_lengths(l)

        # search for the dark:light:dark:light:dark run pattern in a sliding window
        for i in range(len(run_lens) - 4):
            if run_vals[i] == True and run_vals[i + 1] == False and\
                run_vals[i + 2] == True and run_vals[i + 3] == False and run_vals[i + 4] == True:
                unit: int = run_lens[i + 2] // 3  # calculate scaling based on middle run
                # check other runs' lengths
                if run_lens[i] == unit and run_lens[i + 1] == unit and run_lens[i + 3] == unit and run_lens[i + 4] == unit:
                    # run of light modules before the pattern
                    if i > 0 and not run_vals[i - 1] and run_lens[i - 1] >= 4 * unit:
                        s += 40
                    # run of light modules after the pattern
                    after = i + 5
                    if after < len(run_lens) and not run_vals[after] and run_lens[after] >= 4 * unit:
                        s += 40
        return s

    def _mask_penalty3(self, m: np.ndarray) -> int:
        s: int = 0
        for r in range(m.shape[0]):
            s += self._mask_penalty3_line(m[r, :])
        for c in range(m.shape[1]):
            s += self._mask_penalty3_line(m[:, c])
        return s

    def _mask_penalty4(self, m: np.ndarray) -> int:
        dark_modules: int = int(np.count_nonzero(m))
        total_modules: int = m.size
        deviation_steps: int = abs(2 * dark_modules - total_modules) * 10 // total_modules
        return deviation_steps * 10

    def _mask_penalty2(self, m: np.ndarray) -> int:
        # count the number of 2x2 blocks of same color by (virtually) sliding a 2x2 window across all (r, c)
        # with 0 <= r < N-1 and 0 <= c < N-1

        # overlay 4 shifted (N-1, N-1) arrays, corresponding to the 4 points of a 2x2 block/window,
        # and select only those indices where all 4 arrays match
        all_light: np.ndarray = m[:-1, :-1] & m[1:, :-1] & m[:-1, 1:] & m[1:, 1:]
        all_dark: np.ndarray = (~m[:-1, :-1]) & (~m[1:, :-1]) & (~m[:-1, 1:]) & (~m[1:, 1:])
        num_2x2_blocks: int = int(np.count_nonzero(all_light | all_dark))
        penalty_2: int = num_2x2_blocks * 3
        return penalty_2

    def eval_pattern_penalty(self, m: np.ndarray) -> int:
        """Evaluate and return the mask penalty of the given data array.
        """
        if m.ndim != 2 or m.shape != (self._version.modules, self._version.modules):
            raise ValueError("invalid shape")
        if not np.isdtype(m.dtype, "bool"):
            raise ValueError("invalid dtype")
        penalty: int = self._mask_penalty1(m)
        penalty += self._mask_penalty2(m)
        penalty += self._mask_penalty3(m)
        penalty += self._mask_penalty4(m)
        return penalty

    

class QRGeom(ReservedPredicate):
    """Generate version-specific QR function-pattern and data-area geometry."""

    def __init__(self, version: QRVersion) -> None:
        """Various QR-code version-related geometry routines/functionality"""
        self._version: QRVersion = version
        self._num_mod: int = version.modules

        # mask of this symbol's data area
        self._data_area_mask: np.ndarray = self._gen_data_area_mask()

    def is_data_module(self, x: int, y: int) -> bool:
        return self._data_area_mask[x, y]

    @property
    def version(self) -> QRVersion:
        return self._version


    def get_data_mask(self) -> DataMask:
        """Return a boolean array for masking the data-area of a QR-code symbol of this object's version.
        """
        return DataMask(self.version, np.copy(self._data_area_mask))


    # generate the coordinates of a 1-module thick border of a square with the given size (with the origin being the top-left corner).
    # Returns a tuple of two 1D arrays, the first containing the row coordinates of the border's
    # modules, the second containing the column coordinates
    def _border(self, size: int):
        offsets = np.arange(size)
        rr, cc = np.meshgrid(offsets, offsets, indexing="ij")  # both shape (size, size)

        # combine the conditions for the (outer) 4 lines through logical or (|)
        border_mask: np.ndarray = (rr == 0) | (rr == size - 1) | (cc == 0) | (cc == size - 1)  # shape (size, size)

        br = rr[border_mask]
        bc = cc[border_mask]
        return br, bc

    # alternate implementation
    def _border2(self, size: int):
        a = np.arange(size, dtype=int)
        b = np.zeros(size, dtype=int)
        c = np.full(size, size - 1, dtype=int)

        # create the row-coordinates of the 4 border lines as a 1D-array
        br = np.concat((b, c, a, a))  # top, bottom, left, right
        bc = np.concat((a, a, b, c))  # same for the column-coordinates
        # contains duplicates of the 4 corners
        return br, bc

    def _gen_data_area_mask(self) -> np.ndarray:
        """
        Generate a boolean array constituting a mask of the data/ec codewords region of a QR-code symbol of this version, i.e. marking only those modules/pixels not occupied by fixed-positioned elements but available
        for the placement of the data/ec codewords as 'True'.
        
        :return: A 2D boolean array with dimensions matching this version, with value 'False' at the modules/pixels that are occupied by fixed-position elements like function patterns
        (timing, finder/alignment patterns) and version/format information, and 'True' at the modules/pixels designated for the placement of ec/data codeword symbols.
        """
        num_mod: int = self._num_mod
        d: np.ndarray = np.ones((num_mod, ) * 2, dtype=bool)

        # draw finder patterns + separator as filled 8x8 squares
        # create the upper-left coordinates of the 3 finder patterns' (+separator)  as a (3, 2)-shaped array
        finder_cent: np.ndarray = np.array([[0, 0], [0, num_mod - 8], [num_mod - 8, 0]], dtype=int)

        # create the coordinates of all the finder patterns modules (=pixels)
        offsets: np.ndarray = np.arange(8)  # used in both dimensions
        x = finder_cent[:, 0]  # shape (3,) -> columns
        y = finder_cent[:, 1]  # shape (3,) -> rows

        # the final indexing array will be of shape (3, 8, 8) (3 patterns, and for every pattern 8x8 modules)
        # create the row coordinates as a (3, 8, 1)-shaped array through broadcasting (through the addition of) the
        # y-coordinates of the upper-left corners as shape (3, 1, 1) with the offsets as (1, 8, 1)-shaped array
        rows: np.ndarray = y[:, np.newaxis, np.newaxis] + offsets[np.newaxis, :, np.newaxis]
        # same principle, resulting in a (3, 1, 8)-shaped array
        cols: np.ndarray = x[:, np.newaxis, np.newaxis] + offsets[np.newaxis, np.newaxis, :]

        # select the combination of rows and columns, resulting in a broadcast indexing array
        # of shape (3, 8, 8)
        d[rows, cols] = 0 

        # draw timing pattern
        d[6, 8:-8] = 0
        d[8:-8, 6] = 0

        # draw alignment patterns as filled 5x5 squares
        align_cent = AlignmentPatterns.gen_alignment_centers(self._version)
        if len(align_cent):
            x = align_cent[:, 0]
            y = align_cent[:, 1]
            offsets: np.ndarray = np.arange(5)
            rows: np.ndarray = y[:, np.newaxis, np.newaxis] - 2 + offsets[np.newaxis, :, np.newaxis]  # adjust from alignment center to top-left corner
            cols: np.ndarray = x[:, np.newaxis, np.newaxis] - 2 + offsets[np.newaxis, np.newaxis, :]
            d[rows, cols] = 0

        # draw format information area
        d[:9, 8] = 0
        d[8, :9] = 0
        d[-8:, 8] = 0
        d[8, -8:] = 0

        # draw version information
        if self._version >= 7:
            vx, vy = -11, 0
            # version information 1 (upper right)
            d[vy:vy+6, vx:vx+3] = 0
            # version information 2 (lower left)
            d[vx:vx+3, vy:vy+6] = 0

        # check number of data modules against reference
        spec: QRCodeSymSpecs = QRCodeSymSpecs(self._version)
        if np.count_nonzero(d) != (spec.no_data_modules):
            raise ValueError("error in data mask generation")
        return d

    def _gen_function_patterns(self) -> np.ndarray:
        """
        Generate a 2D boolean array representing the function patterns for a QR-code symbol of this version (size).
        The function pattners drawn are the finder/alignment patterns and the timing patterns. Modules (pixels) defined by the 
        function patterns to be dark are set to 'True', remaining modules are set to 'False'.

        """
        num_mod: int = self._version.modules
        d: np.ndarray = np.zeros((num_mod, ) * 2, dtype=bool)

        # draw the finder patterns
        # create the upper-left coordinates of the 3 finder patterns as a (3, 2)-shaped array
        finder_ul: np.ndarray = np.array([[0, 0], [0, num_mod - 7], [num_mod - 7, 0]], dtype=int)
        x = finder_ul[:, 0]  # x (row) coordinates of the finder patterns' upper-left corner
        y = finder_ul[:, 1]  # y (column) coordinates of the finder patterns' upper-left corner

        # draw the outer borders (side length 7)
        br, bc = self._border(7)  # both shaped (N,)
        # broadcast the (3, 1)-shaped (column) array with (1, N) (row) into (3, N)
        rows: np.ndarray = y[:, np.newaxis] + br[np.newaxis, :]
        cols: np.ndarray = x[:, np.newaxis] + bc[np.newaxis, :]
        d[rows, cols] = True

        # draw the inner borders (side length 3)
        br, bc = self._border(3)
        rows: np.ndarray = y[:, np.newaxis] + 2 + br[np.newaxis, :]  # adjust from top-left of finder patterns
        cols: np.ndarray = x[:, np.newaxis] + 2 + bc[np.newaxis, :]
        d[rows, cols] = True

        d[y + 3, x + 3] = True  # draw the centers


        # draw alignment patterns
        align_cent = AlignmentPatterns.gen_alignment_centers(self._version)
        if len(align_cent):
            x = align_cent[:, 0]
            y = align_cent[:, 1]
            # consisting of a border sqaure of size 5
            br, bc = self._border(5)
            rows: np.ndarray = y[:, np.newaxis] - 2 + br[np.newaxis, :]  # adjust from the center to the top-left
            cols: np.ndarray = x[:, np.newaxis] - 2 + bc[np.newaxis, :]
            d[rows, cols] = True

            d[y, x] = True  # draw center

        # draw timing pattern
        d[6, 8:-8:2] = True
        d[8:-8:2, 6] = True

        return d



