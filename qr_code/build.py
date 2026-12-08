"""Build complete QR symbols from error-corrected codewords."""

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
from PIL import Image

from qr_code.geom import DataMask, QRGeom
from qr_code.mapping import ModuleMapping
from qr_code.util import ECLevel, FormatCoder, QRVersion, VersionCoder


class QRCodeSymbol(ABC):
    """Final rendered-symbol interface."""

    @abstractmethod
    def as_image(self, size: int | None = None) -> Image.Image:
        """Convert and return the QR-code symbol as PIL image (with an optional
        configurable size).

        :param size: The dimensions of the returned square image (width and size),
        defaults to None (every pixel is 1 module)
        :return: The resulting QR-code symbol
        """

class QRCodeSymbolFunctionPatternStage(ABC):
    """Builder stage for scoring masks and adding QR metadata fields."""

    @abstractmethod
    def evaluate_penalty(self) -> int:
        """Calculate and return the data mask pattern penalty score of the applied
        data mask.
        """

    @abstractmethod
    def with_version_information(self) -> QRCodeSymbol:
        """Encode and add the Version and Format Information fields.
        """

class QRCodeSymbolDataPatternStage(ABC):
    """Builder stage for adding fixed-position function patterns."""

    @abstractmethod
    def with_function_pattern(self) -> QRCodeSymbolFunctionPatternStage:
        """Add the fixed-position function pattern fields (e.g. finder/alignment pattern).
        """

class QRCodeSymbolData(ABC):
    """Builder stage for selecting and applying a data mask."""

    @abstractmethod
    def with_pattern(self, pattern_idx: int) -> QRCodeSymbolDataPatternStage:
        """Apply the data mask pattern of the given pattern index to the encoded data.

        """

    @abstractmethod
    def with_best_pattern(self) -> QRCodeSymbolDataPatternStage:
        """Apply the data mask pattern with the lowest penalty to the encoded data.
        """


class QRCodeSymbolBuilder:
    """Create QR symbol-building stages for a specific version."""


    def __init__(self, version: QRVersion) -> None:
        """Builder class for the step-by-step encoding of data output of the error-correction stage
        into a QR-code symbol.

        :param version: The version of the resulting QR-code symbols
        """
        self._version: QRVersion = version
        geom: QRGeom = QRGeom(version)

        self._function_patterns: np.ndarray = geom._gen_function_patterns()
        self._mask: DataMask = geom.get_data_mask()
        self._mapping: ModuleMapping = ModuleMapping(geom)  # the codeword-to-module mapping of symbols of this version


    @property
    def version(self) -> QRVersion:
        return self._version

    # mask object for masking the data area of symbols of this version
    def mask(self) -> DataMask:
        return self._mask

    # the fixed-position function patterns of QR code symbols of this version
    def function_patterns(self) -> np.ndarray:
        return np.copy(self._function_patterns)
    
    def encode(self, data: bytes, ec_level: ECLevel) -> QRCodeSymbolData:
        """Encode the payload as modules of the data area of a QR-code symbol.

        :param data: The ouput data of the error-correction stage, must match in length the codeword capacity of QR-code symbols of this size.
        :param ec_level: The error-correction level used in creating the input data. Used for encoding into the 'Format Information' field.
        :return: A building stag representing the encoded data in a QR-code symbol.
        """
        return _QRCodeSymbolDataImpl(self, ec_level, self._mapping.encode_data(data))

class _QRCodeSymbolDataImpl(QRCodeSymbolData, QRCodeSymbolDataPatternStage,
                           QRCodeSymbolFunctionPatternStage, QRCodeSymbol):
    """Mutable implementation of the staged QR symbol-building interfaces."""

    def __init__(self, builder: QRCodeSymbolBuilder, ec_level: ECLevel, m: np.ndarray) -> None:
        """Implementation of the different building stages of the QR-code symbol

        :param builder: The underyling builder object, providing access to version-specific objects like data mask
        :param ec_level: The intended target error correction level
        :param m: The QR-code module matrix containing the encoded data in the data area. Must be a boolean 2D-matrix.
        """
        self._version: QRVersion = builder.version
        self._ec_level: ECLevel = ec_level
        self._builder: QRCodeSymbolBuilder = builder
        self._best_pattern: int = 0  # preliminary index of best data masking pattern, will be correctly determined in 'with_best_pattern'

        num_modules: int = self._version.modules

        if m.ndim != 2 or m.shape != ((num_modules, ) * 2):
            raise ValueError("invalid array shape")
        if not np.isdtype(m.dtype, "bool"):
            raise ValueError("invalid dtype")
        self._m: np.ndarray = m

    def _encode_version_format(self, mask_pattern: int, ec_level: ECLevel):
        fc: FormatCoder = FormatCoder()
        vc: VersionCoder = VersionCoder()

        format_info: int = fc.encode(ec_level, mask_pattern)

        # 15-bit array
        format_bits: np.ndarray = np.unpackbits(
            np.array([(format_info >> 8) & 0xFF, format_info & 0xFF], dtype=np.uint8))[1:].astype(bool)
        self._m[8, -8:] = format_bits[-8:]  # upper-right, horizontal
        self._m[[0, 1, 2, 3, 4, 5, 7, 8], 8] = format_bits[-8:][::-1]  # upper-left, vertical
        self._m[-7:, 8] = format_bits[:7][::-1]  # lower-left, vertical
        self._m[8, [0, 1, 2, 3, 4, 5, 7]] = format_bits[:7]  # upper-left horizontal
        self._m[-8, 8] = True  # single always-dark module

        if self._version >= 7:
            version_info: int = vc.encode(self._version)
            # convert to 18-element bool array
            version_bits: np.ndarray = np.array(
                [(version_info >> bit) & 1 for bit in range(18)], dtype=bool
            ).reshape(6, 3)
            self._m[-11 : -8, :6] = version_bits.T  # lower-left
            self._m[:6, -11 : -8] = version_bits  # upper-right


    def copy(self) -> Self:
        """Create a copy of this object referencing the same builder object,
        but with a copy of the data array
        """
        return type(self)(self._builder, self._ec_level, np.copy(self._m))

    def with_pattern(self, pattern_idx: int) -> QRCodeSymbolDataPatternStage:
        self._m = self._builder.mask().apply_data_mask(self._m, pattern_idx)
        return self

    def with_function_pattern(self) -> QRCodeSymbolFunctionPatternStage:
        self._m |= self._builder.function_patterns()  # add fixed-position function patterns
        return self

    def evaluate_penalty(self) -> int:
        return self._builder.mask().eval_pattern_penalty(self._m)

    def with_best_pattern(self) -> QRCodeSymbolDataPatternStage:
        # find index of pattern with least penalty
        self._best_pattern = int(np.argmin(np.array(
            [self.copy().with_pattern(i).with_function_pattern().evaluate_penalty() for i in range(8)])))
        return self.with_pattern(self._best_pattern)  # apply that pattern
        
    def with_version_information(self) -> QRCodeSymbol:
        self._encode_version_format(self._best_pattern, self._ec_level)
        return self

    def as_image(self, size: int | None = None) -> Image.Image:
        canvas = np.ones(np.array(self._m.shape) + 8, dtype=bool)
        canvas[4:-4, 4:-4] = ~self._m  # surround with quiet zone
        img: Image.Image = Image.fromarray(canvas)  # automatically detects '1' mode
        if size is not None:
            img = img.resize((size, size), resample=Image.Resampling.NEAREST)
        return img
