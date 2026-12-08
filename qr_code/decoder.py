
"""Public entry point for decoding QR-code images into text or bytes."""

from pathlib import Path

import numpy as np

from qr_code.bitstream import BitStream
from qr_code.data import DataDecoder
from qr_code.ec.ec_code import Code
from qr_code.geom import DataMask, QRGeom
from qr_code.image_decode import DecodedQRSymbol, ImageDecoder
from qr_code.mapping import ModuleMapping


class QRCodeDecoder:
    """Detect, error-correct, and decode a QR image from an image."""

    def decode(self, path: Path) -> bytes | str:
        im: ImageDecoder = ImageDecoder(path)
        qr: DecodedQRSymbol = im.decode_image()
    
        geom: QRGeom = QRGeom(qr.version)
        data_mask: DataMask = geom.get_data_mask()
        mapping: ModuleMapping = ModuleMapping(geom)
        ec_code: Code = Code.factory(qr.version, qr.ec_level)
    
        m: np.ndarray = qr.data 
        # apply data masking
        m = data_mask.apply_data_mask(m, qr.pattern_idx)
        # decode modules to codewords
        d: bytes = mapping.decode_data(m)
        # apply error-correction
        c: bytes = ec_code.decode(d)
        # reverse payload encoding mode (e.g. Byte/ECI mode)
        return DataDecoder().decode(BitStream(c), qr.version, qr.ec_level)



