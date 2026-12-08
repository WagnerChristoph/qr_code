"""Public QR image encoder for Latin-1 text, UTF-8 text, and raw bytes."""

from typing import Literal

from PIL import Image

from qr_code.ec.ec_code import Code
from qr_code.build import QRCodeSymbolBuilder
from qr_code.data import BinaryDataEncoder, EncodingResult, SimpleStringEncoder, UTF8StringEncoder
from qr_code.util import ECLevel, QRVersion



class QRCodeEncoder:
    """Encode supported payloads as QR-code images."""

    def encode_text(self, text: str, version: int | None = None, ec_level: Literal["L", "M", "Q", "H"] = "M") -> Image.Image:
        v: QRVersion | None = None
        if version is not None:
            v = QRVersion(version)
        ec_l: ECLevel = ECLevel(ec_level)

        text_encoder = SimpleStringEncoder(version=v, ec_level=ec_l, escape_backslash=False)
        encoding_result: EncodingResult = text_encoder.encode(text)

        return self._encode(encoding_result)


    def encode_text_utf8(self, text: str, version: int | None = None, ec_level: Literal["L", "M", "Q", "H"] = "M") -> Image.Image:
        v: QRVersion | None = None
        if version is not None:
            v = QRVersion(version)
        ec_l: ECLevel = ECLevel(ec_level)

        text_encoder = UTF8StringEncoder(version=v, ec_level=ec_l, escape_backslash=False)
        encoding_result: EncodingResult = text_encoder.encode(text)
        return self._encode(encoding_result)

    def encode_bytes(self, data: bytes, version: int | None = None, ec_level: Literal["L", "M", "Q", "H"] = "M") -> Image.Image:
        v: QRVersion | None = None
        if version is not None:
            v = QRVersion(version)
        ec_l: ECLevel = ECLevel(ec_level)

        data_encoder = BinaryDataEncoder(version=v, ec_level=ec_l)
        encoding_result: EncodingResult = data_encoder.encode(data)
        return self._encode(encoding_result)

    
    def _encode(self, r: EncodingResult) -> Image.Image:
        code: Code = Code.factory(r.version, r.ec_level)
        enc_payload: bytes = code.encode(r.data)

        builder = QRCodeSymbolBuilder(r.version)
        module_size = 10  # default size
        image_size = (r.version.modules + 8) * module_size
        return builder.encode(enc_payload, r.ec_level).with_best_pattern().with_function_pattern().with_version_information().as_image(size=image_size)



