# QR code

A small Python implementation of QR-code encoding and decoding.  
This is a small implementation for personal, educational purposes and learning about Reed-Solomon Codes. It supports only a subset of QR modes and uses a basic image detector; it is not intended for production use or guaranteed to handle every QR image or scanning condition.

## Functionality

- Encodes Latin-1 text, UTF-8 text, or raw bytes into QR images (with selectable or auto-selected QR-code version and error-correction level).
- Supports QR versions 1–40 and error-correction levels L, M, Q, and H (no support for Micro QR-codes).
- Decodes QR images to text or bytes for the supported Byte and ECI Byte modes.
- Includes QR module placement, masking, format/version information, and Reed–Solomon error correction.

[`QRCodeEncoder`](/qr_code/encoder.py) provides `encode_text`, `encode_text_utf8`, and `encode_bytes`, returning PIL images. [`QRCodeDecoder.decode(path)`](/qr_code/decoder.py) accepts an image path and returns text or bytes. The project requires Python 3.14 or newer; dependencies are listed in `pyproject.toml`.
See also [examples](/examples/).

