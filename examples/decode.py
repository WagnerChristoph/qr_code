
from pathlib import Path

from qr_code.decoder import QRCodeDecoder


if __name__ == "__main__":
    print(QRCodeDecoder().decode(Path("path/to/image.png")))