from qr_code.encoder import QRCodeEncoder


if __name__ == "__main__":
    encoder = QRCodeEncoder()

    # encode a simple text (using Latin-1 encoding) with automatically chosen QR-code version (size) and default error correction level
    m = encoder.encode_text("https://en.wikipedia.org")

    # decode text as UTF-8 with arbitrarily chosen version (size) and correction level
    # m = encoder.encode_text_utf8("hello, world! 🚀", version=20, ec_level="Q")

    # encode raw bytes
    # m = encoder.encode_bytes(bytes(i for i in range(32)))

    # save to file
    m.save("code1.png")
