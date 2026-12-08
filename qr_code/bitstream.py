"""MSB-first bitstream utilities used to build and parse QR payloads."""

from __future__ import annotations

from collections.abc import Iterable


class BitStream:
    """Mutable MSB-first bitstream utility with a movable read cursor."""

    def __init__(self, initial_bytes: bytes | bytearray | Iterable[int] = ()) -> None:
        self._bits: list[int] = []
        self._pos: int = 0
        if initial_bytes:
            self.put_bytes(initial_bytes)

    def clear(self) -> None:
        self._bits.clear()
        self._pos = 0

    def __len__(self) -> int:
        """Total number of bits stored in the stream."""
        return len(self._bits)

    @property
    def position(self) -> int:
        """Current bit read position (0 = start)."""
        return self._pos

    @property
    def remaining_bits(self) -> int:
        """Number of unread bits remaining from the current cursor position."""
        return len(self._bits) - self._pos

    @property
    def is_byte_aligned(self) -> bool:
        """Whether the total number of stored bits is divisible by 8."""
        return len(self._bits) % 8 == 0

    # --- Appending (Encoding / Writing) ---

    def put_bits(self, value: int, num_bits: int) -> None:
        """Append `num_bits` (MSB first) from non-negative integer `value`."""
        if num_bits < 0:
            raise ValueError("num_bits must be non-negative")
        if value < 0:
            raise ValueError("value must be non-negative")
        if num_bits > 0 and value >= (1 << num_bits):
            raise ValueError(f"value {value} does not fit in {num_bits} bits")

        for shift in range(num_bits - 1, -1, -1):
            self._bits.append((value >> shift) & 1)

    def put_bit(self, bit: int | bool) -> None:
        """Append a single bit (0 or 1)."""
        self._bits.append(1 if bit else 0)

    def put_bytes(self, data: bytes | bytearray | Iterable[int]) -> None:
        """Append all bytes (8 bits each, MSB first) from `data`."""
        raw = bytes(data)
        for byte in raw:
            self.put_bits(byte, 8)

    # --- Cursor / Rewind Controls ---

    def rewind(self, num_bits: int) -> None:
        """Move the read cursor backward by `num_bits` (clamped at 0 or raising on negative)."""
        if num_bits < 0:
            raise ValueError("num_bits must be non-negative")
        if num_bits > self._pos:
            raise ValueError(
                    f"Cannot rewind {num_bits} bits from position {self._pos}"
            )
        self._pos -= num_bits

    def rewind_to_start(self) -> None:
        """Reset the read cursor to bit index 0."""
        self._pos = 0

    # --- Pulling (Decoding / Reading via Cursor) ---

    def pull_bits(self, num_bits: int) -> int:
        """Read `num_bits` from `_pos` as an integer and advance `_pos` without deleting bits."""
        if num_bits < 0:
            raise ValueError("num_bits must be non-negative")
        if num_bits > self.remaining_bits:
            raise ValueError(
                    f"Not enough bits remaining: requested {num_bits}, available {self.remaining_bits}"
            )

        end = self._pos + num_bits
        value = 0
        for b in self._bits[self._pos : end]:
            value = (value << 1) | b
        self._pos = end
        return value

    def pull_bit(self) -> int:
        """Read a single bit (0 or 1) at `_pos` and advance `_pos` by 1."""
        return self.pull_bits(1)

    def pull_bytes(self, num_bytes: int) -> bytes:
        """Read `num_bytes` bytes (8 bits each) from `_pos` and advance `_pos`."""
        if num_bytes < 0:
            raise ValueError("num_bytes must be non-negative")
        return bytes(self.pull_bits(8) for _ in range(num_bytes))

    # --- Export ---

    def to_bytes(self) -> bytes:
        """Export entire bitstream as `bytes` if total bit length is divisible by 8."""
        if not self.is_byte_aligned:
            raise ValueError(
                    f"Bit length ({len(self._bits)}) is not divisible by 8; cannot export to bytes."
            )

        out = bytearray()
        for i in range(0, len(self._bits), 8):
            byte = 0
            for b in self._bits[i : i + 8]:
                byte = (byte << 1) | b
            out.append(byte)
        return bytes(out)

    # --- ECI Designator (1 to 3 bytes per ISO/IEC 18004) ---

    @staticmethod
    def encode_eci_designator(eci_assignment: int) -> bytes:
        """Encode an ECI assignment number (0..999999) into a 1-, 2-, or 3-byte designator."""
        if 0 <= eci_assignment <= 127:
            return bytes([eci_assignment])
        if 128 <= eci_assignment <= 16383:
            encoded = 0x8000 | eci_assignment
            return encoded.to_bytes(2, "big")
        if 16384 <= eci_assignment <= 999999:
            encoded = 0xC00000 | eci_assignment
            return encoded.to_bytes(3, "big")
        raise ValueError(f"ECI assignment out of range (0..999999): {eci_assignment}")

    def put_eci_designator(self, eci_assignment: int) -> None:
        """Append a 1-, 2-, or 3-byte ECI assignment designator to the stream."""
        self.put_bytes(self.encode_eci_designator(eci_assignment))

    def pull_eci_designator(self) -> int:
        """Read and decode a 1-, 2-, or 3-byte ECI assignment designator at `_pos`."""
        if self.remaining_bits < 8:
            raise ValueError("Not enough bits for ECI designator")

        start_pos = self._pos
        first_byte = self.pull_bits(8)

        if (first_byte & 0x80) == 0:
            return first_byte
        if (first_byte & 0xC0) == 0x80:
            if self.remaining_bits < 8:
                self._pos = start_pos
                raise ValueError("Not enough bits for 2-byte ECI designator")
            second_byte = self.pull_bits(8)
            return ((first_byte & 0x3F) << 8) | second_byte
        if (first_byte & 0xE0) == 0xC0:
            if self.remaining_bits < 16:
                self._pos = start_pos
                raise ValueError("Not enough bits for 3-byte ECI designator")
            second_byte, third_byte = self.pull_bits(8), self.pull_bits(8)
            return ((first_byte & 0x1F) << 16) | (second_byte << 8) | third_byte

        self._pos = start_pos
        raise ValueError(f"Invalid ECI leading byte: 0x{first_byte:02X}")