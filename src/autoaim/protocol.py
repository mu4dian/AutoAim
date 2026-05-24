from __future__ import annotations

FRAME_HEADER = 0xCC
FRAME_TAIL = 0xAA
MODE_CRUISE = 0x00
MODE_TRACK = 0x01
MAX_PROTOCOL_ANGLE = 99.99


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def encode_angle(angle: float) -> tuple[int, int, int]:
    """Encode a signed angle into sign, integer, decimal bytes."""
    limited = clamp(float(angle), -MAX_PROTOCOL_ANGLE, MAX_PROTOCOL_ANGLE)
    sign = 0x01 if limited < 0 else 0x00
    centi = min(int(round(abs(limited) * 100)), 9999)
    return sign, centi // 100, centi % 100


def build_frame(mode: int, yaw: float = 0.0, pitch: float = 0.0) -> bytes:
    if mode not in (MODE_CRUISE, MODE_TRACK):
        raise ValueError(f"unsupported mode: {mode!r}")

    yaw_sign, yaw_int, yaw_dec = encode_angle(yaw)
    pitch_sign, pitch_int, pitch_dec = encode_angle(pitch)
    return bytes(
        [
            FRAME_HEADER,
            mode,
            yaw_sign,
            yaw_int,
            yaw_dec,
            pitch_sign,
            pitch_int,
            pitch_dec,
            FRAME_TAIL,
        ]
    )


def build_cruise_frame() -> bytes:
    return build_frame(MODE_CRUISE, 0.0, 0.0)


def build_track_frame(yaw: float, pitch: float) -> bytes:
    return build_frame(MODE_TRACK, yaw, pitch)
