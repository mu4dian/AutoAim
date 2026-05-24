from autoaim.protocol import build_cruise_frame, build_track_frame, encode_angle


def test_cruise_frame() -> None:
    assert build_cruise_frame() == bytes.fromhex("CC 00 00 00 00 00 00 00 AA")


def test_positive_track_frame() -> None:
    assert build_track_frame(15.0, 5.0) == bytes.fromhex("CC 01 00 0F 00 00 05 00 AA")


def test_negative_and_decimal_track_frame() -> None:
    assert build_track_frame(-3.5, 10.25) == bytes.fromhex("CC 01 01 03 32 00 0A 19 AA")


def test_angle_rounding_and_limit() -> None:
    assert encode_angle(1.239) == (0, 1, 24)
    assert encode_angle(-120.0) == (1, 99, 99)
