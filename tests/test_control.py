from autoaim.config import ControlConfig
from autoaim.control import compute_aim_command, compute_track_command, select_target
from autoaim.protocol import MODE_CRUISE, MODE_TRACK
from autoaim.types import Detection


def box(cx: float, cy: float, size: float = 20.0, conf: float = 0.9) -> Detection:
    half = size / 2.0
    return Detection(cx - half, cy - half, cx + half, cy + half, conf)


def test_select_target_prefers_confidence_then_area() -> None:
    small = box(100, 100, size=10, conf=0.8)
    large = box(120, 100, size=40, conf=0.8)
    high_conf = box(140, 100, size=10, conf=0.9)
    assert select_target([small, large]) == large
    assert select_target([large, high_conf]) == high_conf


def test_center_target_outputs_zero() -> None:
    cmd = compute_track_command(box(320, 240), 640, 480, ControlConfig())
    assert cmd.mode == MODE_TRACK
    assert cmd.yaw == 0
    assert cmd.pitch == 0


def test_direction_and_deadband() -> None:
    cfg = ControlConfig(kp_yaw=8, kp_pitch=6, deadband_px=8)
    assert compute_track_command(box(400, 240), 640, 480, cfg).yaw > 0
    assert compute_track_command(box(320, 300), 640, 480, cfg).pitch < 0
    assert compute_track_command(box(326, 246), 640, 480, cfg).yaw == 0
    assert compute_track_command(box(326, 246), 640, 480, cfg).pitch == 0


def test_limit_and_invert() -> None:
    cfg = ControlConfig(kp_yaw=50, kp_pitch=50, max_yaw=10, max_pitch=8, invert_yaw=True)
    cmd = compute_track_command(box(640, 0), 640, 480, cfg)
    assert cmd.yaw == -10
    assert cmd.pitch == 8


def test_no_detection_waits_then_enters_cruise_command() -> None:
    cfg = ControlConfig(lost_frames_to_cruise=3)

    cmd, lost = compute_aim_command([], 640, 480, cfg, lost_frames=0)
    assert cmd.mode == MODE_TRACK
    assert lost == 1

    cmd, lost = compute_aim_command([], 640, 480, cfg, lost_frames=2)
    assert cmd.mode == MODE_CRUISE
    assert lost == 3
