from __future__ import annotations

from .config import ControlConfig
from .protocol import MODE_CRUISE, MODE_TRACK, clamp
from .types import AimCommand, Detection


def select_target(detections: list[Detection]) -> Detection | None:
    if not detections:
        return None
    return max(detections, key=lambda det: (det.confidence, det.area))


def compute_track_command(
    target: Detection,
    frame_width: int,
    frame_height: int,
    cfg: ControlConfig,
) -> AimCommand:
    target_x, target_y = target.center
    desired_x = frame_width / 2.0 + cfg.aim_offset_x
    desired_y = frame_height / 2.0 + cfg.aim_offset_y

    err_x = target_x - desired_x
    err_y = target_y - desired_y
    if abs(err_x) < cfg.deadband_px:
        err_x = 0.0
    if abs(err_y) < cfg.deadband_px:
        err_y = 0.0

    norm_x = err_x / max(frame_width / 2.0, 1.0)
    norm_y = err_y / max(frame_height / 2.0, 1.0)

    yaw = cfg.kp_yaw * norm_x
    pitch = -cfg.kp_pitch * norm_y

    if cfg.invert_yaw:
        yaw = -yaw
    if cfg.invert_pitch:
        pitch = -pitch

    yaw = clamp(yaw, -abs(cfg.max_yaw), abs(cfg.max_yaw))
    pitch = clamp(pitch, -abs(cfg.max_pitch), abs(cfg.max_pitch))
    return AimCommand(mode=MODE_TRACK, yaw=yaw, pitch=pitch, target=target)


def compute_aim_command(
    detections: list[Detection],
    frame_width: int,
    frame_height: int,
    cfg: ControlConfig,
    lost_frames: int,
) -> tuple[AimCommand, int]:
    target = select_target(detections)
    if target is not None:
        return compute_track_command(target, frame_width, frame_height, cfg), 0

    lost_frames += 1
    if lost_frames >= cfg.lost_frames_to_cruise:
        return AimCommand(mode=MODE_CRUISE), lost_frames
    return AimCommand(mode=MODE_TRACK), lost_frames
