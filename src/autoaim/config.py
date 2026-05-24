from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    path: str = r"D:\Project\Python\AutoAim\train_drone_10k\weights\best.pt"
    device: str = "cpu"
    imgsz: int = 640
    conf: float = 0.35
    iou: float = 0.7


@dataclass
class HikConfig:
    sdk_path: str = r"D:\Application\MVS\Development\Samples\Python"
    device_index: int = 0
    timeout_ms: int = 1000
    fallback_to_opencv: bool = True


@dataclass
class CameraConfig:
    backend: str = "auto"
    source: int | str = 0
    hik: HikConfig = field(default_factory=HikConfig)


@dataclass
class SerialConfig:
    port: str | None = None
    baudrate: int = 115200
    timeout: float = 0.01


@dataclass
class ControlConfig:
    kp_yaw: float = 8.0
    kp_pitch: float = 6.0
    deadband_px: int = 8
    max_yaw: float = 10.0
    max_pitch: float = 8.0
    invert_yaw: bool = False
    invert_pitch: bool = False
    aim_offset_x: float = 0.0
    aim_offset_y: float = 0.0
    lost_frames_to_cruise: int = 5


@dataclass
class RuntimeConfig:
    dry_run: bool = False
    show: bool = False


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    serial: SerialConfig = field(default_factory=SerialConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)


def _set_known_fields(target: Any, values: dict[str, Any]) -> None:
    for key, value in values.items():
        if not hasattr(target, key):
            raise ValueError(f"unknown config key: {type(target).__name__}.{key}")

        current = getattr(target, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _set_known_fields(current, value)
        else:
            setattr(target, key, value)


def load_config(path: str | Path | None) -> AppConfig:
    cfg = AppConfig()
    if path is None:
        return cfg

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config must be a YAML mapping: {config_path}")

    _set_known_fields(cfg, raw)
    return cfg
