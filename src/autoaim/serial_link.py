from __future__ import annotations

from .config import SerialConfig
from .protocol import build_cruise_frame, build_track_frame
from .types import AimCommand


class GimbalSerial:
    def __init__(self, cfg: SerialConfig) -> None:
        self.cfg = cfg
        self.serial = None

    def open(self) -> None:
        if not self.cfg.port:
            raise ValueError("serial port is required unless --dry-run is used")

        import serial

        self.serial = serial.Serial(
            port=self.cfg.port,
            baudrate=self.cfg.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=self.cfg.timeout,
            write_timeout=self.cfg.timeout,
        )

    def send_command(self, command: AimCommand) -> bytes:
        frame = (
            build_cruise_frame()
            if command.mode == 0
            else build_track_frame(command.yaw, command.pitch)
        )
        if self.serial is None:
            raise RuntimeError("serial port is not opened")
        self.serial.write(frame)
        return frame

    def close(self) -> None:
        if self.serial is not None:
            self.serial.close()
            self.serial = None
