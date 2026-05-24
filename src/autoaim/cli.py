from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from .camera import create_camera
from .config import load_config
from .control import compute_aim_command
from .detector import YoloDetector
from .protocol import MODE_CRUISE, MODE_TRACK, build_cruise_frame, build_track_frame
from .serial_link import GimbalSerial
from .visualize import draw_debug


def main() -> None:
    parser = argparse.ArgumentParser(prog="autoaim")
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="run the vision control loop")
    run_parser.add_argument("--config", default="config.example.yaml", help="YAML config path")
    run_parser.add_argument("--serial", dest="serial_port", help="serial port, for example COM6")
    run_parser.add_argument("--camera", choices=["auto", "hik", "opencv"], help="camera backend override")
    run_parser.add_argument("--source", help="OpenCV source override: camera index, video, or image")
    run_parser.add_argument("--dry-run", action="store_true", help="do not open serial, print frames instead")
    run_parser.add_argument("--show", action="store_true", help="show debug window")
    run_parser.add_argument("--once", action="store_true", help="process one frame and exit")

    args = parser.parse_args()
    if args.command in (None, "run"):
        run(args)
    else:
        parser.error(f"unknown command: {args.command}")


def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.serial_port:
        cfg.serial.port = args.serial_port
    if args.camera:
        cfg.camera.backend = args.camera
    if args.source is not None:
        cfg.camera.source = _parse_source(args.source)
        if args.camera is None:
            cfg.camera.backend = "opencv"
    if args.dry_run:
        cfg.runtime.dry_run = True
    if args.show:
        cfg.runtime.show = True

    detector = YoloDetector(cfg.model)
    camera = create_camera(cfg.camera)
    link = None if cfg.runtime.dry_run else GimbalSerial(cfg.serial)
    lost_frames = 0
    last_mode: int | None = None

    camera.open()
    if link is not None:
        link.open()

    print("autoaim started. Press q in the debug window or Ctrl+C to stop.")
    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("no frame, stopping")
                break

            detections = detector.detect(frame)
            h, w = frame.shape[:2]
            command, lost_frames = compute_aim_command(
                detections=detections,
                frame_width=w,
                frame_height=h,
                cfg=cfg.control,
                lost_frames=lost_frames,
            )

            frame_bytes = _send_or_print(command, link, cfg.runtime.dry_run)
            if command.mode != last_mode:
                print(
                    f"mode={'TRACK' if command.mode == MODE_TRACK else 'CRUISE'} "
                    f"yaw={command.yaw:+.2f} pitch={command.pitch:+.2f} frame={frame_bytes.hex(' ').upper()}"
                )
                last_mode = command.mode

            if cfg.runtime.show:
                cv2.imshow("autoaim", draw_debug(frame, detections, command))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if _is_static_image_source(cfg.camera.source):
                if args.once or not cfg.runtime.show:
                    break
                time.sleep(0.03)
            elif args.once:
                break
    except KeyboardInterrupt:
        print("stopped by user")
    finally:
        if link is not None:
            link.close()
        camera.close()
        if cfg.runtime.show:
            cv2.destroyAllWindows()


def _send_or_print(command, link: GimbalSerial | None, dry_run: bool) -> bytes:
    frame = (
        build_cruise_frame()
        if command.mode == MODE_CRUISE
        else build_track_frame(command.yaw, command.pitch)
    )
    if dry_run:
        return frame
    if link is None:
        raise RuntimeError("serial link is not available")
    return link.send_command(command)


def _parse_source(source: str) -> int | str:
    return int(source) if source.isdigit() else source


def _is_static_image_source(source: int | str) -> bool:
    if isinstance(source, int):
        return False
    return Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


if __name__ == "__main__":
    main()
