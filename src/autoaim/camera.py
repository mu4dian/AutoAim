from __future__ import annotations

import os
import platform
import sys
from ctypes import byref, c_ubyte, cast, memset, sizeof
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .config import CameraConfig, HikConfig


_DLL_DIRECTORY_HANDLES: list[object] = []


class Camera(Protocol):
    def open(self) -> None: ...

    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


class OpenCVCamera:
    def __init__(self, source: int | str = 0) -> None:
        self.source = _coerce_source(source)
        self.capture: cv2.VideoCapture | None = None
        self.static_image: np.ndarray | None = None

    def open(self) -> None:
        if isinstance(self.source, str) and _is_image_file(self.source):
            self.static_image = cv2.imread(self.source)
            if self.static_image is None:
                raise RuntimeError(f"failed to read image source: {self.source}")
            return

        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            raise RuntimeError(f"failed to open OpenCV source: {self.source}")

    def read(self) -> np.ndarray | None:
        if self.static_image is not None:
            return self.static_image.copy()
        if self.capture is None:
            raise RuntimeError("OpenCVCamera is not opened")
        ok, frame = self.capture.read()
        return frame if ok else None

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None


class HikCamera:
    def __init__(self, cfg: HikConfig) -> None:
        self.cfg = cfg
        self.cam = None
        self.sdk = None
        self.opened = False
        self.grabbing = False

    def open(self) -> None:
        self.sdk = _load_mvs_sdk(self.cfg.sdk_path)
        self.sdk.MvCamera.MV_CC_Initialize()

        device_list = self.sdk.MV_CC_DEVICE_INFO_LIST()
        layer_type = (
            self.sdk.MV_GIGE_DEVICE
            | self.sdk.MV_USB_DEVICE
            | self.sdk.MV_GENTL_CAMERALINK_DEVICE
            | self.sdk.MV_GENTL_CXP_DEVICE
            | self.sdk.MV_GENTL_XOF_DEVICE
        )
        ret = self.sdk.MvCamera.MV_CC_EnumDevices(layer_type, device_list)
        _check_mvs(ret, "enum devices")
        if device_list.nDeviceNum == 0:
            raise RuntimeError("no Hikvision/MVS camera found")
        if self.cfg.device_index >= device_list.nDeviceNum:
            raise RuntimeError(
                f"camera index {self.cfg.device_index} out of range, found {device_list.nDeviceNum}"
            )

        self.cam = self.sdk.MvCamera()
        device_info = cast(
            device_list.pDeviceInfo[self.cfg.device_index],
            self.sdk.POINTER(self.sdk.MV_CC_DEVICE_INFO),
        ).contents

        ret = self.cam.MV_CC_CreateHandle(device_info)
        _check_mvs(ret, "create handle")
        ret = self.cam.MV_CC_OpenDevice(self.sdk.MV_ACCESS_Exclusive, 0)
        _check_mvs(ret, "open device")
        self.opened = True

        if device_info.nTLayerType in (self.sdk.MV_GIGE_DEVICE, self.sdk.MV_GENTL_GIGE_DEVICE):
            packet_size = self.cam.MV_CC_GetOptimalPacketSize()
            if int(packet_size) > 0:
                self.cam.MV_CC_SetIntValue("GevSCPSPacketSize", packet_size)

        ret = self.cam.MV_CC_SetEnumValue("TriggerMode", self.sdk.MV_TRIGGER_MODE_OFF)
        _check_mvs(ret, "set trigger mode off")
        if hasattr(self.cam, "MV_CC_SetBayerCvtQuality"):
            self.cam.MV_CC_SetBayerCvtQuality(1)

        ret = self.cam.MV_CC_StartGrabbing()
        _check_mvs(ret, "start grabbing")
        self.grabbing = True

    def read(self) -> np.ndarray | None:
        if self.sdk is None or self.cam is None:
            raise RuntimeError("HikCamera is not opened")

        frame = self.sdk.MV_FRAME_OUT()
        memset(byref(frame), 0, sizeof(frame))
        ret = self.cam.MV_CC_GetImageBuffer(frame, self.cfg.timeout_ms)
        if ret != 0 or frame.pBufAddr is None:
            return None

        try:
            width = int(frame.stFrameInfo.nWidth)
            height = int(frame.stFrameInfo.nHeight)
            rgb_size = width * height * 3
            dst_buffer = (c_ubyte * rgb_size)()

            convert = self.sdk.MV_CC_PIXEL_CONVERT_PARAM_EX()
            memset(byref(convert), 0, sizeof(convert))
            convert.nWidth = width
            convert.nHeight = height
            convert.pSrcData = frame.pBufAddr
            convert.nSrcDataLen = frame.stFrameInfo.nFrameLen
            convert.enSrcPixelType = frame.stFrameInfo.enPixelType
            convert.enDstPixelType = self.sdk.PixelType_Gvsp_RGB8_Packed
            convert.pDstBuffer = dst_buffer
            convert.nDstBufferSize = rgb_size

            ret = self.cam.MV_CC_ConvertPixelTypeEx(convert)
            _check_mvs(ret, "convert pixel type")

            rgb = np.frombuffer(dst_buffer, dtype=np.uint8, count=rgb_size).reshape(height, width, 3)
            return cv2.cvtColor(rgb.copy(), cv2.COLOR_RGB2BGR)
        finally:
            self.cam.MV_CC_FreeImageBuffer(frame)

    def close(self) -> None:
        if self.cam is not None:
            if self.grabbing:
                self.cam.MV_CC_StopGrabbing()
                self.grabbing = False
            if self.opened:
                self.cam.MV_CC_CloseDevice()
                self.opened = False
            self.cam.MV_CC_DestroyHandle()
            self.cam = None
        if self.sdk is not None:
            self.sdk.MvCamera.MV_CC_Finalize()
            self.sdk = None


def create_camera(cfg: CameraConfig) -> Camera:
    backend = cfg.backend.lower()
    if backend == "opencv":
        return OpenCVCamera(cfg.source)
    if backend == "hik":
        return HikCamera(cfg.hik)
    if backend == "auto":
        camera = None
        try:
            camera = HikCamera(cfg.hik)
            camera.open()
            return _AlreadyOpenedCamera(camera)
        except Exception:
            if camera is not None:
                camera.close()
            if not cfg.hik.fallback_to_opencv:
                raise
            return OpenCVCamera(cfg.source)
    raise ValueError(f"unsupported camera backend: {cfg.backend!r}")


class _AlreadyOpenedCamera:
    def __init__(self, camera: Camera) -> None:
        self.camera = camera

    def open(self) -> None:
        return None

    def read(self) -> np.ndarray | None:
        return self.camera.read()

    def close(self) -> None:
        self.camera.close()


def _load_mvs_sdk(sdk_path: str):
    sdk_root = Path(sdk_path)
    import_path = sdk_root / "MvImport"
    if not import_path.exists():
        env_path = os.getenv("MVCAM_COMMON_RUNENV")
        if env_path:
            import_path = Path(env_path) / "Samples" / "Python" / "MvImport"
    if not import_path.exists():
        raise RuntimeError(f"MvImport not found under MVS SDK path: {sdk_path}")

    import_path_str = str(import_path)
    if import_path_str not in sys.path:
        sys.path.insert(0, import_path_str)

    if platform.system() == "Windows":
        _prepare_windows_mvs_dll_path(sdk_root)

    import MvCameraControl_class as sdk

    return sdk


def _prepare_windows_mvs_dll_path(sdk_root: Path) -> None:
    arch_dir = "Win64_x64" if sys.maxsize > 2**32 else "Win32_i86"
    candidates = [
        Path(os.getenv("MVCAM_COMMON_RUNENV", "")) / "Runtime" / arch_dir,
        sdk_root.parents[2] / "Runtime" / arch_dir if len(sdk_root.parents) >= 3 else None,
        Path(r"C:\Program Files (x86)\Common Files\MVS\Runtime") / arch_dir,
        Path(r"C:\Program Files\Common Files\MVS\Runtime") / arch_dir,
    ]

    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        candidate_str = str(candidate)
        if candidate_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = candidate_str + os.pathsep + os.environ.get("PATH", "")
        add_dll_directory = getattr(os, "add_dll_directory", None)
        if add_dll_directory is not None:
            _DLL_DIRECTORY_HANDLES.append(add_dll_directory(candidate_str))
        return


def _check_mvs(ret: int, action: str) -> None:
    if ret != 0:
        raise RuntimeError(f"MVS {action} failed: 0x{ret:x}")


def _coerce_source(source: int | str) -> int | str:
    if isinstance(source, str) and source.isdigit():
        return int(source)
    return source


def _is_image_file(source: str) -> bool:
    return Path(source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
