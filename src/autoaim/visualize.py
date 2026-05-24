from __future__ import annotations

import cv2
import numpy as np

from .protocol import MODE_TRACK
from .types import AimCommand, Detection


def draw_debug(frame: np.ndarray, detections: list[Detection], command: AimCommand) -> np.ndarray:
    output = frame.copy()
    h, w = output.shape[:2]
    center = (w // 2, h // 2)
    cv2.drawMarker(output, center, (255, 255, 255), cv2.MARKER_CROSS, 20, 1)

    for det in detections:
        color = (0, 255, 0) if det is command.target else (80, 180, 255)
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(output, p1, p2, color, 2)
        cv2.putText(
            output,
            f"{det.confidence:.2f}",
            (p1[0], max(20, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    if command.target is not None:
        tx, ty = command.target.center
        cv2.drawMarker(output, (int(tx), int(ty)), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

    mode_text = "TRACK" if command.mode == MODE_TRACK else "CRUISE"
    cv2.putText(
        output,
        f"{mode_text} yaw={command.yaw:+.2f} pitch={command.pitch:+.2f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255) if command.mode == MODE_TRACK else (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return output
