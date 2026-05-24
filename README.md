# AutoAim

RoboMaster 雷达机器人视觉上位机。程序从海康工业相机或 OpenCV 视频源读取图像，使用 YOLO11 检测无人机标志，根据目标中心偏差计算云台相对修正角，并按 `protocol.md` 向 STM32 下位机发送 9 字节控制帧。

## Quick Start

```powershell
uv sync
uv run pytest
uv run autoaim run --config config.example.yaml --dry-run --source train_drone_10k\val_batch0_labels.jpg --show
```

接实机时指定串口：

```powershell
uv run autoaim run --config config.example.yaml --camera hik --serial COMx --show
```

Linux 迁移时把 `serial.port` 改成 `/dev/ttyUSB0` 一类设备，并确认 MVS SDK Python 示例路径。
