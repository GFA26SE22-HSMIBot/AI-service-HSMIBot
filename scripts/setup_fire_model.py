"""Download the D-Fire YOLOv8n checkpoint and export Pi/VPS runtime models.

Exports:
  - fire_smoke_yolov8n.onnx       (fixed imgsz=640, letterbox rollback)
  - fire_smoke_yolov8n_320.onnx   (fixed imgsz=320, legacy)
  - fire_smoke_yolov8n_dyn.onnx   (dynamic HxW for native pad-only inference)
"""
from pathlib import Path
import shutil
from urllib.request import urlretrieve

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "fire_smoke"
OUT.mkdir(parents=True, exist_ok=True)
checkpoint = OUT / "best.pt"
if not checkpoint.is_file():
    urlretrieve(
        "https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt?download=true",
        checkpoint,
    )

for imgsz, name, dynamic in (
    (640, "fire_smoke_yolov8n.onnx", False),
    (320, "fire_smoke_yolov8n_320.onnx", False),
    (640, "fire_smoke_yolov8n_dyn.onnx", True),
):
    model = YOLO(str(checkpoint))
    exported = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=12,
            simplify=False,
            nms=False,
            dynamic=dynamic,
        )
    )
    target = OUT / name
    if exported.resolve() != target.resolve():
        shutil.copy2(exported, target)
    print(f"Installed {target} (imgsz={imgsz}, dynamic={dynamic})")
