"""Download the D-Fire YOLOv8n checkpoint and export the Pi runtime model."""
from pathlib import Path
import shutil
from urllib.request import urlretrieve

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "fire_smoke"
OUT.mkdir(parents=True, exist_ok=True)
checkpoint = OUT / "best.pt"
if not checkpoint.is_file():
    urlretrieve("https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt?download=true", checkpoint)
for imgsz, name in ((640, "fire_smoke_yolov8n.onnx"), (320, "fire_smoke_yolov8n_320.onnx")):
    exported = Path(YOLO(str(checkpoint)).export(format="onnx", imgsz=imgsz, opset=12, simplify=False, nms=False))
    target = OUT / name
    if exported.resolve() != target.resolve():
        shutil.copy2(exported, target)
    print(f"Installed {target} (imgsz={imgsz})")
