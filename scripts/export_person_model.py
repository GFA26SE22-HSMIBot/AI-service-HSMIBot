"""Export the pinned COCO YOLOv8n checkpoint to a fixed 320px ONNX artifact.

Development-only command: python scripts/export_person_model.py
Requires ultralytics and its export dependencies. The binary stays under
models/ (ignored by Git); deployment must provision the hash-checked artifact.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request


SOURCE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n.pt"
SOURCE_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
DESTINATION = Path(__file__).resolve().parents[1] / "models" / "yolov8n_person_320.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    from ultralytics import YOLO
    import onnxruntime as ort

    with tempfile.TemporaryDirectory(prefix="hsmibot-person-export-") as directory:
        checkpoint = Path(directory) / "yolov8n.pt"
        urllib.request.urlretrieve(SOURCE, checkpoint)
        if sha256(checkpoint) != SOURCE_SHA256:
            raise RuntimeError("official checkpoint checksum mismatch")
        exported = Path(YOLO(str(checkpoint)).export(format="onnx", imgsz=320,
                                                      device="cpu", simplify=False))
        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        if session.get_inputs()[0].shape != [1, 3, 320, 320] or session.get_outputs()[0].shape[1] != 84:
            raise RuntimeError("unexpected exported ONNX shape")
        DESTINATION.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, DESTINATION)
        print(f"{DESTINATION} sha256={sha256(DESTINATION)}")


if __name__ == "__main__":
    main()
