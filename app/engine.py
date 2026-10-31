from dataclasses import dataclass
import cv2
import numpy as np

from .config import Settings


@dataclass
class FaceEmbedding:
    embedding: np.ndarray
    bbox: tuple[int, int, int, int]
    quality: float


class FaceEngine:
    """InsightFace adapter. The model is loaded once at process startup."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.app = None

    def load(self) -> None:
        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name=self.settings.model_name,
            root=self.settings.model_root,
            providers=self.settings.provider_list,
        )
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    @property
    def loaded(self) -> bool:
        return self.app is not None

    def extract(self, image: bytes) -> list[FaceEmbedding]:
        if not self.loaded:
            raise RuntimeError("face model is not ready")
        array = np.frombuffer(image, dtype=np.uint8)
        frame = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("image is not a valid JPEG/PNG/WebP image")
        faces = self.app.get(frame)
        output: list[FaceEmbedding] = []
        for face in faces:
            x1, y1, x2, y2 = [int(value) for value in face.bbox]
            width, height = x2 - x1, y2 - y1
            if min(width, height) < self.settings.min_face_size:
                continue
            embedding = np.asarray(face.normed_embedding, dtype=np.float32)
            quality = self._quality(frame, x1, y1, x2, y2)
            output.append(FaceEmbedding(embedding=embedding, bbox=(x1, y1, x2, y2), quality=quality))
        return output

    @staticmethod
    def _quality(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
        height, width = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0)
        size_score = min(1.0, min(crop.shape[:2]) / 160.0)
        return round(0.7 * sharpness + 0.3 * size_score, 4)


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0 or right_norm == 0:
        return -1.0
    return float(np.dot(left, right) / (left_norm * right_norm))
