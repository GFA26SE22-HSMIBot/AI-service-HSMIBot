from dataclasses import dataclass
import hashlib
from pathlib import Path
import cv2
import numpy as np

from .config import Settings


@dataclass
class FaceEmbedding:
    embedding: np.ndarray
    bbox: tuple[int, int, int, int]
    quality: float
    detection_score: float = 0.0
    landmarks: np.ndarray | None = None


@dataclass
class DetectedFace:
    """A face found by SCRFD that has not been embedded yet."""

    bbox: tuple[int, int, int, int]
    quality: float
    detection_score: float
    landmarks: np.ndarray


@dataclass(frozen=True)
class DroppedFace:
    """SCRFD hit discarded before tracking (size filter). For debug/offline only."""

    bbox: tuple[int, int, int, int]
    detection_score: float
    face_size: int
    quality: float
    reason: str


class _AlignedFace:
    """Minimal stand-in for insightface's Face: input `kps`, output `embedding`."""

    def __init__(self, kps: np.ndarray):
        self.kps = kps
        self.embedding = None


class FaceEngine:
    """InsightFace adapter. The model is loaded once at process startup."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.app = None
        self.model_fingerprint = settings.effective_model_fingerprint

    def load(self) -> None:
        from insightface.app import FaceAnalysis

        self.app = None
        pack_root = Path(self.settings.model_root) / "models" / self.settings.model_name
        model_files = [
            pack_root / self.settings.detector_filename,
            pack_root / self.settings.recognizer_filename,
        ]
        if not all(path.is_file() for path in model_files):
            raise FileNotFoundError(f"model pack is missing required files under {pack_root}")
        hashes = []
        for path in model_files:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            hashes.append(digest.hexdigest())
        candidate = FaceAnalysis(
            name=self.settings.model_name,
            root=self.settings.model_root,
            allowed_modules=["detection", "recognition"],
            providers=self.settings.provider_list,
        )
        candidate.prepare(ctx_id=0, det_size=(self.settings.det_size, self.settings.det_size))
        # FaceAnalysis scans the entire pack. Reject an ambiguous pack selecting
        # different weights from the files whose hashes identify our embeddings.
        for task, expected in zip(("detection", "recognition"), model_files):
            selected = getattr(candidate.models.get(task), "model_file", None)
            if selected is None or Path(selected).resolve() != expected.resolve():
                raise RuntimeError(f"loaded {task} weights do not match configured model file")
        if self.settings.onnx_intra_op_threads > 0 or self.settings.onnx_recognition_threads > 0:
            self._limit_threads(candidate)
        self.model_fingerprint = hashlib.sha256("|".join(hashes).encode()).hexdigest()
        self.app = candidate

    def _limit_threads(self, candidate) -> None:
        # insightface 0.7.3 forwards only providers to its sessions, so thread
        # limits require recreating them from the same verified weight files.
        import onnxruntime

        threads = {
            "detection": self.settings.onnx_intra_op_threads,
            # The live worker runs recognition beside detection; it may get its own share.
            "recognition": self.settings.onnx_recognition_threads or self.settings.onnx_intra_op_threads,
        }
        for task, count in threads.items():
            if count <= 0:
                continue
            options = onnxruntime.SessionOptions()
            options.intra_op_num_threads = count
            options.inter_op_num_threads = 1
            model = candidate.models[task]
            model.session = onnxruntime.InferenceSession(
                model.model_file, sess_options=options, providers=self.settings.provider_list
            )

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
            if embedding.ndim != 1 or embedding.size != 512 or not np.isfinite(embedding).all():
                raise RuntimeError("recognizer returned an invalid 512-D embedding")
            quality = self._quality(frame, x1, y1, x2, y2)
            output.append(
                FaceEmbedding(
                    embedding=embedding,
                    bbox=(x1, y1, x2, y2),
                    quality=quality,
                    detection_score=round(float(getattr(face, "det_score", 0.0)), 6),
                    landmarks=np.asarray(face.kps, dtype=np.float32).copy(),
                )
            )
        return output

    def detect(
        self,
        image: bytes,
        *,
        min_face_size: int | None = None,
        return_drops: bool = False,
    ):
        """SCRFD only: faces, landmarks and a cheap quality score; no ArcFace.

        The decoded frame is returned so a later `embed` call can reuse it.
        Optional ``min_face_size`` overrides settings for offline A/B only.
        When ``return_drops`` is True, also returns DroppedFace list (size filter).
        """
        if not self.loaded:
            raise RuntimeError("face model is not ready")
        frame = cv2.imdecode(np.frombuffer(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("image is not a valid JPEG/PNG/WebP image")
        return self.detect_frame(
            frame, min_face_size=min_face_size, return_drops=return_drops,
        )

    def detect_frame(
        self,
        frame: np.ndarray,
        *,
        min_face_size: int | None = None,
        return_drops: bool = False,
    ):
        """Same as detect() but on an already-decoded BGR frame (offline scripts)."""
        if not self.loaded:
            raise RuntimeError("face model is not ready")
        size_floor = int(self.settings.min_face_size if min_face_size is None else min_face_size)
        boxes, landmarks = self.app.models["detection"].detect(frame, max_num=0, metric="default")
        faces: list[DetectedFace] = []
        drops: list[DroppedFace] = []
        if boxes is None or landmarks is None:
            if return_drops:
                return frame, faces, drops
            return frame, faces
        for row, points in zip(boxes, landmarks):
            x1, y1, x2, y2 = [int(value) for value in row[:4]]
            face_size = min(x2 - x1, y2 - y1)
            det_score = round(float(row[4]), 6)
            quality = self._quality(frame, x1, y1, x2, y2)
            if face_size < size_floor:
                if return_drops:
                    drops.append(DroppedFace(
                        bbox=(x1, y1, x2, y2),
                        detection_score=det_score,
                        face_size=face_size,
                        quality=quality,
                        reason=f"TOO_SMALL size={face_size}<{size_floor}",
                    ))
                continue
            faces.append(DetectedFace(
                bbox=(x1, y1, x2, y2),
                quality=quality,
                detection_score=det_score,
                landmarks=np.asarray(points, dtype=np.float32).copy(),
            ))
        if return_drops:
            return frame, faces, drops
        return frame, faces

    def embed(self, frame: np.ndarray, face: "DetectedFace") -> np.ndarray:
        """ArcFace embedding (L2-normalised, 512-D) for one detected face. The slow step."""
        if not self.loaded:
            raise RuntimeError("face model is not ready")
        # ArcFaceONNX.get aligns on `kps` and stores the vector on the object it is given.
        holder = _AlignedFace(kps=face.landmarks)
        raw = np.asarray(self.app.models["recognition"].get(frame, holder), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(raw))
        if raw.size != 512 or not np.isfinite(raw).all() or norm <= 1e-12:
            raise RuntimeError("recognizer returned an invalid 512-D embedding")
        return raw / norm

    @staticmethod
    def quality_components(
        frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
    ) -> tuple[float, float, float, float]:
        """Return (quality, sharpness, size_score, face_size_px).

        quality = 0.7 * sharpness + 0.3 * size_score
        sharpness = min(1, LaplacianVar / 500)
        size_score = min(1, min(w,h) / 160)  — far faces score lower on size alone
        but a sharp 24px face still reaches ~0.745, so min_quality 0.35 is usually
        sharpness-limited rather than size-limited.
        """
        height, width = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0, 0.0, 0.0, 0.0
        face_size = float(min(crop.shape[:2]))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0)
        size_score = min(1.0, face_size / 160.0)
        quality = round(0.7 * sharpness + 0.3 * size_score, 4)
        return quality, round(sharpness, 4), round(size_score, 4), face_size

    @classmethod
    def _quality(cls, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
        return cls.quality_components(frame, x1, y1, x2, y2)[0]


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0 or right_norm == 0:
        return -1.0
    return float(np.dot(left, right) / (left_norm * right_norm))
