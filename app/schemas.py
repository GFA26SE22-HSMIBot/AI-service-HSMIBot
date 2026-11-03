from typing import Literal

from pydantic import BaseModel, Field, field_validator


RecognitionResult = Literal["MATCHED", "UNKNOWN", "UNCERTAIN", "NO_FACE"]


class RecognitionMetadata(BaseModel):
    requestId: str = Field(min_length=1, max_length=128)
    modelVersion: str | None = Field(default=None, max_length=128)
    templateSetVersion: str | None = Field(default=None, max_length=128)


class FaceTemplate(BaseModel):
    templateId: str = Field(min_length=1, max_length=128)
    personId: str = Field(min_length=1, max_length=128)
    embedding: list[float] = Field(min_length=32, max_length=4096)
    active: bool = True

    @field_validator("embedding")
    @classmethod
    def finite_embedding(cls, value: list[float]) -> list[float]:
        if not all(abs(item) < float("inf") for item in value):
            raise ValueError("embedding must contain finite numbers")
        return value


class RecognitionResponse(BaseModel):
    requestId: str
    status: Literal["COMPLETED"]
    result: RecognitionResult
    personId: str | None = None
    templateId: str | None = None
    score: float | None = None
    modelVersion: str
    templateSetVersion: str | None = None
    processingTimeMs: int
    faceCount: int = 0
    reason: str | None = None


class EnrollmentResponse(BaseModel):
    requestId: str
    status: Literal["COMPLETED"]
    modelVersion: str
    embedding: list[float]
    faceCount: int
    processingTimeMs: int


class DetectionFace(BaseModel):
    bbox: list[int] = Field(min_length=4, max_length=4)
    detectionScore: float
    quality: float


class DetectionResponse(BaseModel):
    status: Literal["COMPLETED"]
    modelVersion: str
    faces: list[DetectionFace]
    faceCount: int
    processingTimeMs: int
