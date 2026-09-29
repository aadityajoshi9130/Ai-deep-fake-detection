"""Pydantic models for prediction and evidence schemas."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TriViewScores(BaseModel):
    """Individual scores from the three forensic streams."""
    spatial: float = Field(..., description="Spatial anomaly score (0.0 to 1.0)")
    temporal: Optional[float] = Field(None, description="Temporal inconsistency score (0.0 to 1.0, null for images)")
    frequency: float = Field(..., description="Frequency anomaly score (0.0 to 1.0)")
    composite: float = Field(..., description="Weighted composite score")


class StabilityVariant(BaseModel):
    """Result under a specific image perturbation."""
    variant: str
    score: float
    prediction: str
    confidence: float


class StabilityOutput(BaseModel):
    """Stability test output summary."""
    status: str = Field(..., description="STABLE, MODERATELY STABLE, or UNSTABLE")
    score_variance: float
    max_delta: float
    recommendation: str
    variants: List[StabilityVariant]


class SuspiciousFrameSchema(BaseModel):
    """Metadata and forensic scores for a suspicious frame."""
    rank: int
    frame_index: int
    timestamp_sec: float
    composite_score: float
    spatial_score: float
    frequency_score: float
    temporal_jitter: float
    reason: str


class EvidenceSchema(BaseModel):
    """Forensic evidence details."""
    media_type: str
    face_detected: bool
    is_fallback_face: bool
    bounding_box: Optional[List[int]] = None
    key_findings: List[str]
    suspicious_frames: List[SuspiciousFrameSchema] = []
    timeline: List[Dict[str, Any]] = []


class PredictionResultSchema(BaseModel):
    """Full deepfake analysis response schema matching PRD Section 27."""
    job_id: str
    media_name: str
    media_type: str
    prediction: str = Field(..., description="Possibly Fake, Inconclusive, or Authentic / Real")
    label: str = Field(..., description="fake, real, or inconclusive")
    confidence: float = Field(..., description="Calibrated model confidence")
    confidence_percentage: str
    analysis: TriViewScores
    stability: StabilityOutput
    evidence: EvidenceSchema
    summary_explanation: str
