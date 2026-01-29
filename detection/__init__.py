"""Detection Agent SLM - Threat detection, alert generation, MITRE ATT&CK classification."""

from .detection_slm import (
    DetectionSLM,
    DetectionTokenizer,
    DetectionDataGenerator,
    create_detection_slm,
    create_detection_tokenizer,
)

__all__ = [
    "DetectionSLM",
    "DetectionTokenizer", 
    "DetectionDataGenerator",
    "create_detection_slm",
    "create_detection_tokenizer",
]
