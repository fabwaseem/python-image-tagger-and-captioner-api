"""Image Classifier - AI-powered image tagging and classification system."""
__version__ = "1.0.0"

from .config import Settings, ModelConfig
from .services import (
    DatabaseService,
    ImageService,
    ModelManager,
    TaggingPipeline
)

__all__ = [
    "Settings",
    "ModelConfig",
    "DatabaseService",
    "ImageService",
    "ModelManager",
    "TaggingPipeline",
]
