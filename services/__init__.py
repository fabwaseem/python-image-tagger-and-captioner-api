"""Services module - lazy imports to avoid relative import issues."""
import sys
from pathlib import Path

# Ensure parent directory is in path
package_parent = Path(__file__).resolve().parent.parent
if str(package_parent) not in sys.path:
    sys.path.insert(0, str(package_parent))

# Lazy imports to avoid relative import issues
def __getattr__(name):
    if name == "DatabaseService":
        from image_classifier.services.database_service import DatabaseService
        return DatabaseService
    elif name == "ImageService":
        from image_classifier.services.image_service import ImageService
        return ImageService
    elif name == "ModelManager":
        from image_classifier.services.model_manager import ModelManager
        return ModelManager
    elif name == "TaggingPipeline":
        from image_classifier.services.tagging_pipeline import TaggingPipeline
        return TaggingPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "DatabaseService",
    "ImageService", 
    "ModelManager",
    "TaggingPipeline"
]
