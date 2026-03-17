"""Test script to verify installation and basic functionality."""
import sys
import logging
from pathlib import Path

# Add the parent of the package directory to path so we can import image_classifier
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all modules can be imported."""
    logger.info("Testing imports...")
    
    try:
        from image_classifier import Settings, TaggingPipeline
        from image_classifier.models import (
            BaseModel, FlorenceModel, WDTaggerModel, 
            ImageNetModel, CLIPModel
        )
        from image_classifier.services import (
            DatabaseService, ModelManager, ImageService
        )
        from image_classifier.utils import (
            ColorExtractor, ImageUtils, FileUtils
        )
        logger.info("✓ All imports successful")
        return True
    except ImportError as e:
        logger.error(f"✗ Import failed: {e}")
        return False


def test_dependencies():
    """Test that required dependencies are installed."""
    logger.info("Testing dependencies...")
    
    required = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("sklearn", "scikit-learn"),
    ]
    
    all_ok = True
    for module, name in required:
        try:
            __import__(module)
            logger.info(f"✓ {name} installed")
        except ImportError:
            logger.error(f"✗ {name} not installed")
            all_ok = False
    
    return all_ok


def test_settings():
    """Test settings configuration."""
    logger.info("Testing settings...")
    
    try:
        from image_classifier import Settings
        
        settings = Settings()
        assert settings.db_path == "image_tags.db"
        assert settings.batch_size == 4
        assert len(settings.active_models) > 0
        
        logger.info("✓ Settings configuration works")
        return True
    except Exception as e:
        logger.error(f"✗ Settings test failed: {e}")
        return False


def test_database():
    """Test database creation."""
    logger.info("Testing database...")
    
    try:
        from image_classifier.services import DatabaseService
        import tempfile
        import os
        
        # Create temp database
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        db = DatabaseService(db_path)
        
        # Test basic operations
        test_data = {
            "path": "/test/image.jpg",
            "filename": "image.jpg",
            "extension": ".jpg",
            "size_bytes": 1024,
        }
        
        image_id = db.upsert_image(test_data)
        assert image_id is not None
        
        retrieved_id = db.get_image_id("/test/image.jpg")
        assert retrieved_id == image_id
        
        db.close()
        os.unlink(db_path)
        
        logger.info("✓ Database operations work")
        return True
    except Exception as e:
        logger.error(f"✗ Database test failed: {e}")
        return False


def test_device_detection():
    """Test device detection."""
    logger.info("Testing device detection...")
    
    try:
        import torch
        from image_classifier.services import ModelManager
        from image_classifier import Settings
        
        settings = Settings()
        manager = ModelManager(settings)
        
        logger.info(f"✓ Detected device: {manager.device}")
        
        if torch.cuda.is_available():
            logger.info(f"  CUDA available: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            logger.info("  Apple Silicon MPS available")
        else:
            logger.info("  Using CPU")
        
        return True
    except Exception as e:
        logger.error(f"✗ Device detection failed: {e}")
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  Image Classifier Installation Test")
    print("=" * 60 + "\n")
    
    tests = [
        ("Imports", test_imports),
        ("Dependencies", test_dependencies),
        ("Settings", test_settings),
        ("Database", test_database),
        ("Device Detection", test_device_detection),
    ]
    
    results = []
    for name, test_func in tests:
        print(f"\n{name}:")
        print("-" * 40)
        results.append(test_func())
    
    print("\n" + "=" * 60)
    passed = sum(results)
    total = len(results)
    
    if passed == total:
        print(f"  ✓ All tests passed ({passed}/{total})")
        print("  Installation is ready to use!")
    else:
        print(f"  ✗ Some tests failed ({passed}/{total} passed)")
        print("  Please check the errors above")
    
    print("=" * 60 + "\n")
    
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
