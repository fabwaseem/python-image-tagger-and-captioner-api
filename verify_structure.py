"""Verify project structure is correct."""
import sys
from pathlib import Path

def check_structure():
    """Check if all required files exist."""
    base = Path(__file__).parent
    
    required_files = [
        "config/__init__.py",
        "config/settings.py",
        "models/__init__.py",
        "models/base_model.py",
        "models/florence_model.py",
        "models/tagger_model.py",
        "models/imagenet_model.py",
        "models/clip_model.py",
        "services/__init__.py",
        "services/database_service.py",
        "services/model_manager.py",
        "services/image_service.py",
        "services/tagging_pipeline.py",
        "utils/__init__.py",
        "utils/color_extractor.py",
        "utils/image_utils.py",
        "utils/file_utils.py",
        "__init__.py",
        "__main__.py",
        "cli.py",
        "requirements.txt",
    ]
    
    print("\n" + "=" * 60)
    print("  Project Structure Verification")
    print("=" * 60 + "\n")
    
    missing = []
    for file in required_files:
        path = base / file
        if path.exists():
            print(f"✓ {file}")
        else:
            print(f"✗ {file} - MISSING")
            missing.append(file)
    
    print("\n" + "=" * 60)
    if not missing:
        print("  ✓ All files present!")
        print("  Structure is correct.")
    else:
        print(f"  ✗ {len(missing)} files missing")
        return 1
