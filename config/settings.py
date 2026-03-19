"""Configuration settings for the image classifier."""
import os
from dataclasses import dataclass, field
from typing import Optional, List
from pathlib import Path


def get_env_db_path() -> str:
    """Get database path from environment variable or use default."""
    # Check for Railway-provided database URL
    if os.getenv("DATABASE_URL"):
        # For Railway MySQL/PostgreSQL, we'll use a local SQLite file
        # as the API primarily uses SQLite
        return os.getenv("DB_PATH", "/tmp/images.db")
    return os.getenv("DB_PATH", "D:/code/personal/wallpapers/data/images.db")


def get_env_cache_dir() -> Path:
    """Get cache directory from environment variable or use default."""
    cache_dir = os.getenv("CACHE_DIR")
    if cache_dir:
        return Path(cache_dir)
    return Path.home() / ".cache" / "image_classifier"


def get_env_device() -> Optional[str]:
    """Get device from environment variable or return None for auto-detect."""
    return os.getenv("DEVICE", None)


@dataclass
class ModelConfig:
    """Configuration for individual AI models."""
    name: str
    model_id: str
    enabled: bool = True
    cache_dir: Optional[Path] = None
    device: Optional[str] = None
    dtype: str = "float32"
    
    def __post_init__(self):
        if self.cache_dir:
            self.cache_dir = Path(self.cache_dir)


@dataclass
class Settings:
    """Global settings for the image classifier system."""
    
    # Database - uses environment variable DB_PATH or DATABASE_URL
    db_path: str = field(default_factory=get_env_db_path)
    
    # Processing
    batch_size: int = 4
    max_image_size: int = 1024
    tag_threshold: float = 0.35
    num_colors: int = 8
    
    # Device - uses environment variable DEVICE
    device: Optional[str] = field(default_factory=get_env_device)
    
    # Models - uses environment variable CACHE_DIR
    models_cache_dir: Path = field(default_factory=get_env_cache_dir)
    active_models: List[str] = field(default_factory=lambda: ["florence", "tagger", "imagenet", "clip", "colors"])
    
    # Model configurations
    florence_config: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="florence",
        model_id="MiaoshouAI/Florence-2-large-PromptGen-v2.0",
        dtype="float16"
    ))
    
    tagger_config: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="tagger",
        model_id="SmilingWolf/wd-vit-tagger-v3"
    ))
    
    imagenet_config: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="imagenet",
        model_id="google/vit-large-patch16-224"
    ))
    
    clip_config: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="clip",
        model_id="openai/clip-vit-large-patch14"
    ))
    
    # Features
    skip_embeddings: bool = False
    force_reprocess: bool = False
    dry_run: bool = False
    
    # Image extensions
    image_extensions: set = field(default_factory=lambda: {
        ".jpg", ".jpeg", ".png", ".gif", ".bmp",
        ".webp", ".tiff", ".tif", ".heic", ".heif", ".avif"
    })
    
    def __post_init__(self):
        self.models_cache_dir = Path(self.models_cache_dir)
        self.models_cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Set cache dir for all model configs
        for config in [self.florence_config, self.tagger_config, 
                       self.imagenet_config, self.clip_config]:
            if config.cache_dir is None:
                config.cache_dir = self.models_cache_dir
            if config.device is None:
                config.device = self.device
