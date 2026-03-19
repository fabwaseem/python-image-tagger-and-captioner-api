"""Model manager for loading and managing AI models."""
import logging
import torch
from typing import Dict, Optional, List
from ..config import Settings, ModelConfig
from ..models import (
    BaseModel,
    FlorenceModel,
    WDTaggerModel,
    ImageNetModel,
    CLIPModel
)


class ModelManager:
    """Manages loading, unloading, and access to AI models."""
    
    def __init__(self, settings: Settings):
        """Initialize model manager.
        
        Args:
            settings: Application settings
        """
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        self.device = self._detect_device()
        self._models: Dict[str, BaseModel] = {}
        self._failed_models: Dict[str, str] = {}
        
        self.logger.info(f"Model Manager initialized with device: {self.device}")
    
    def _detect_device(self) -> str:
        """Auto-detect best available device."""
        if self.settings.device:
            return self.settings.device
        
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    
    def get_model(self, model_name: str) -> Optional[BaseModel]:
        """Get a model instance, loading if necessary.
        
        Args:
            model_name: Name of model (florence, tagger, imagenet, clip)
            
        Returns:
            Model instance or None if not available
        """
        if model_name not in self.settings.active_models:
            self.logger.warning(f"Model {model_name} not in active models")
            return None
        
        if model_name in self._models:
            return self._models[model_name]

        # Do not retry known-failing models for every image.
        if model_name in self._failed_models:
            return None
        
        # Load model
        model = self._create_model(model_name)
        if model:
            self._models[model_name] = model
            self._failed_models.pop(model_name, None)
        else:
            self._failed_models[model_name] = "load_failed"
        
        return model
    
    def _create_model(self, model_name: str) -> Optional[BaseModel]:
        """Create and load a model instance.
        
        Args:
            model_name: Name of model to create
            
        Returns:
            Loaded model instance or None
        """
        config_map = {
            "florence": self.settings.florence_config,
            "tagger": self.settings.tagger_config,
            "imagenet": self.settings.imagenet_config,
            "clip": self.settings.clip_config,
        }
        
        model_class_map = {
            "florence": FlorenceModel,
            "tagger": WDTaggerModel,
            "imagenet": ImageNetModel,
            "clip": CLIPModel,
        }
        
        config = config_map.get(model_name)
        model_class = model_class_map.get(model_name)
        
        if not config or not model_class:
            self.logger.error(f"Unknown model: {model_name}")
            return None
        
        try:
            model = model_class(
                model_id=config.model_id,
                device=self.device,
                cache_dir=str(config.cache_dir) if config.cache_dir else None,
            )
            model.load()
            return model
        except Exception as e:
            self.logger.error(f"Failed to load {model_name}: {e}")
            return None
    
    def unload_model(self, model_name: str):
        """Unload a specific model from memory.
        
        Args:
            model_name: Name of model to unload
        """
        if model_name in self._models:
            self._models[model_name].unload()
            del self._models[model_name]
            self.logger.info(f"Unloaded model: {model_name}")
    
    def unload_all(self):
        """Unload all models from memory."""
        for model_name in list(self._models.keys()):
            self.unload_model(model_name)
        self.logger.info("All models unloaded")
    
    def get_loaded_models(self) -> List[str]:
        """Get list of currently loaded model names."""
        return list(self._models.keys())
