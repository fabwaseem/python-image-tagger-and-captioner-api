"""Base class for AI models."""
import logging
from abc import ABC, abstractmethod
from typing import Optional
import torch


class BaseModel(ABC):
    """Abstract base class for all AI models."""
    
    def __init__(self, model_id: str, device: str, cache_dir: Optional[str] = None):
        """Initialize base model.
        
        Args:
            model_id: HuggingFace model identifier
            device: Device to run model on (cpu, cuda, mps)
            cache_dir: Directory to cache downloaded models
        """
        self.model_id = model_id
        self.device = device
        self.cache_dir = cache_dir
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model = None
        self.processor = None
        self._loaded = False
    
    @abstractmethod
    def load(self):
        """Load model and processor. Must be implemented by subclasses."""
        pass
    
    def unload(self):
        """Unload model from memory and clear cache."""
        for attr in ("model", "processor", "pipe"):
            if hasattr(self, attr):
                delattr(self, attr)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._loaded = False
        self.logger.info(f"Unloaded {self.model_id}")
    
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._loaded
    
    def ensure_loaded(self):
        """Ensure model is loaded, load if necessary."""
        if not self._loaded:
            self.load()
    
    def get_dtype(self, dtype_str: str):
        """Convert dtype string to torch dtype."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(dtype_str, torch.float32)
