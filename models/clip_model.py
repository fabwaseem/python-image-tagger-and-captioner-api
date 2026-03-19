"""CLIP model for image embeddings."""
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional
from transformers import CLIPModel as HFCLIPModel, CLIPProcessor
from .base_model import BaseModel


class CLIPModel(BaseModel):
    """CLIP ViT-L/14 for semantic image embeddings."""
    
    def load(self):
        """Load CLIP model and processor."""
        self.logger.info(f"Loading CLIP from {self.model_id}...")
        
        self.model = HFCLIPModel.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir
        ).to(self.device).eval()
        
        self.processor = CLIPProcessor.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir
        )
        
        self._loaded = True
        self.logger.info("CLIP loaded successfully")
    
    def embed(self, img: Image.Image) -> Optional[np.ndarray]:
        """Generate embedding vector for an image.
        
        Args:
            img: PIL Image
            
        Returns:
            Normalized embedding vector as numpy array, or None on failure
        """
        self.ensure_loaded()
        
        try:
            inputs = self.processor(images=img, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                feat = self.model.get_image_features(**inputs)

                # transformers compatibility: some versions may return a
                # model output object instead of a raw tensor.
                if not torch.is_tensor(feat):
                    if hasattr(feat, "pooler_output") and feat.pooler_output is not None:
                        feat = feat.pooler_output
                    elif hasattr(feat, "last_hidden_state") and feat.last_hidden_state is not None:
                        feat = feat.last_hidden_state[:, 0, :]
                    else:
                        raise TypeError(f"Unsupported CLIP feature output type: {type(feat)}")

                feat = F.normalize(feat, p=2, dim=-1)
            
            return feat.squeeze(0).cpu().float().numpy()
        except Exception as e:
            self.logger.warning(f"CLIP embedding failed: {e}")
            return None
