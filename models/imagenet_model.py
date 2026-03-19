"""ImageNet-21k ViT model for scene/object classification."""
import torch
from PIL import Image
from typing import List, Tuple
from transformers import ViTImageProcessor, ViTForImageClassification
from .base_model import BaseModel


class ImageNetModel(BaseModel):
    """ViT-Large trained on ImageNet-21k (21,841 classes)."""
    
    def load(self):
        """Load ImageNet ViT model and processor."""
        self.logger.info(f"Loading ImageNet ViT from {self.model_id}...")
        
        self.processor = ViTImageProcessor.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir
        )
        
        self.model = ViTForImageClassification.from_pretrained(
            self.model_id,
            cache_dir=self.cache_dir
        ).to(self.device).eval()
        
        self._loaded = True
        self.logger.info("ImageNet ViT loaded successfully")
    
    def predict(self, img: Image.Image, top_k: int = 20, threshold: float = 0.01) -> List[Tuple[str, str, float]]:
        """Predict ImageNet classes for an image.
        
        Args:
            img: PIL Image
            top_k: Number of top predictions to return
            threshold: Minimum confidence threshold
            
        Returns:
            List of (class_name, category, confidence) tuples
        """
        self.ensure_loaded()
        
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
        
        probs = torch.softmax(logits, dim=0).cpu()
        top = torch.topk(probs, k=min(top_k, len(probs)))
        
        tags = []
        for score, idx in zip(top.values.tolist(), top.indices.tolist()):
            if score < threshold:
                continue
            
            label = self.model.config.id2label.get(idx, f"class_{idx}")
            
            # Clean ImageNet-21k labels
            clean = label.split(",")[0].strip()
            if clean.startswith("n") and clean[1:].isdigit():
                parts = label.split(" ", 1)
                clean = parts[1] if len(parts) > 1 else label
            
            clean = clean.lower().strip()
            if clean:
                tags.append((clean, "scene", round(score, 4)))
        
        return tags
