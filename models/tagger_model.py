"""WD-ViT-Tagger-v3 model for multi-label image tagging."""
import torch
from PIL import Image
from typing import List, Tuple
from transformers import AutoImageProcessor, AutoModelForImageClassification
from .base_model import BaseModel


class WDTaggerModel(BaseModel):
    """WD-ViT-Tagger-v3 with 10,000+ tags."""
    
    GENERAL_THRESH = 0.35
    CHAR_THRESH = 0.75
    
    def load(self):
        """Load WD Tagger model and processor."""
        candidates = [self.model_id]

        last_error = None
        for candidate in candidates:
            try:
                self.logger.info(f"Loading WD-ViT-Tagger from {candidate}...")

                self.processor = AutoImageProcessor.from_pretrained(
                    candidate,
                    cache_dir=self.cache_dir,
                )

                self.model = AutoModelForImageClassification.from_pretrained(
                    candidate,
                    cache_dir=self.cache_dir,
                    ignore_mismatched_sizes=True,
                ).to(self.device).eval()

                self.model_id = candidate
                self.id2label = getattr(self.model.config, "id2label", {}) or {}
                self._loaded = True
                self.logger.info(f"WD Tagger loaded with {len(self.id2label)} labels")
                return
            except Exception as e:
                last_error = e
                self.logger.warning(f"Failed to load tagger candidate {candidate}: {e}")

        raise RuntimeError(f"Unable to load WD tagger model: {last_error}")

    def predict(self, img: Image.Image, threshold: float = 0.35) -> List[Tuple[str, str, float]]:
        """Predict tags for an image.
        
        Args:
            img: PIL Image
            threshold: Minimum confidence threshold
            
        Returns:
            List of (tag_name, category, confidence) tuples
        """
        self.ensure_loaded()
        
        inputs = self.processor(images=img, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
        
        probs = torch.sigmoid(logits).cpu().numpy()
        tags = []
        
        for idx, score in enumerate(probs):
            if score >= threshold:
                raw_name = self.id2label.get(idx, f"tag_{idx}")
                
                # Parse Danbooru-style naming
                if raw_name.startswith(("artist:", "copyright:")):
                    cat = raw_name.split(":")[0]
                    name = raw_name.split(":", 1)[1] if ":" in raw_name else raw_name
                elif score >= self.CHAR_THRESH and "_" in raw_name and len(raw_name) < 30:
                    cat = "character"
                    name = raw_name
                else:
                    cat = "general"
                    name = raw_name
                
                name = name.replace("_", " ").strip()
                if name:
                    tags.append((name, cat, float(score)))
        
        return sorted(tags, key=lambda x: -x[2])
