"""Florence-2 model for image captioning and object detection."""
import torch
from PIL import Image
from typing import Dict, List, Any
from transformers import AutoConfig, AutoProcessor, AutoModelForCausalLM
from .base_model import BaseModel


class FlorenceModel(BaseModel):
    """Florence-2-large model for captions and object detection."""
    
    def load(self):
        """Load Florence-2 model and processor."""
        self.logger.info(f"Loading Florence-2 from {self.model_id}...")
        
        dtype = torch.float16 if "cuda" in self.device else torch.float32

        config = AutoConfig.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )

        # Transformers 5.x compatibility: Florence remote configs may miss some
        # generation-related fields expected by generic generation utilities.
        for attr, value in (
            ("forced_bos_token_id", None),
            ("forced_eos_token_id", None),
            ("decoder_start_token_id", getattr(config, "bos_token_id", None)),
        ):
            if not hasattr(config, attr):
                setattr(config, attr, value)

        dtype_kw = {"dtype": dtype}
        if "dtype" not in AutoModelForCausalLM.from_pretrained.__code__.co_varnames:
            dtype_kw = {"torch_dtype": dtype}
        
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            config=config,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
            **dtype_kw,
        ).to(self.device).eval()
        
        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            cache_dir=self.cache_dir
        )
        
        self._loaded = True
        self.logger.info("Florence-2 loaded successfully")
    
    def _run_task(self, img: Image.Image, task: str, max_new: int = 512) -> Any:
        """Run a Florence-2 task.
        
        Args:
            img: PIL Image
            task: Task prompt (e.g., '<CAPTION>')
            max_new: Maximum new tokens to generate
            
        Returns:
            Parsed task result
        """
        inputs = self.processor(text=task, images=img, return_tensors="pt").to(self.device)
        
        # Convert input tensors to match model's dtype to fix type mismatch error
        # (float input vs half/bias type)
        model_dtype = next(self.model.parameters()).dtype
        inputs = {k: v.to(dtype=model_dtype) if v.dtype == torch.float32 else v 
                  for k, v in inputs.items()}
        
        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        return self.processor.post_process_generation(
            raw, task=task, image_size=(img.width, img.height)
        )
    
    def caption(self, img: Image.Image) -> Dict[str, str]:
        """Generate captions for an image.
        
        Args:
            img: PIL Image
            
        Returns:
            Dictionary mapping task names to caption text
        """
        self.ensure_loaded()
        captions = {}
        
        tasks = [
            ("<CAPTION>", "short"),
            ("<DETAILED_CAPTION>", "detailed"),
            ("<MORE_DETAILED_CAPTION>", "more_detailed"),
        ]
        
        for task, key in tasks:
            try:
                result = self._run_task(img, task)
                text = result.get(task, "") or ""
                if text.strip():
                    captions[key] = text.strip()
            except Exception as e:
                self.logger.warning(f"Caption task {task} failed: {e}")
        
        return captions
    
    def detect_objects(self, img: Image.Image) -> List[Dict[str, Any]]:
        """Detect objects in an image.
        
        Args:
            img: PIL Image
            
        Returns:
            List of detected objects with labels and bounding boxes
        """
        self.ensure_loaded()
        
        try:
            result = self._run_task(img, "<OD>")
            od = result.get("<OD>", {})
            objects = []
            
            labels = od.get("labels", [])
            bboxes = od.get("bboxes", [])
            
            for label, bbox in zip(labels, bboxes):
                objects.append({
                    "label": label,
                    "bbox_x1": bbox[0],
                    "bbox_y1": bbox[1],
                    "bbox_x2": bbox[2],
                    "bbox_y2": bbox[3],
                    "confidence": None,
                })
            
            return objects
        except Exception as e:
            self.logger.warning(f"Object detection failed: {e}")
            return []
    
    def region_tags(self, img: Image.Image) -> List[tuple]:
        """Extract region-based tags from dense captions.
        
        Args:
            img: PIL Image
            
        Returns:
            List of (tag_name, category, confidence) tuples
        """
        self.ensure_loaded()
        
        try:
            result = self._run_task(img, "<DENSE_REGION_CAPTION>")
            labels = result.get("<DENSE_REGION_CAPTION>", {}).get("labels", [])
            return [(lbl.lower(), "object", 0.9) for lbl in labels if lbl]
        except Exception as e:
            self.logger.warning(f"Region tagging failed: {e}")
            return []
