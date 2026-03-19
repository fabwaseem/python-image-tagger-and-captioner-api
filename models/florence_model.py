"""Florence-2 model for image captioning and object detection."""
import torch
from PIL import Image
from typing import Dict, List, Any
from transformers import AutoProcessor, AutoModelForCausalLM
from .base_model import BaseModel


class FlorenceModel(BaseModel):
    """Florence-2-large model for captions and object detection."""

    def load(self):
        """Load Florence-2 model and processor."""
        self.logger.info(f"Loading Florence-2 from {self.model_id}...")

        dtype = torch.float16 if "cuda" in self.device else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        ).to(self.device).eval()

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )

        self._loaded = True
        self.logger.info("Florence-2 loaded successfully")

    def _run_task(self, img: Image.Image, task: str, max_new: int = 512) -> Any:
        """Run a Florence-2 task."""
        inputs = self.processor(text=task, images=img, return_tensors="pt")

        model_dtype = next(self.model.parameters()).dtype
        inputs = {
            k: v.to(device=self.device, dtype=model_dtype)
            if v.is_floating_point()
            else v.to(device=self.device)
            for k, v in inputs.items()
        }

        # Drop the processor's text-only attention_mask.
        # Florence-2 + transformers >=4.40 bug: the processor returns a mask shaped
        # for only the text tokens [1, N_text], but generate() needs it to cover the
        # full image+text sequence [1, N_image+N_text].  Removing it lets the model
        # build the correct full-sequence mask internally.
        inputs.pop("attention_mask", None)

        with torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)

        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        return self.processor.post_process_generation(
            raw, task=task, image_size=(img.width, img.height)
        )

    def caption(self, img: Image.Image) -> Dict[str, str]:
        """Generate captions for an image."""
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
        """Detect objects in an image."""
        self.ensure_loaded()

        try:
            result = self._run_task(img, "<OD>")
            od = result.get("<OD>", {})
            objects = []

            for label, bbox in zip(od.get("labels", []), od.get("bboxes", [])):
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
        """Extract region-based tags from dense captions."""
        self.ensure_loaded()

        try:
            result = self._run_task(img, "<DENSE_REGION_CAPTION>")
            labels = result.get("<DENSE_REGION_CAPTION>", {}).get("labels", [])
            return [(lbl.lower(), "object", 0.9) for lbl in labels if lbl]
        except Exception as e:
            self.logger.warning(f"Region tagging failed: {e}")
            return []