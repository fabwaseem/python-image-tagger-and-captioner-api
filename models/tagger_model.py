"""WD-ViT-Tagger-v3 model for multi-label image tagging."""
import numpy as np
import pandas as pd
from PIL import Image
from typing import List, Tuple
from huggingface_hub import hf_hub_download
import onnxruntime as rt
from .base_model import BaseModel


class WDTaggerModel(BaseModel):
    """WD-ViT-Tagger-v3 via ONNX runtime — avoids broken transformers wrapper."""

    GENERAL_THRESH = 0.35
    CHAR_THRESH = 0.75

    MODEL_FILENAME = "model.onnx"
    LABEL_FILENAME = "selected_tags.csv"

    # Tag category IDs in selected_tags.csv
    CAT_RATING = 9
    CAT_GENERAL = 0
    CAT_CHARACTER = 4

    def load(self):
        """Download and load ONNX model + tag CSV."""
        self.logger.info(f"Loading WD-ViT-Tagger (ONNX) from {self.model_id}...")

        csv_path = hf_hub_download(
            self.model_id, self.LABEL_FILENAME, cache_dir=self.cache_dir
        )
        model_path = hf_hub_download(
            self.model_id, self.MODEL_FILENAME, cache_dir=self.cache_dir
        )

        df = pd.read_csv(csv_path)
        self._tag_names = df["name"].tolist()
        self._rating_idx  = list(np.where(df["category"] == self.CAT_RATING)[0])
        self._general_idx = list(np.where(df["category"] == self.CAT_GENERAL)[0])
        self._char_idx    = list(np.where(df["category"] == self.CAT_CHARACTER)[0])

        # Pick best available ONNX execution provider
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.model = rt.InferenceSession(model_path, providers=providers)

        # Input size is read from the model itself — no hard-coding needed
        self._target_size = self.model.get_inputs()[0].shape[2]
        self._input_name  = self.model.get_inputs()[0].name

        self._loaded = True
        self.logger.info(
            f"WD Tagger loaded — {len(self._tag_names)} tags, "
            f"input size: {self._target_size}×{self._target_size}"
        )

    def _prepare_image(self, img: Image.Image) -> np.ndarray:
        """Pad to square, resize, convert to BGR float32 batch."""
        # Flatten alpha onto white background
        canvas = Image.new("RGBA", img.size, (255, 255, 255))
        canvas.paste(img, mask=img.split()[3] if img.mode == "RGBA" else None)
        img = canvas.convert("RGB")

        # Pad to square
        max_dim = max(img.size)
        padded = Image.new("RGB", (max_dim, max_dim), (255, 255, 255))
        padded.paste(img, ((max_dim - img.width) // 2, (max_dim - img.height) // 2))

        # Resize to model input size
        padded = padded.resize((self._target_size, self._target_size), Image.BICUBIC)

        # HWC RGB → HWC BGR → float32, add batch dim
        arr = np.asarray(padded, dtype=np.float32)[..., ::-1]
        return np.expand_dims(arr, axis=0)

    def predict(self, img: Image.Image, threshold: float = 0.35) -> List[Tuple[str, str, float]]:
        """Predict tags for an image.

        Args:
            img: PIL Image
            threshold: Minimum confidence threshold

        Returns:
            List of (tag_name, category, confidence) tuples sorted by confidence desc.
        """
        self.ensure_loaded()

        image_array = self._prepare_image(img)
        (preds,) = self.model.run(None, {self._input_name: image_array})
        scores = preds.flatten()

        tags: List[Tuple[str, str, float]] = []

        for i in self._char_idx:
            score = float(scores[i])
            if score >= self.CHAR_THRESH:
                name = self._tag_names[i].replace("_", " ").strip()
                if name:
                    tags.append((name, "character", score))

        for i in self._general_idx:
            score = float(scores[i])
            if score >= threshold:
                name = self._tag_names[i].replace("_", " ").strip()
                if name:
                    tags.append((name, "general", score))

        for i in self._rating_idx:
            score = float(scores[i])
            if score >= threshold:
                name = self._tag_names[i].replace("_", " ").strip()
                if name:
                    tags.append((name, "rating", score))

        return sorted(tags, key=lambda x: -x[2])