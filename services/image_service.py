"""Service for processing individual images."""
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from PIL import Image

from ..utils import ImageUtils, FileUtils, ColorExtractor
from .database_service import DatabaseService
from .model_manager import ModelManager


class ImageService:
    """Handles processing of individual images."""
    
    def __init__(self, db: DatabaseService, model_manager: ModelManager, settings):
        """Initialize image service.
        
        Args:
            db: Database service instance
            model_manager: Model manager instance
            settings: Application settings
        """
        self.db = db
        self.model_manager = model_manager
        self.settings = settings
        self.logger = logging.getLogger(__name__)
    
    def process_image(self, path: Path) -> bool:
        """Process a single image through the full pipeline.
        
        Args:
            path: Path to image file
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get or create image record
            image_id = self._store_metadata(path)
            if not image_id:
                return False
            
            # Load image
            img = ImageUtils.load_image_rgb(path, self.settings.max_image_size)
            if img is None:
                self.logger.warning(f"Cannot open image: {path}")
                return False
            
            # Process with each active model
            self._process_colors(image_id, img)
            self._process_florence(image_id, img)
            self._process_tagger(image_id, img)
            self._process_imagenet(image_id, img)
            self._process_clip(image_id, img)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error processing {path}: {e}")
            return False
    
    def _store_metadata(self, path: Path) -> Optional[int]:
        """Extract and store image metadata.
        
        Args:
            path: Image file path
            
        Returns:
            Image database ID or None
        """
        meta = FileUtils.get_file_metadata(path)
        meta["md5_hash"] = FileUtils.md5_hash(path)
        
        try:
            with Image.open(path) as img:
                img.load()
                meta.update(ImageUtils.get_image_dimensions(img))
                meta.update(ImageUtils.extract_exif(img))
        except Exception as e:
            self.logger.warning(f"Failed to extract image metadata: {e}")
        
        return self.db.upsert_image(meta)

    def _process_colors(self, image_id: int, img: Image.Image):
        """Extract and store color palette."""
        if "colors" not in self.settings.active_models:
            return
        
        if not self.settings.force_reprocess and self.db.already_processed(image_id, "colors"):
            return
        
        colors = ColorExtractor.extract_colors(img, self.settings.num_colors)
        self.db.insert_colors(image_id, colors)
    
    def _process_florence(self, image_id: int, img: Image.Image):
        """Process with Florence-2 model."""
        if "florence" not in self.settings.active_models:
            return
        
        if not self.settings.force_reprocess and self.db.already_processed(
            image_id, "captions", "AND model='florence'"
        ):
            return
        
        model = self.model_manager.get_model("florence")
        if not model:
            return
        
        # Generate captions
        captions = model.caption(img)
        for task, text in captions.items():
            self.db.insert_caption(image_id, "florence", task, text)
        
        # Extract region tags
        region_tags = model.region_tags(img)
        if region_tags:
            self.db.insert_tags_bulk(image_id, region_tags, "florence")
        
        # Detect objects
        objects = model.detect_objects(img)
        if objects:
            self.db.insert_objects(image_id, objects, model.model_id)
    
    def _process_tagger(self, image_id: int, img: Image.Image):
        """Process with WD Tagger model."""
        if "tagger" not in self.settings.active_models:
            return

        model = self.model_manager.get_model("tagger")
        if not model:
            return

        model_key = model.model_id

        if not self.settings.force_reprocess and self.db.already_processed(
            image_id, "image_tags", f"AND model='{model_key}'"
        ):
            return
        
        tags = model.predict(img, threshold=self.settings.tag_threshold)
        self.db.execute(
            "DELETE FROM image_tags WHERE image_id=? AND model=?",
            (image_id, model_key)
        )
        self.db.insert_tags_bulk(image_id, tags, model_key)
    
    def _process_imagenet(self, image_id: int, img: Image.Image):
        """Process with ImageNet model."""
        if "imagenet" not in self.settings.active_models:
            return
        
        if not self.settings.force_reprocess and self.db.already_processed(
            image_id, "image_tags", "AND model='vit-imagenet21k'"
        ):
            return
        
        model = self.model_manager.get_model("imagenet")
        if not model:
            return
        
        tags = model.predict(img)
        self.db.execute(
            "DELETE FROM image_tags WHERE image_id=? AND model=?",
            (image_id, "vit-imagenet21k")
        )
        self.db.insert_tags_bulk(image_id, tags, "vit-imagenet21k")
    
    def _process_clip(self, image_id: int, img: Image.Image):
        """Process with CLIP model."""
        if "clip" not in self.settings.active_models or self.settings.skip_embeddings:
            return
        
        if not self.settings.force_reprocess and self.db.already_processed(image_id, "embeddings"):
            return
        
        model = self.model_manager.get_model("clip")
        if not model:
            return
        
        vec = model.embed(img)
        if vec is not None:
            self.db.insert_embedding(image_id, model.model_id, vec.tobytes(), len(vec))
