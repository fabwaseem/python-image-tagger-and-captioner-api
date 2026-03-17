"""Main tagging pipeline orchestrator."""
import logging
from pathlib import Path
from typing import Dict
from collections import defaultdict

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from ..config import Settings
from ..utils import FileUtils
from .database_service import DatabaseService
from .model_manager import ModelManager
from .image_service import ImageService


class TaggingPipeline:
    """Orchestrates the complete image tagging pipeline."""
    
    def __init__(self, settings: Settings):
        """Initialize tagging pipeline.
        
        Args:
            settings: Application settings
        """
        self.settings = settings
        self.logger = logging.getLogger(__name__)
        
        # Initialize services
        self.db = DatabaseService(settings.db_path)
        self.model_manager = ModelManager(settings)
        self.image_service = ImageService(self.db, self.model_manager, settings)
        
        self.logger.info("Tagging pipeline initialized")
    
    def run(self, folder: Path):
        """Run the tagging pipeline on a folder.
        
        Args:
            folder: Root folder to scan for images
        """
        # Collect images
        images = FileUtils.collect_images(folder, self.settings.image_extensions)
        
        if not images:
            print("  No images found.")
            return
        
        print(f"\n  Found {len(images):,} image(s) in {folder}\n")
        
        if self.settings.dry_run:
            print(f"  [DRY RUN] Would process {len(images):,} images.")
            return
        
        # Process images
        stats = defaultdict(int)
        bar = tqdm(images, unit="img", ncols=85) if HAS_TQDM else images
        
        for path in bar:
            if HAS_TQDM:
                bar.set_description(path.name[:40])
            
            success = self.image_service.process_image(path)
            if success:
                stats["processed"] += 1
            else:
                stats["errors"] += 1
        
        self._print_summary(stats, len(images))
    
    def _print_summary(self, stats: Dict, total: int):
        """Print processing summary."""
        print(f"\n{'=' * 55}")
        print("  ✅  Processing complete")
        print(f"{'=' * 55}")
        print(f"  Total images     : {total:,}")
        print(f"  Processed        : {stats['processed']:,}")
        print(f"  Errors           : {stats['errors']:,}")
        
        # Get database statistics
        db_stats = self.db.get_statistics()
        print(f"\n  Database Statistics:")
        print(f"  Total in DB      : {db_stats['total_images']:,}")
        print(f"  Tagged images    : {db_stats['tagged_images']:,}")
        print(f"  Captioned images : {db_stats['captioned_images']:,}")
        print(f"  Unique tags      : {db_stats['unique_tags']:,}")
        print(f"  Embeddings       : {db_stats['embeddings']:,}")
        print()
    
    def cleanup(self):
        """Cleanup resources."""
        self.model_manager.unload_all()
        self.db.close()
        self.logger.info("Pipeline cleanup complete")
