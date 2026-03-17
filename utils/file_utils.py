"""File system utilities."""
import os
import hashlib
from pathlib import Path
from typing import List, Set
from datetime import datetime, timezone


class FileUtils:
    """Utilities for file operations."""
    
    @staticmethod
    def collect_images(folder: Path, extensions: Set[str]) -> List[Path]:
        """Recursively collect all image files from a folder.
        
        Args:
            folder: Root folder to scan
            extensions: Set of valid image extensions (e.g., {'.jpg', '.png'})
            
        Returns:
            Sorted list of image file paths
        """
        images = []
        for root, dirs, files in os.walk(folder):
            # Skip hidden directories
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                if Path(f).suffix.lower() in extensions:
                    images.append(Path(root) / f)
        return sorted(images)
    
    @staticmethod
    def md5_hash(path: Path) -> str:
        """Calculate MD5 hash of a file.
        
        Args:
            path: File path
            
        Returns:
            MD5 hash as hex string
        """
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    
    @staticmethod
    def get_file_metadata(path: Path) -> dict:
        """Get basic file metadata.
        
        Args:
            path: File path
            
        Returns:
            Dictionary with file metadata
        """
        stat = path.stat()
        return {
            "path": str(path),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": stat.st_size,
            "file_created_at": datetime.fromtimestamp(stat.st_ctime, tz=timezone.utc).isoformat(),
            "file_modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        }
