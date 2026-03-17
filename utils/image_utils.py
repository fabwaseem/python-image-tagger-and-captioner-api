"""Image processing utilities."""
from pathlib import Path
from typing import Optional, Dict, Any
from PIL import Image, ExifTags


class ImageUtils:
    """Utilities for image operations."""
    
    @staticmethod
    def load_image_rgb(path: Path, max_size: int = 1024) -> Optional[Image.Image]:
        """Load and convert image to RGB, with optional resizing.
        
        Args:
            path: Image file path
            max_size: Maximum dimension (width or height)
            
        Returns:
            PIL Image in RGB mode, or None if loading fails
        """
        try:
            img = Image.open(path).convert("RGB")
            if max(img.size) > max_size:
                img.thumbnail((max_size, max_size), Image.LANCZOS)
            return img
        except Exception:
            return None
    
    @staticmethod
    def get_image_dimensions(img: Image.Image) -> Dict[str, Any]:
        """Extract dimension metadata from image.
        
        Args:
            img: PIL Image object
            
        Returns:
            Dictionary with width, height, aspect_ratio, orientation
        """
        w, h = img.size
        return {
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 4) if h else None,
            "orientation": "landscape" if w > h else ("portrait" if h > w else "square"),
            "color_mode": img.mode,
        }
    
    @staticmethod
    def extract_exif(img: Image.Image) -> Dict[str, Any]:
        """Extract EXIF metadata from image.
        
        Args:
            img: PIL Image object
            
        Returns:
            Dictionary with EXIF data (make, model, datetime, GPS)
        """
        data: Dict[str, Any] = {}
        try:
            raw = img._getexif()
            if not raw:
                return data
            
            exif = {ExifTags.TAGS.get(k, k): v for k, v in raw.items()}
            data["exif_make"] = exif.get("Make")
            data["exif_model"] = exif.get("Model")
            data["exif_datetime"] = str(exif.get("DateTime") or exif.get("DateTimeOriginal") or "")
            
            gps_info = exif.get("GPSInfo")
            if gps_info:
                def to_decimal(dms, ref):
                    d, m, s = dms
                    result = float(d) + float(m) / 60 + float(s) / 3600
                    return -result if ref in ("S", "W") else result
                
                try:
                    data["exif_gps_lat"] = to_decimal(gps_info[2], gps_info[1])
                    data["exif_gps_lon"] = to_decimal(gps_info[4], gps_info[3])
                except Exception:
                    pass
        except Exception:
            pass
        
        return {k: v for k, v in data.items() if v}
