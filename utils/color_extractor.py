"""Color extraction utilities."""
import colorsys
import numpy as np
from PIL import Image
from typing import List, Dict, Tuple

try:
    from sklearn.cluster import KMeans
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


class ColorExtractor:
    """Extract dominant colors from images."""
    
    # Named CSS colors for nearest-match lookup
    CSS_COLORS = {
        "black": (0, 0, 0), "white": (255, 255, 255), "red": (255, 0, 0),
        "lime": (0, 255, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
        "cyan": (0, 255, 255), "magenta": (255, 0, 255), "silver": (192, 192, 192),
        "gray": (128, 128, 128), "maroon": (128, 0, 0), "olive": (128, 128, 0),
        "green": (0, 128, 0), "purple": (128, 0, 128), "teal": (0, 128, 128),
        "navy": (0, 0, 128), "orange": (255, 165, 0), "coral": (255, 127, 80),
        "salmon": (250, 128, 114), "gold": (255, 215, 0), "khaki": (240, 230, 140),
        "indigo": (75, 0, 130), "violet": (238, 130, 238), "crimson": (220, 20, 60),
        "beige": (245, 245, 220), "ivory": (255, 255, 240), "lavender": (230, 230, 250),
        "turquoise": (64, 224, 208), "chocolate": (210, 105, 30), "tomato": (255, 99, 71),
        "tan": (210, 180, 140), "sienna": (160, 82, 45), "pink": (255, 192, 203),
        "plum": (221, 160, 221), "orchid": (218, 112, 214), "wheat": (245, 222, 179),
        "skyblue": (135, 206, 235), "steelblue": (70, 130, 180), "hotpink": (255, 105, 180),
        "deeppink": (255, 20, 147), "limegreen": (50, 205, 50), "seagreen": (46, 139, 87),
    }
    
    @staticmethod
    def nearest_css_name(r: int, g: int, b: int) -> str:
        """Find nearest CSS color name.
        
        Args:
            r, g, b: RGB values (0-255)
            
        Returns:
            CSS color name
        """
        best, best_dist = "unknown", float("inf")
        for name, (cr, cg, cb) in ColorExtractor.CSS_COLORS.items():
            dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
            if dist < best_dist:
                best_dist, best = dist, name
        return best
    
    @staticmethod
    def rgb_to_hsl(r: int, g: int, b: int) -> Tuple[float, float, float]:
        """Convert RGB to HSL.
        
        Args:
            r, g, b: RGB values (0-255)
            
        Returns:
            Tuple of (hue 0-360, saturation 0-1, lightness 0-1)
        """
        h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
        return round(h * 360, 1), round(s, 4), round(l, 4)
    
    @staticmethod
    def extract_colors(img: Image.Image, n_colors: int = 8) -> List[Dict]:
        """Extract dominant colors from an image.
        
        Args:
            img: PIL Image object
            n_colors: Number of dominant colors to extract
            
        Returns:
            List of color dictionaries with hex, RGB, HSL, name, percentage
        """
        # Resize for faster processing
        small = img.copy()
        small.thumbnail((150, 150), Image.LANCZOS)
        pixels = np.array(small.convert("RGB")).reshape(-1, 3).astype(float)
        
        if HAS_SKLEARN and len(pixels) >= n_colors:
            # Use KMeans clustering
            km = KMeans(n_clusters=n_colors, n_init=5, random_state=42)
            labels = km.fit_predict(pixels)
            centers = km.cluster_centers_.astype(int)
            counts = np.bincount(labels, minlength=n_colors)
            order = np.argsort(-counts)
        else:
            # Fallback to PIL quantization
            q = img.convert("P", palette=Image.ADAPTIVE, colors=n_colors)
            palette = q.getpalette()[:n_colors * 3]
            centers = [palette[i * 3:(i + 1) * 3] for i in range(n_colors)]
            counts = [1] * n_colors
            order = list(range(n_colors))
        
        total = len(pixels)
        result = []
        
        for rank, idx in enumerate(order, 1):
            r, g, b = int(centers[idx][0]), int(centers[idx][1]), int(centers[idx][2])
            hue, sat, light = ColorExtractor.rgb_to_hsl(r, g, b)
            result.append({
                "rank": rank,
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "r": r, "g": g, "b": b,
                "hue": hue,
                "saturation": sat,
                "lightness": light,
                "color_name": ColorExtractor.nearest_css_name(r, g, b),
                "percentage": round(int(counts[idx]) / total, 4),
            })
        
        return result
