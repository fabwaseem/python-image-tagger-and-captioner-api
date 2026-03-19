"""Image Classification API package."""
# Import directly from modules to avoid relative import issues in services
import sys
from pathlib import Path

# Add parent to path if needed
package_parent = Path(__file__).resolve().parent.parent
if str(package_parent) not in sys.path:
    sys.path.insert(0, str(package_parent))

# Import only what we need directly
from api.main import app, api_config

__all__ = ["app", "api_config"]
