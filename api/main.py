"""FastAPI REST API for image classification."""
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, UploadFile, File, Depends, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field

# Import existing services and models
from image_classifier.config import Settings
from image_classifier.services import ModelManager
from image_classifier.utils.color_extractor import ColorExtractor

# These imports are placeholders - not directly used in main.py
FlorenceModel = None
WDTaggerModel = None
BaseModelClass = None
ImageUtils = None


# ============================================================
# Configuration Management
# ============================================================

class APIConfig:
    """API configuration from environment variables."""
    
    # Server settings
    HOST: str = os.getenv("API_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("API_PORT", "8000"))
    DEBUG: bool = os.getenv("API_DEBUG", "false").lower() == "true"
    
    # Request limits
    MAX_REQUEST_SIZE: int = int(os.getenv("MAX_REQUEST_SIZE", str(100 * 1024 * 1024))) 
    MAX_IMAGE_SIZE: int = int(os.getenv("MAX_IMAGE_SIZE", "12048"))
    ALLOWED_FORMATS: List[str] = os.getenv(
        "ALLOWED_FORMATS", 
        "jpg,jpeg,png,gif,bmp,webp,tiff,tif"
    ).split(",")
    
    # Model settings
    DEVICE: Optional[str] = os.getenv("DEVICE", None)  # auto-detect if None
    CACHE_DIR: Path = Path(os.getenv("CACHE_DIR", str(Path.home() / ".cache" / "image_classifier")))
    TAG_THRESHOLD: float = float(os.getenv("TAG_THRESHOLD", "0.35"))
    NUM_COLORS: int = int(os.getenv("NUM_COLORS", "10"))
    
    # Model selection (which models to use for API)
    ENABLE_FLORENCE: bool = os.getenv("ENABLE_FLORENCE", "true").lower() == "true"
    ENABLE_TAGGER: bool = os.getenv("ENABLE_TAGGER", "true").lower() == "true"
    ENABLE_COLORS: bool = os.getenv("ENABLE_COLORS", "true").lower() == "true"
    ENABLE_IMAGENET: bool = os.getenv("ENABLE_IMAGENET", "true").lower() == "true"
    ENABLE_CLIP: bool = os.getenv("ENABLE_CLIP", "true").lower() == "true"
    
    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    LOG_REQUESTS: bool = os.getenv("LOG_REQUESTS", "true").lower() == "true"
    
    def __init__(self):
        self.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.ALLOWED_FORMATS = [fmt.strip().lower() for fmt in self.ALLOWED_FORMATS]


# ============================================================
# Pydantic Models (Request/Response)
# ============================================================

class CaptionResult(BaseModel):
    """Caption result from Florence-2."""
    short: Optional[str] = None
    detailed: Optional[str] = None
    more_detailed: Optional[str] = None


class TagResult(BaseModel):
    """Single tag result."""
    name: str
    category: str
    confidence: float


class ColorResult(BaseModel):
    """Color palette result."""
    rank: int
    hex: str
    r: int
    g: int
    b: int
    hue: float
    saturation: float
    lightness: float
    color_name: str
    percentage: float


class ImageMetadata(BaseModel):
    """Image metadata."""
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    orientation: Optional[str] = None
    format: Optional[str] = None
    file_size: Optional[int] = None


class ObjectDetection(BaseModel):
    """Object detection result."""
    label: str
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    confidence: Optional[float] = None


class AnalysisResponse(BaseModel):
    """Complete analysis response."""
    success: bool
    message: str
    metadata: ImageMetadata
    captions: Optional[CaptionResult] = None
    tags: Optional[List[TagResult]] = None
    colors: Optional[List[ColorResult]] = None
    objects: Optional[List[ObjectDetection]] = None
    clip_embedding: Optional[List[float]] = None
    processing_time: float
    models_used: List[str]
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    device: str
    loaded_models: List[str]
    config: Dict[str, Any]


class ErrorResponse(BaseModel):
    """Error response."""
    success: bool = False
    error: str
    detail: Optional[str] = None
    status_code: int


# ============================================================
# Global State
# ============================================================

api_config = APIConfig()
settings = Settings()
model_manager: Optional[ModelManager] = None
logger = logging.getLogger("image_classifier_api")


# ============================================================
# Logging Setup
# ============================================================

def setup_logging():
    """Configure logging for the API."""
    log_level = getattr(logging, api_config.LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )


# ============================================================
# Application Lifecycle
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown."""
    global model_manager
    
    setup_logging()
    logger.info("Starting Image Classification API...")
    logger.info(f"Configuration: Host={api_config.HOST}, Port={api_config.PORT}")
    logger.info(f"Device: {api_config.DEVICE or 'auto-detect'}")
    logger.info(f"Cache directory: {api_config.CACHE_DIR}")
    
    # Initialize model manager
    settings.device = api_config.DEVICE
    settings.models_cache_dir = api_config.CACHE_DIR
    settings.tag_threshold = api_config.TAG_THRESHOLD
    settings.max_image_size = min(api_config.MAX_IMAGE_SIZE, 12048)
    settings.num_colors = api_config.NUM_COLORS
    
    # Set active models based on config
    settings.active_models = []
    if api_config.ENABLE_FLORENCE:
        settings.active_models.append("florence")
    if api_config.ENABLE_TAGGER:
        settings.active_models.append("tagger")
    if api_config.ENABLE_COLORS:
        settings.active_models.append("colors")
    if api_config.ENABLE_IMAGENET:
        settings.active_models.append("imagenet")
    if api_config.ENABLE_CLIP:
        settings.active_models.append("clip")
    
    model_manager = ModelManager(settings)
    logger.info(f"Active models: {settings.active_models}")
    
    # Detect device
    device = model_manager.device
    logger.info(f"Using device: {device}")
    
    logger.info("API started successfully")
    
    yield
    
    # Cleanup
    logger.info("Shutting down API...")
    if model_manager:
        model_manager.unload_all()
    logger.info("API shutdown complete")


# ============================================================
# FastAPI Application
# ============================================================

app = FastAPI(
    title="Image Classification API",
    description="""
    Production-ready REST API for image classification using Florence-2 and WD-ViT-Tagger.
    
    ## Features
    - **Florence-2**: Generate captions (short, detailed, more detailed) and detect objects
    - **WD-ViT-Tagger**: Multi-label tagging with 10,000+ tags
    - **Color Extraction**: Extract dominant colors from images
    
    ## Usage
    1. Upload an image file to `/api/v1/analyze`
    2. Receive comprehensive JSON analysis with captions, tags, colors, and metadata
    """,
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Request Validation
# ============================================================

def validate_image_file(file: UploadFile) -> None:
    """Validate uploaded image file.
    
    Args:
        file: FastAPI UploadFile
        
    Raises:
        HTTPException: If validation fails
    """
    # Check file size
    if file.size and file.size > api_config.MAX_REQUEST_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {api_config.MAX_REQUEST_SIZE / (1024*1024):.1f}MB"
        )
    
    # Check content type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Expected image file"
        )
    
    # Check file extension
    filename = file.filename or ""
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in api_config.ALLOWED_FORMATS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported format. Allowed: {', '.join(api_config.ALLOWED_FORMATS)}"
        )


async def get_file_size(file: UploadFile) -> int:
    """Get file size from upload.
    
    Args:
        file: FastAPI UploadFile
        
    Returns:
        File size in bytes
    """
    # Read content to get size (FastAPI doesn't always provide size upfront)
    content = await file.read()
    await file.seek(0)
    return len(content)


# ============================================================
# Image Processing Functions
# ============================================================

async def process_image_async(
    file: UploadFile,
    include_captions: bool = True,
    include_tags: bool = True,
    include_colors: bool = True,
    include_objects: bool = False,
    include_imagenet: bool = True,
    include_clip: bool = False,
) -> AnalysisResponse:
    """Process image through the ML pipeline.
    
    Args:
        file: Uploaded image file
        include_captions: Include Florence-2 captions
        include_tags: Include WD-ViT-Tagger tags
        include_colors: Include color palette
        include_objects: Include object detection
        include_imagenet: Include ImageNet classification
        include_clip: Include CLIP embeddings
        
    Returns:
        AnalysisResponse with all results
    """
    import time
    start_time = time.time()
    
    models_used = []
    error_msg = None
    

    tagger_threshold = api_config.TAG_THRESHOLD
    
    # Read image content
    content = await file.read()
    await file.seek(0)
    
    try:
        # Load image
        from io import BytesIO
        img = Image.open(BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot decode image: {str(e)}")
    
    # Extract metadata
    metadata = ImageMetadata(
        width=img.width,
        height=img.height,
        aspect_ratio=round(img.width / img.height, 4) if img.height else None,
        orientation="landscape" if img.width > img.height else ("portrait" if img.height > img.width else "square"),
        format=img.format,
        file_size=len(content)
    )
    
    # Create copies for different models (each may need different sizes)
    img_for_tagger = img.copy()
    img_for_tagger = img_for_tagger.resize((448, 448), Image.Resampling.LANCZOS)
    
    img_for_florence = img.copy()
    img_for_colors = img.copy()
    
    # Process with models
    captions_result = None
    tags_result = None
    colors_result = None
    objects_result = []
    imagenet_result = None
    clip_embedding_result = None
    
    # Florence-2 captions and object detection
    if include_captions or include_objects:
        if "florence" in settings.active_models:
            florence = model_manager.get_model("florence")
            if florence:
                models_used.append("florence")
                
                if include_captions:
                    try:
                        captions = florence.caption(img)
                        if captions:
                            captions_result = CaptionResult(**captions)
                    except Exception as e:
                        logger.warning(f"Florence caption failed: {e}")
                
                if include_objects:
                    try:
                        objects = florence.detect_objects(img)
                        if objects:
                            objects_result = [ObjectDetection(**obj) for obj in objects]
                    except Exception as e:
                        logger.warning(f"Florence object detection failed: {e}")
    
    # WD-ViT-Tagger
    if include_tags:
        if "tagger" in settings.active_models:
            tagger = model_manager.get_model("tagger")
            if tagger:
                models_used.append("tagger")
                try:
                    tags = tagger.predict(img_for_tagger, threshold=tagger_threshold)
                    if tags:
                        tags_result = [TagResult(name=t[0], category=t[1], confidence=t[2]) for t in tags]
                except Exception as e:
                    logger.warning(f"Tagger failed: {e}")
    
    # Color extraction
    if include_colors:
        if "colors" in settings.active_models:
            models_used.append("colors")
            try:
                colors = ColorExtractor.extract_colors(img_for_colors, api_config.NUM_COLORS)
                if colors:
                    colors_result = [ColorResult(**c) for c in colors]
            except Exception as e:
                logger.warning(f"Color extraction failed: {e}")
    
    # ImageNet classification
    if include_imagenet:
        if "imagenet" in settings.active_models:
            imagenet = model_manager.get_model("imagenet")
            if imagenet:
                models_used.append("imagenet")
                try:
                    imagenet_tags = imagenet.predict(img)
                    if imagenet_tags:
                        imagenet_result = [TagResult(name=t[0], category=t[1], confidence=t[2]) for t in imagenet_tags]
                except Exception as e:
                    logger.warning(f"ImageNet failed: {e}")
    
    # CLIP embeddings
    if include_clip:
        if "clip" in settings.active_models:
            clip = model_manager.get_model("clip")
            if clip:
                models_used.append("clip")
                try:
                    embedding = clip.embed(img)
                    if embedding is not None:
                        clip_embedding_result = embedding.tolist()
                except Exception as e:
                    logger.warning(f"CLIP embedding failed: {e}")
    
    # Merge tags and imagenet_tags into single tags array
    merged_tags = None
    if tags_result or imagenet_result:
        merged_tags = []
        if tags_result:
            merged_tags.extend(tags_result)
        if imagenet_result:
            merged_tags.extend(imagenet_result)
    
    processing_time = time.time() - start_time
    
    return AnalysisResponse(
        success=True,
        message="Image analyzed successfully",
        metadata=metadata,
        captions=captions_result,
        tags=merged_tags,
        colors=colors_result,
        objects=objects_result if objects_result else None,
        clip_embedding=clip_embedding_result,
        processing_time=round(processing_time, 3),
        models_used=models_used,
        error=error_msg
    )


# ============================================================
# API Routes
# ============================================================

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Image Classification API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
        "health": "/api/v1/health"
    }


@app.get("/api/v1/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint.
    
    Returns system status, loaded models, and configuration.
    """
    device = model_manager.device if model_manager else "unknown"
    loaded = model_manager.get_loaded_models() if model_manager else []
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        device=device,
        loaded_models=loaded,
        config={
            "host": api_config.HOST,
            "port": api_config.PORT,
            "max_request_size": api_config.MAX_REQUEST_SIZE,
            "max_image_size": api_config.MAX_IMAGE_SIZE,
            "tag_threshold": api_config.TAG_THRESHOLD,
            "enabled_models": {
                "florence": api_config.ENABLE_FLORENCE,
                "tagger": api_config.ENABLE_TAGGER,
                "colors": api_config.ENABLE_COLORS,
                "imagenet": api_config.ENABLE_IMAGENET,
                "clip": api_config.ENABLE_CLIP
            }
        }
    )


@app.post(
    "/api/v1/analyze",
    response_model=AnalysisResponse,
    tags=["Analysis"],
    summary="Analyze an image",
    description="""
    Upload an image for comprehensive analysis through multiple models.
    
    **Processing includes:**
    - Caption generation (Florence-2)
    - Multi-label tagging (WD-ViT-Tagger)
    - Dominant color palette extraction
    - Object detection (Florence-2)
    - ImageNet classification (ViT)
    - CLIP embeddings
    
    **Response includes:**
    - Image metadata (dimensions, format, orientation)
    - All generated captions
    - Categorized tags with confidence scores
    - Color palette with percentages
    - ImageNet predictions
    - CLIP embedding vector
    - Processing time and model information
    """
)
async def analyze_image(
    request: Request,
    file: UploadFile = File(
        ...,
        description="Image file to analyze (JPEG, PNG, GIF, BMP, WebP, TIFF)",
        media_type="image/*"
    ),
    # Model inclusion flags
    include_captions: bool = Query(
        True,
        description="Include caption generation (Florence-2)"
    ),
    include_tags: bool = Query(
        True,
        description="Include tag prediction (WD-ViT-Tagger)"
    ),
    include_colors: bool = Query(
        True,
        description="Include color palette extraction"
    ),
    include_objects: bool = Query(
        True,
        description="Include object detection (Florence-2)"
    ),
    include_imagenet: bool = Query(
        True,
        description="Include ImageNet classification (ViT)"
    ),
    include_clip: bool = Query(
        False,
        description="Include CLIP embeddings"
    ),
):
    """Analyze an uploaded image."""
    # Log request
    if api_config.LOG_REQUESTS:
        logger.info(f"Request: {request.method} {request.url.path} - {file.filename}")
    
    # Validate file
    try:
        validate_image_file(file)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    # Process image
    try:
        result = await process_image_async(
            file,
            include_captions=include_captions,
            include_tags=include_tags,
            include_colors=include_colors,
            include_objects=include_objects,
            include_imagenet=include_imagenet,
            include_clip=include_clip,
        )
        
        if api_config.LOG_REQUESTS:
            logger.info(
                f"Completed: {file.filename} - "
                f"Captions: {bool(result.captions)} | "
                f"Tags: {len(result.tags or [])} | "
                f"Colors: {len(result.colors or [])} | "
                f"CLIP: {bool(result.clip_embedding)} | "
                f"Time: {result.processing_time}s"
            )
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process image: {str(e)}"
        )


# ============================================================
# Error Handlers
# ============================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            status_code=exc.status_code
        ).model_dump()
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle validation errors."""
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            error="Validation error",
            detail=str(exc),
            status_code=422
        ).model_dump()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc) if api_config.DEBUG else "An unexpected error occurred",
            status_code=500
        ).model_dump()
    )


# ============================================================
# Main Entry Point
# ============================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "api.main:app",
        host=api_config.HOST,
        port=api_config.PORT,
        reload=api_config.DEBUG,
        log_level=api_config.LOG_LEVEL.lower()
    )
