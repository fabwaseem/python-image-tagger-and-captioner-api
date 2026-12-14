# Image Tagger and Captioner API

Python package, CLI and FastAPI service that tags, captions and colour-analyses images with several open models, and stores the results in SQLite.

## Features

- **Multiple AI Models**:
  - Florence-2-large: Image captioning and object detection
  - WD-ViT-Tagger-v3: 10,000+ tag multi-label classifier
  - ViT-Large ImageNet-21k: 21,841-class scene/object classification
  - CLIP ViT-L/14: Semantic embeddings for similarity search

- **Color Analysis**: Dominant color extraction with CSS color names
- **SQLite Database**: Comprehensive metadata and tag storage
- **Model Management**: Automatic downloading and caching
- **Modular Architecture**: Clean separation of concerns

## Installation

The code is a Python package named `image_classifier`, so the repository folder must be called `image_classifier` to be importable:

```bash
git clone https://github.com/fabwaseem/python-image-tagger-and-captioner-api.git image_classifier
cd image_classifier
pip install -r requirements.txt
```

Run the commands below from the parent directory of `image_classifier`.

## Usage

### Tag Images

```bash
python -m image_classifier tag /path/to/images
```

### Options

```bash
python -m image_classifier tag /path/to/images \
  --db my_tags.db \
  --models florence,tagger,clip \
  --tag-threshold 0.4 \
  --colors 8 \
  --device cuda
```

### Search Images

```bash
python -m image_classifier search "cat" --db my_tags.db
```

### View Statistics

```bash
python -m image_classifier stats --db my_tags.db
```

## Architecture

```
image_classifier/
├── config/           # Configuration and settings
├── models/           # AI model implementations
│   ├── base_model.py
│   ├── florence_model.py
│   ├── tagger_model.py
│   ├── imagenet_model.py
│   └── clip_model.py
├── services/         # Business logic services
│   ├── database_service.py
│   ├── model_manager.py
│   ├── image_service.py
│   └── tagging_pipeline.py
├── utils/            # Utility functions
│   ├── color_extractor.py
│   ├── image_utils.py
│   └── file_utils.py
└── cli.py            # Command-line interface
```

## Key Components

### Model Manager

Handles loading, unloading, and lifecycle management of AI models with automatic device detection.

### Database Service

Manages all SQLite operations with proper indexing and foreign key constraints.

### Image Service

Processes individual images through the complete pipeline.

### Tagging Pipeline

Orchestrates the entire tagging workflow with progress tracking.

## Configuration

All settings can be customized via the `Settings` class in `config/settings.py`:

- Model cache directories
- Batch sizes
- Confidence thresholds
- Device selection
- Active models

## Database Schema

The system stores:

- Image metadata (dimensions, EXIF, file info)
- Captions (short, detailed, dense)
- Tags with confidence scores
- Color palettes
- Object detections with bounding boxes
- CLIP embeddings for similarity search

## API Server

The project includes a FastAPI-based REST API server for image classification.

### Running the API Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Start the API server
uvicorn image_classifier.api.main:app --reload
```

The API will be available at `http://localhost:8000`. Visit `/docs` for the interactive API documentation.

### API Endpoints

- `POST /api/v1/analyze` - Upload an image and get captions, tags, colours, ImageNet predictions and a CLIP embedding
- `GET /api/v1/health` - Health check
- `GET /` - API info; interactive docs at `/docs` and `/redoc`

## Railway Deployment

This project is configured for deployment on Railway.app.

### Prerequisites

1. A [Railway](https://railway.app) account
2. Railway CLI installed (`npm install -g @railway/cli`)

### Deployment Steps

1. **Login to Railway**:

   ```bash
   railway login
   ```

2. **Create a new project**:

   ```bash
   railway init
   ```

3. **Deploy to Railway**:

   ```bash
   railway up
   ```

4. **Set environment variables** (optional, defaults are pre-configured):

   ```bash
   railway variables set DEVICE=cpu
   railway variables set ENABLE_FLORENCE=true
   railway variables set ENABLE_TAGGER=true
   railway variables set LOG_LEVEL=INFO
   ```

5. **View logs**:
   ```bash
   railway logs
   ```

### Railway Configuration Files

- `railway.json` - Railway project configuration
- `Dockerfile` - Docker build configuration
- `Procfile` - Process definition for Railway
- `api/.env.example` - Environment variable template

### Recommended Settings for Railway

For optimal performance on Railway's infrastructure:

```
DEVICE=cpu
ENABLE_FLORENCE=true
ENABLE_TAGGER=true
ENABLE_COLORS=true
ENABLE_IMAGENET=false  # Disable for faster startup
ENABLE_CLIP=false  # Disable for faster startup
LOG_LEVEL=INFO
LOG_REQUESTS=false
```

### Note on GPU

Railway's free tier does not include GPU. The API is configured to run on CPU by default. For GPU support, consider upgrading to a Railway plan with GPU instances.

## License

MIT, see [LICENSE](LICENSE).

Built by [Waseem Anjum](https://fabwaseem.com).
