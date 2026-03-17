# Image Classifier

A robust, production-ready AI-powered image classification and tagging system with proper OOP architecture.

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

```bash
cd image_classifier
pip install -r requirements.txt
```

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

## License

MIT
