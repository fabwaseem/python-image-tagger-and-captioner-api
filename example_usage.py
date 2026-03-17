"""Example usage of the image classifier as a Python library."""
from pathlib import Path
from image_classifier import Settings, TaggingPipeline, DatabaseService


def example_basic_usage():
    """Basic usage example."""
    # Create settings
    settings = Settings(
        db_path="my_images.db",
        active_models=["florence", "tagger", "colors"],
        tag_threshold=0.4,
        device="cuda"  # or "cpu", "mps"
    )
    
    # Run pipeline
    pipeline = TaggingPipeline(settings)
    try:
        pipeline.run(Path("./my_images"))
    finally:
        pipeline.cleanup()


def example_custom_config():
    """Example with custom configuration."""
    settings = Settings(
        db_path="custom.db",
        active_models=["florence", "clip"],  # Only specific models
        max_image_size=512,  # Smaller images for faster processing
        num_colors=5,  # Fewer colors
        force_reprocess=True,  # Reprocess existing images
        skip_embeddings=False,  # Include CLIP embeddings
    )
    
    pipeline = TaggingPipeline(settings)
    try:
        pipeline.run(Path("./photos"))
    finally:
        pipeline.cleanup()


def example_query_database():
    """Example of querying the database."""
    db = DatabaseService("my_images.db")
    
    # Get statistics
    stats = db.get_statistics()
    print(f"Total images: {stats['total_images']}")
    print(f"Tagged images: {stats['tagged_images']}")
    
    # Search by tag
    results = db.search_by_tag("cat", limit=10)
    for row in results:
        print(f"Image: {row['path']}")
        print(f"Tags: {row['tags']}")
    
    # Get top tags
    top_tags = db.get_top_tags(limit=20)
    for tag in top_tags:
        print(f"{tag['name']}: {tag['cnt']} images")
    
    db.close()


def example_process_single_image():
    """Example of processing a single image."""
    from image_classifier.services import ModelManager, ImageService
    
    settings = Settings(active_models=["florence", "tagger"])
    db = DatabaseService(settings.db_path)
    model_manager = ModelManager(settings)
    image_service = ImageService(db, model_manager, settings)
    
    # Process single image
    success = image_service.process_image(Path("./test_image.jpg"))
    print(f"Processing {'succeeded' if success else 'failed'}")
    
    # Cleanup
    model_manager.unload_all()
    db.close()


if __name__ == "__main__":
    # Run examples
    print("Example 1: Basic usage")
    # example_basic_usage()
    
    print("\nExample 2: Custom config")
    # example_custom_config()
    
    print("\nExample 3: Query database")
    # example_query_database()
    
    print("\nExample 4: Single image")
    # example_process_single_image()
