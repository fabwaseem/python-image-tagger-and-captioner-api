"""Command-line interface for image classifier."""
import sys
import argparse
import logging
from pathlib import Path

try:
    from .config import Settings
    from .services import TaggingPipeline, DatabaseService
except ImportError:
    # Support direct script execution: `python cli.py ...`
    # by importing through the package name from its parent directory.
    package_parent = Path(__file__).resolve().parent.parent
    if str(package_parent) not in sys.path:
        sys.path.insert(0, str(package_parent))
    from image_classifier.config import Settings
    from image_classifier.services import TaggingPipeline, DatabaseService


def setup_logging(log_file: str | None = None):
    """Setup logging configuration."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def cmd_tag(args):
    """Run tagging pipeline."""
    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"❌  Not a directory: {folder}")
    
    # Build settings from args
    settings = Settings(
        db_path=args.db,
        batch_size=args.batch_size,
        tag_threshold=args.tag_threshold,
        num_colors=args.colors,
        device=args.device,
        active_models=args.models.split(",") if args.models else Settings().active_models,
        force_reprocess=args.force,
        dry_run=args.dry_run,
        skip_embeddings=args.no_embed,
    )
    
    print(f"\n{'=' * 55}")
    print("  🏷   Image Classifier Pipeline")
    print(f"{'=' * 55}")
    print(f"  Folder      : {folder}")
    print(f"  Device      : {settings.device or 'auto-detect'}")
    print(f"  Models      : {', '.join(settings.active_models)}")
    print(f"  Database    : {settings.db_path}")
    
    pipeline = TaggingPipeline(settings)
    try:
        pipeline.run(folder)
    finally:
        pipeline.cleanup()


def cmd_search(args):
    """Search images by tag."""
    db = DatabaseService(args.db)
    rows = db.search_by_tag(args.query, limit=50)
    
    if not rows:
        print("No results.")
        return
    
    for r in rows:
        print(f"\n  {r['path']}")
        print(f"  Size: {r['width']}×{r['height']}  Tags: {r['tags']}")
    
    db.close()


def cmd_stats(args):
    """Show database statistics."""
    db = DatabaseService(args.db)
    stats = db.get_statistics()
    
    print(f"\n  Database: {args.db}")
    print(f"  {'─' * 40}")
    print(f"  Total images       : {stats['total_images']:,}")
    print(f"  Tagged images      : {stats['tagged_images']:,}")
    print(f"  Captioned images   : {stats['captioned_images']:,}")
    print(f"  Unique tags        : {stats['unique_tags']:,}")
    print(f"  Tag associations   : {stats['tag_associations']:,}")
    print(f"  Embeddings stored  : {stats['embeddings']:,}")
    
    print(f"\n  Top 20 tags:")
    rows = db.get_top_tags(limit=20)
    for r in rows:
        print(f"    {r['cnt']:>6}×  [{r['category'] or 'general':>10}]  {r['name']}")
    print()
    
    db.close()


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="AI-powered image classification and tagging system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="cmd", help="Available commands")
    
    # Tag command
    tag_parser = subparsers.add_parser("tag", help="Run tagging pipeline on a folder")
    tag_parser.add_argument("folder", help="Root folder to scan")
    tag_parser.add_argument("--db", default="D:/code/personal/wallpapers/data/images.db", help="Database path")
    tag_parser.add_argument("--models", default=None, help="Comma-separated models: florence,tagger,imagenet,clip,colors")
    tag_parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    tag_parser.add_argument("--tag-threshold", type=float, default=0.25, help="Tag confidence threshold")
    tag_parser.add_argument("--colors", type=int, default=8, help="Number of colors to extract")
    tag_parser.add_argument("--force", action="store_true", help="Force reprocess existing images")
    tag_parser.add_argument("--dry-run", action="store_true", help="Dry run without processing")
    tag_parser.add_argument("--device", default=None, help="Device: cpu, cuda, mps")
    tag_parser.add_argument("--no-embed", action="store_true", help="Skip CLIP embeddings")
    tag_parser.add_argument("--log", default=None, help="Log file path")
    
    # Search command
    search_parser = subparsers.add_parser("search", help="Search images by tag")
    search_parser.add_argument("query", help="Tag search query")
    search_parser.add_argument("--db", default="D:/code/personal/wallpapers/data/images.db", help="Database path")
    
    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Show database statistics")
    stats_parser.add_argument("--db", default="D:/code/personal/wallpapers/data/images.db", help="Database path")
    
    args = parser.parse_args()
    
    if not args.cmd:
        parser.print_help()
        return
    
    # Setup logging
    setup_logging(getattr(args, "log", None))
    
    # Route to command
    if args.cmd == "tag":
        cmd_tag(args)
    elif args.cmd == "search":
        cmd_search(args)
    elif args.cmd == "stats":
        cmd_stats(args)


if __name__ == "__main__":
    main()
