"""Database service for managing SQLite operations."""
import sqlite3
import logging
from pathlib import Path
from typing import Optional, List, Tuple, Any, Dict
from contextlib import contextmanager


class DatabaseService:
    """Manages all database operations for image tagging."""
    
    SCHEMA = """
    PRAGMA journal_mode = WAL;
    PRAGMA foreign_keys = ON;

    CREATE TABLE IF NOT EXISTS images (
        id           INTEGER PRIMARY KEY AUTOINCREMENT,
        path         TEXT    UNIQUE NOT NULL,
        filename     TEXT    NOT NULL,
        extension    TEXT    NOT NULL,
        size_bytes   INTEGER,
        width        INTEGER,
        height       INTEGER,
        aspect_ratio REAL,
        orientation  TEXT,
        color_mode   TEXT,
        md5_hash     TEXT,
        exif_make    TEXT,
        exif_model   TEXT,
        exif_datetime TEXT,
        exif_gps_lat  REAL,
        exif_gps_lon  REAL,
        file_created_at  TEXT,
        file_modified_at TEXT,
        indexed_at   TEXT NOT NULL DEFAULT (datetime('now')),
        updated_at   TEXT
    );

    CREATE TABLE IF NOT EXISTS captions (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id   INTEGER NOT NULL,
        model      TEXT NOT NULL,
        task       TEXT NOT NULL,
        caption    TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE,
        UNIQUE (image_id, model, task)
    );

    CREATE TABLE IF NOT EXISTS tags (
        id       INTEGER PRIMARY KEY AUTOINCREMENT,
        name     TEXT UNIQUE NOT NULL,
        category TEXT,
        source   TEXT
    );

    CREATE TABLE IF NOT EXISTS image_tags (
        image_id   INTEGER NOT NULL,
        tag_id     INTEGER NOT NULL,
        confidence REAL    NOT NULL,
        model      TEXT    NOT NULL,
        PRIMARY KEY (image_id, tag_id, model),
        FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE,
        FOREIGN KEY (tag_id)   REFERENCES tags(id)   ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS colors (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id   INTEGER NOT NULL,
        rank       INTEGER NOT NULL,
        hex        TEXT NOT NULL,
        r INTEGER, g INTEGER, b INTEGER,
        hue        REAL,
        saturation REAL,
        lightness  REAL,
        color_name TEXT,
        percentage REAL,
        FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS objects (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id   INTEGER NOT NULL,
        label      TEXT NOT NULL,
        confidence REAL,
        bbox_x1    REAL, bbox_y1 REAL,
        bbox_x2    REAL, bbox_y2 REAL,
        model      TEXT NOT NULL,
        FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS embeddings (
        id         INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id   INTEGER NOT NULL UNIQUE,
        model      TEXT NOT NULL,
        dimensions INTEGER NOT NULL,
        vector     BLOB NOT NULL,
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        FOREIGN KEY (image_id) REFERENCES images(id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_images_hash   ON images(md5_hash);
    CREATE INDEX IF NOT EXISTS idx_images_ext    ON images(extension);
    CREATE INDEX IF NOT EXISTS idx_image_tags_img  ON image_tags(image_id);
    CREATE INDEX IF NOT EXISTS idx_image_tags_tag  ON image_tags(tag_id);
    CREATE INDEX IF NOT EXISTS idx_tags_name     ON tags(name);
    CREATE INDEX IF NOT EXISTS idx_tags_category ON tags(category);
    CREATE INDEX IF NOT EXISTS idx_colors_img    ON colors(image_id);
    CREATE INDEX IF NOT EXISTS idx_objects_label ON objects(label);
    """
    
    def __init__(self, db_path: str):
        """Initialize database connection.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.logger = logging.getLogger(__name__)
        self.conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._apply_schema()
    
    def _connect(self):
        """Establish database connection."""
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.logger.info(f"Connected to database: {self.db_path}")
    
    def _apply_schema(self):
        """Apply database schema."""
        if self.conn:
            self.conn.executescript(self.SCHEMA)
            self.conn.commit()
            self.logger.info("Database schema applied")
    
    @contextmanager
    def transaction(self):
        """Context manager for database transactions."""
        if not self.conn:
            raise RuntimeError("No database connection available")
        try:
            yield self.conn
            self.conn.commit()
        except Exception as e:
            self.conn.rollback()
            self.logger.error(f"Transaction failed: {e}")
            raise
    
    def execute(self, sql: str, params=()) -> sqlite3.Cursor:
        """Execute a SQL query.
        
        Args:
            sql: SQL query string
            params: Query parameters
            
        Returns:
            Cursor object
        """
        if not self.conn:
            raise RuntimeError("No database connection available")
        return self.conn.execute(sql, params)
    
    def executemany(self, sql: str, params):
        """Execute SQL query with multiple parameter sets."""
        if not self.conn:
            raise RuntimeError("No database connection available")
        return self.conn.executemany(sql, params)
    
    def commit(self):
        """Commit current transaction."""
        if not self.conn:
            raise RuntimeError("No database connection available")
        self.conn.commit()
    
    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            self.logger.info("Database connection closed")
    
    # ── Image operations ───────────────────────────────────────────────────────
    
    def get_image_id(self, path: str) -> Optional[int]:
        """Get image ID by path."""
        row = self.execute("SELECT id FROM images WHERE path = ?", (path,)).fetchone()
        return row["id"] if row else None
    
    def upsert_image(self, data: Dict[str, Any]) -> int:
        """Insert or update image metadata."""
        cols = ", ".join(data.keys())
        placeholders = ", ".join("?" for _ in data)
        update_cols = ", ".join(f"{k}=excluded.{k}" for k in data if k != "path")
        sql = f"""
            INSERT INTO images ({cols}) VALUES ({placeholders})
            ON CONFLICT(path) DO UPDATE SET {update_cols}, updated_at=datetime('now')
        """
        cur = self.execute(sql, tuple(data.values()))
        self.commit()
        image_id = cur.lastrowid if cur.lastrowid else self.get_image_id(data["path"])
        if image_id is None:
            raise RuntimeError(f"Failed to get image ID for path: {data['path']}")
        return image_id
    
    def already_processed(self, image_id: int, table: str, extra_where: str = "") -> bool:
        """Check if image has been processed for a specific table."""
        q = f"SELECT 1 FROM {table} WHERE image_id=? {extra_where} LIMIT 1"
        return self.execute(q, (image_id,)).fetchone() is not None
    
    # ── Tag operations ─────────────────────────────────────────────────────────
    
    def get_or_create_tag(self, name: str, category: str, source: str) -> int:
        """Get existing tag ID or create new tag."""
        row = self.execute("SELECT id FROM tags WHERE name = ?", (name,)).fetchone()
        if row:
            return row["id"]
        cur = self.execute(
            "INSERT OR IGNORE INTO tags (name, category, source) VALUES (?,?,?)",
            (name, category, source),
        )
        self.commit()
        return cur.lastrowid or self.execute("SELECT id FROM tags WHERE name = ?", (name,)).fetchone()["id"]
    
    def insert_tags_bulk(self, image_id: int, tags: List[Tuple[str, str, float]], model: str):
        """Insert multiple tags for an image.
        
        Args:
            image_id: Image database ID
            tags: List of (name, category, confidence) tuples
            model: Model name that generated the tags
        """
        rows = []
        for name, category, conf in tags:
            tid = self.get_or_create_tag(name, category, model)
            rows.append((image_id, tid, conf, model))
        self.executemany(
            "INSERT OR REPLACE INTO image_tags (image_id, tag_id, confidence, model) VALUES (?,?,?,?)",
            rows,
        )
        self.commit()
    
    # ── Caption operations ─────────────────────────────────────────────────────
    
    def insert_caption(self, image_id: int, model: str, task: str, caption: str):
        """Insert or replace a caption."""
        self.execute("""
            INSERT OR REPLACE INTO captions (image_id, model, task, caption)
            VALUES (?,?,?,?)
        """, (image_id, model, task, caption))
        self.commit()
    
    # ── Color operations ───────────────────────────────────────────────────────
    
    def insert_colors(self, image_id: int, colors: List[Dict[str, Any]]):
        """Insert color palette for an image."""
        self.execute("DELETE FROM colors WHERE image_id=?", (image_id,))
        for c in colors:
            self.execute("""
                INSERT INTO colors
                    (image_id, rank, hex, r, g, b, hue, saturation, lightness, color_name, percentage)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (image_id, c["rank"], c["hex"], c["r"], c["g"], c["b"],
                  c["hue"], c["saturation"], c["lightness"], c["color_name"], c["percentage"]))
        self.commit()
    
    # ── Object operations ──────────────────────────────────────────────────────
    
    def insert_objects(self, image_id: int, objects: List[Dict[str, Any]], model: str):
        """Insert detected objects for an image."""
        self.execute("DELETE FROM objects WHERE image_id=? AND model=?", (image_id, model))
        for obj in objects:
            self.execute("""
                INSERT INTO objects (image_id, label, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2, model)
                VALUES (?,?,?,?,?,?,?,?)
            """, (image_id, obj["label"], obj.get("confidence"),
                  obj["bbox_x1"], obj["bbox_y1"], obj["bbox_x2"], obj["bbox_y2"], model))
        self.commit()
    
    # ── Embedding operations ───────────────────────────────────────────────────
    
    def insert_embedding(self, image_id: int, model: str, vector: bytes, dimensions: int):
        """Insert or replace an embedding vector."""
        self.execute("""
            INSERT OR REPLACE INTO embeddings (image_id, model, dimensions, vector)
            VALUES (?,?,?,?)
        """, (image_id, model, dimensions, vector))
        self.commit()
    
    # ── Query operations ───────────────────────────────────────────────────────
    
    def search_by_tag(self, query: str, limit: int = 50) -> List[sqlite3.Row]:
        """Search images by tag name."""
        return self.execute("""
            SELECT i.path, i.width, i.height, GROUP_CONCAT(t.name, ', ') as tags
            FROM images i
            LEFT JOIN image_tags it ON it.image_id = i.id
            LEFT JOIN tags t        ON t.id = it.tag_id
            WHERE t.name LIKE ?
            GROUP BY i.id
            ORDER BY it.confidence DESC
            LIMIT ?
        """, (f"%{query}%", limit)).fetchall()
    
    def get_statistics(self) -> Dict[str, int]:
        """Get database statistics."""
        stats = {}
        stats["total_images"] = self.execute("SELECT COUNT(*) FROM images").fetchone()[0]
        stats["tagged_images"] = self.execute("SELECT COUNT(DISTINCT image_id) FROM image_tags").fetchone()[0]
        stats["captioned_images"] = self.execute("SELECT COUNT(DISTINCT image_id) FROM captions").fetchone()[0]
        stats["unique_tags"] = self.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
        stats["tag_associations"] = self.execute("SELECT COUNT(*) FROM image_tags").fetchone()[0]
        stats["embeddings"] = self.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
        return stats
    
    def get_top_tags(self, limit: int = 20) -> List[sqlite3.Row]:
        """Get most common tags."""
        return self.execute("""
            SELECT t.name, t.category, COUNT(*) as cnt
            FROM image_tags it JOIN tags t ON t.id=it.tag_id
            GROUP BY t.id ORDER BY cnt DESC LIMIT ?
        """, (limit,)).fetchall()
