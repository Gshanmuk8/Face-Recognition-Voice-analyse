import sqlite3
import threading
import logging
import datetime
from typing import List, Optional, Tuple
import numpy as np
import os

from src.models.person import Person

logger = logging.getLogger("FaceRecognitionSystem")

class DatabaseManager:
    """
    Manages SQLite database storage.
    Enables Write-Ahead Logging (WAL) mode for concurrency,
    provides serialized BLOB converters for numpy arrays, and
    applies threading locks to ensure thread safety across application components.
    """
    
    def __init__(self, db_path: str = "data/database/faces.db"):
        self.db_path = db_path
        self._lock = threading.RLock()
        
        # Ensure directory exists
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
            
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        
        self._init_db()
        
    def _init_db(self) -> None:
        """Initializes database tables, indices, and pragmas."""
        with self._lock:
            try:
                # Enable WAL mode for concurrency and robustness
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
                
                self._conn.execute("""
                    CREATE TABLE IF NOT EXISTS persons (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        is_named INTEGER DEFAULT 0,
                        embedding BLOB NOT NULL,
                        face_image_path TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        last_seen TEXT NOT NULL,
                        seen_count INTEGER DEFAULT 1
                    )
                """)
                
                # Indexes for query performance
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_persons_is_named ON persons(is_named)")
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_persons_last_seen ON persons(last_seen)")
                self._conn.commit()
                logger.info(f"Database successfully initialized at {self.db_path} (WAL mode enabled)")
            except Exception as e:
                logger.error(f"Failed to initialize database: {e}", exc_info=True)
                raise
                
    def add_person(self, person: Person) -> bool:
        """Saves a new Person or Visitor to the database."""
        with self._lock:
            try:
                # Serialize numpy array to raw bytes
                embedding_bytes = person.embedding.astype(np.float32).tobytes()
                
                self._conn.execute(
                    """
                    INSERT INTO persons (
                        id, name, is_named, embedding, face_image_path, 
                        created_at, updated_at, last_seen, seen_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        person.id,
                        person.name,
                        1 if person.is_named else 0,
                        embedding_bytes,
                        person.face_image_path,
                        person.created_at.isoformat(),
                        person.updated_at.isoformat(),
                        person.last_seen.isoformat(),
                        person.seen_count
                    )
                )
                self._conn.commit()
                logger.info(f"Successfully added person to DB: {person.name} (ID: {person.id})")
                return True
            except Exception as e:
                self._conn.rollback()
                logger.error(f"Error adding person {person.name} to DB: {e}", exc_info=True)
                return False
                
    def get_person(self, person_id: str) -> Optional[Person]:
        """Retrieves a Person by their unique ID."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("SELECT * FROM persons WHERE id = ?", (person_id,))
                row = cursor.fetchone()
                if row:
                    return self._row_to_person(row)
                return None
            except Exception as e:
                logger.error(f"Error fetching person {person_id}: {e}", exc_info=True)
                return None

    def get_person_by_name(self, name: str) -> Optional[Person]:
        """Retrieves a Person by their name (exact match)."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("SELECT * FROM persons WHERE name = ?", (name,))
                row = cursor.fetchone()
                if row:
                    return self._row_to_person(row)
                return None
            except Exception as e:
                logger.error(f"Error fetching person by name {name}: {e}", exc_info=True)
                return None

    def update_person(self, person: Person) -> bool:
        """Updates all mutable fields of an existing database record."""
        with self._lock:
            try:
                embedding_bytes = person.embedding.astype(np.float32).tobytes()
                self._conn.execute(
                    """
                    UPDATE persons SET 
                        name = ?,
                        is_named = ?,
                        embedding = ?,
                        face_image_path = ?,
                        updated_at = ?,
                        last_seen = ?,
                        seen_count = ?
                    WHERE id = ?
                    """,
                    (
                        person.name,
                        1 if person.is_named else 0,
                        embedding_bytes,
                        person.face_image_path,
                        person.updated_at.isoformat(),
                        person.last_seen.isoformat(),
                        person.seen_count,
                        person.id
                    )
                )
                self._conn.commit()
                logger.debug(f"Updated person in DB: {person.name} (ID: {person.id})")
                return True
            except Exception as e:
                self._conn.rollback()
                logger.error(f"Error updating person {person.name} in DB: {e}", exc_info=True)
                return False

    def increment_seen_count(self, person_id: str, last_seen_dt: datetime.datetime) -> bool:
        """Fast update to increment seen count and last_seen timestamp."""
        with self._lock:
            try:
                self._conn.execute(
                    """
                    UPDATE persons SET 
                        seen_count = seen_count + 1,
                        last_seen = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (last_seen_dt.isoformat(), last_seen_dt.isoformat(), person_id)
                )
                self._conn.commit()
                logger.debug(f"Incremented seen count for person: {person_id}")
                return True
            except Exception as e:
                self._conn.rollback()
                logger.error(f"Error incrementing seen count for {person_id}: {e}", exc_info=True)
                return False

    def get_all_embeddings(self) -> List[Tuple[str, np.ndarray, str, bool, int, str]]:
        """
        Retrieves all embeddings and metadata.
        Returns list of tuples: (id, embedding, name, is_named, seen_count, last_seen)
        Optimized to bypass loading full Person objects for fast similarity calculations.
        """
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("SELECT id, embedding, name, is_named, seen_count, last_seen FROM persons")
                results = []
                for row in cursor.fetchall():
                    # Deserialize numpy array
                    embedding = np.frombuffer(row["embedding"], dtype=np.float32)
                    results.append((
                        row["id"],
                        embedding,
                        row["name"],
                        bool(row["is_named"]),
                        row["seen_count"],
                        row["last_seen"]
                    ))
                return results
            except Exception as e:
                logger.error(f"Error retrieving embeddings: {e}", exc_info=True)
                return []

    def get_all_persons(self) -> List[Person]:
        """Retrieves all registered persons and visitors from the database."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("SELECT * FROM persons")
                return [self._row_to_person(row) for row in cursor.fetchall()]
            except Exception as e:
                logger.error(f"Error retrieving all persons: {e}", exc_info=True)
                return []

    def delete_person(self, person_id: str) -> bool:
        """Deletes a person's record from the database (for merges or pruning)."""
        with self._lock:
            try:
                self._conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))
                self._conn.commit()
                logger.info(f"Deleted person {person_id} from database.")
                return True
            except Exception as e:
                self._conn.rollback()
                logger.error(f"Error deleting person {person_id}: {e}", exc_info=True)
                return False

    def get_visitor_count(self) -> int:
        """Returns the number of unnamed visitors in the database."""
        with self._lock:
            try:
                cursor = self._conn.cursor()
                cursor.execute("SELECT COUNT(*) FROM persons WHERE is_named = 0")
                return cursor.fetchone()[0]
            except Exception as e:
                logger.error(f"Error getting visitor count: {e}", exc_info=True)
                return 0

    def close(self) -> None:
        """Closes the SQLite database connection."""
        with self._lock:
            try:
                self._conn.close()
                logger.info("Database connection closed.")
            except Exception as e:
                logger.error(f"Error closing database connection: {e}", exc_info=True)

    def _row_to_person(self, row: sqlite3.Row) -> Person:
        """Helper to build a Person object from a sqlite3.Row."""
        # Deserialize numpy array from bytes
        embedding = np.frombuffer(row["embedding"], dtype=np.float32)
        
        return Person(
            id=row["id"],
            name=row["name"],
            embedding=embedding,
            is_named=bool(row["is_named"]),
            face_image_path=row["face_image_path"],
            created_at=datetime.datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.datetime.fromisoformat(row["updated_at"]),
            last_seen=datetime.datetime.fromisoformat(row["last_seen"]),
            seen_count=row["seen_count"]
        )
