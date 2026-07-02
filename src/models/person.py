from dataclasses import dataclass, field
import datetime
from typing import Optional, List
import numpy as np

@dataclass
class Person:
    """
    Domain model representing a person or visitor tracked by the system.
    Supports both named users (is_named=True) and persistent unnamed visitors (is_named=False).
    """
    id: str  # UUID v4 string
    name: str  # e.g., "Rahul" or "Visitor #1"
    embedding: np.ndarray  # 128-dimensional face embedding
    is_named: bool = False  # True if user completed voice enrollment
    face_image_path: Optional[str] = None  # Path to crop image file
    created_at: datetime.datetime = field(default_factory=datetime.datetime.now)
    updated_at: datetime.datetime = field(default_factory=datetime.datetime.now)
    last_seen: datetime.datetime = field(default_factory=datetime.datetime.now)
    seen_count: int = 1
    
    def __post_init__(self):
        # Validate embedding shape
        if not isinstance(self.embedding, np.ndarray):
            self.embedding = np.array(self.embedding, dtype=np.float32)
            
        if self.embedding.ndim != 1 or self.embedding.shape[0] != 128:
            raise ValueError(
                f"Embedding must be a 128-dimensional 1D array. Got shape {self.embedding.shape}"
            )
            
    def to_dict(self) -> dict:
        """Serializes the Person object to a dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "is_named": 1 if self.is_named else 0,
            "embedding": self.embedding.tolist(),
            "face_image_path": self.face_image_path,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "last_seen": self.last_seen.isoformat(),
            "seen_count": self.seen_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'Person':
        """Creates a Person object from a dictionary."""
        # Handle datetime parsing
        created_at = datetime.datetime.fromisoformat(data["created_at"])
        updated_at = datetime.datetime.fromisoformat(data["updated_at"])
        last_seen = datetime.datetime.fromisoformat(data["last_seen"])
        
        return cls(
            id=data["id"],
            name=data["name"],
            embedding=np.array(data["embedding"], dtype=np.float32),
            is_named=bool(data["is_named"]),
            face_image_path=data.get("face_image_path"),
            created_at=created_at,
            updated_at=updated_at,
            last_seen=last_seen,
            seen_count=data["seen_count"]
        )

    def record_visit(self) -> None:
        """Updates timestamps and seen count when the person is recognized/seen."""
        self.last_seen = datetime.datetime.now()
        self.updated_at = self.last_seen
        self.seen_count += 1
