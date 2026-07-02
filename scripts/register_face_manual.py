import os
import sys
import argparse
import uuid
import datetime
import cv2
import numpy as np

# Add project root to python search path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.infrastructure.config_manager import ConfigManager
from src.infrastructure.logging_setup import setup_logging
from src.infrastructure.database_manager import DatabaseManager
from src.models.person import Person
from src.domain.dlib_face_engine import DlibFaceEngine
from src.domain.onnx_face_engine import OnnxFaceEngine

def parse_args():
    parser = argparse.ArgumentParser(
        description="Manual face registration tool. Enrolls a person into the database using an image file."
    )
    parser.add_argument(
        "--name", 
        type=str, 
        required=True, 
        help="Name of the person to register (e.g. 'Rahul')"
    )
    parser.add_argument(
        "--image", 
        type=str, 
        required=True, 
        help="Path to the face image file (JPEG/PNG)"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config/config.yaml", 
        help="Path to config.yaml"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Initialize configuration
    cfg = ConfigManager(args.config)
    setup_logging(cfg) # Set up logging (goes to file and stdout)
    
    db_path = cfg.get("database", "db_path")
    image_dir = cfg.get("database", "image_dir")
    
    print(f"Loading database from {db_path}...")
    db = DatabaseManager(db_path)
    
    # Check if image exists
    if not os.path.exists(args.image):
        print(f"Error: Image file not found at {args.image}", file=sys.stderr)
        return 1
        
    # Read image
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Error: Could not read image at {args.image}. Supported formats include JPG, PNG, WEBP.", file=sys.stderr)
        return 1
        
    # Initialize Face Engine
    backend_pref = cfg.get("backend", "auto").lower()
    engine = None
    
    try:
        if backend_pref == "dlib":
            engine = DlibFaceEngine(cfg)
        elif backend_pref == "onnx":
            engine = OnnxFaceEngine(cfg)
        else: # auto
            try:
                engine = DlibFaceEngine(cfg)
            except (ImportError, Exception):
                print("Warning: Dlib unavailable. Falling back to MediaPipe + ONNX backend for manual registration.")
                engine = OnnxFaceEngine(cfg)
    except Exception as e:
        print(f"Error initializing face engine: {e}", file=sys.stderr)
        return 1
        
    print(f"Running detection using {engine.get_backend_name()}...")
    
    # Preprocess resolution limits if extremely large (to speed up detection)
    h, w, _ = frame.shape
    if w > 1920 or h > 1080:
        scale = min(1920 / w, 1080 / h)
        frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)
        h, w, _ = frame.shape
        
    results = engine.process_frame(frame)
    
    if not results:
        print("Error: No face detected in the image. Please use a clearer photo with good lighting.", file=sys.stderr)
        return 1
        
    if len(results) > 1:
        print(f"Warning: Multiple faces ({len(results)}) detected in the image. Using the largest face.")
        # Find largest bounding box
        largest_idx = 0
        largest_area = 0
        for i, res in enumerate(results):
            area = res.bounding_box.width * res.bounding_box.height
            if area > largest_area:
                largest_area = area
                largest_idx = i
        result = results[largest_idx]
    else:
        result = results[0]
        
    bbox = result.bounding_box
    embedding = result.embedding
    
    if embedding is None or np.all(embedding == 0):
        print("Error: Face detected but failed to compute valid face embedding.", file=sys.stderr)
        return 1
        
    # Check duplicate names/embeddings in DB
    existing_person = db.get_person_by_name(args.name)
    if existing_person:
        print(f"Warning: A person with the name '{args.name}' already exists in the database.")
        ans = input("Do you want to overwrite this entry? (y/n): ").strip().lower()
        if ans not in ['y', 'yes']:
            print("Registration cancelled.")
            db.close()
            return 0
            
    # Check duplicate face (embedding similarity scan)
    db_records = db.get_all_embeddings()
    if db_records:
        ids = [rec[0] for rec in db_records]
        embeddings = [rec[1] for rec in db_records]
        names = [rec[2] for rec in db_records]
        
        distances = np.linalg.norm(np.array(embeddings) - embedding, axis=1)
        best_idx = np.argmin(distances)
        min_dist = distances[best_idx]
        
        duplicate_thresh = cfg.get("face_recognition", "duplicate_threshold", 0.45)
        if min_dist < duplicate_thresh:
            print(f"Warning: Face is highly similar to existing user: '{names[best_idx]}' (Distance: {min_dist:.3f})")
            ans = input("Are you sure this is a different person? (y/n): ").strip().lower()
            if ans not in ['y', 'yes']:
                print("Registration cancelled.")
                db.close()
                return 0
                
    # Proceed to save cropped image
    person_id = str(uuid.uuid4())
    image_name = f"{person_id}.jpg"
    image_path = os.path.join(image_dir, image_name)
    
    # Add a bit of padding around crop
    pad_h = int(bbox.height * 0.1)
    pad_w = int(bbox.width * 0.1)
    top = max(0, bbox.top - pad_h)
    bottom = min(h, bbox.bottom + pad_h)
    left = max(0, bbox.left - pad_w)
    right = min(w, bbox.right + pad_w)
    
    crop = frame[top:bottom, left:right]
    cv2.imwrite(image_path, crop)
    
    # Save metadata to DB
    now = datetime.datetime.now()
    person = Person(
        id=person_id,
        name=args.name,
        embedding=embedding,
        is_named=True,
        face_image_path=image_path,
        created_at=now,
        updated_at=now,
        last_seen=now,
        seen_count=1
    )
    
    if existing_person:
        # Overwrite existing record
        person.id = existing_person.id
        # Remove old image file if it exists
        if existing_person.face_image_path and os.path.exists(existing_person.face_image_path):
            try:
                os.remove(existing_person.face_image_path)
            except Exception:
                pass
        success = db.update_person(person)
    else:
        success = db.add_person(person)
        
    db.close()
    
    if success:
        print(f"Success! Enrolled '{args.name}' with ID: {person.id}")
        print(f"Face crop saved to {image_path}")
        return 0
    else:
        print("Error: Failed to write profile to database.", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
