import pytest
import numpy as np
import datetime
import uuid

from src.models.person import Person

def test_db_manager_crud(test_db, dummy_embedding):
    person_id = str(uuid.uuid4())
    now = datetime.datetime.now()
    
    person = Person(
        id=person_id,
        name="Rahul Test",
        embedding=dummy_embedding,
        is_named=True,
        face_image_path="dummy/path.jpg",
        created_at=now,
        updated_at=now,
        last_seen=now,
        seen_count=1
    )
    
    # 1. Add Person
    assert test_db.add_person(person) is True
    
    # 2. Get Person by ID
    fetched = test_db.get_person(person_id)
    assert fetched is not None
    assert fetched.name == "Rahul Test"
    assert fetched.is_named is True
    assert np.allclose(fetched.embedding, dummy_embedding)
    
    # 3. Get Person by Name
    fetched_name = test_db.get_person_by_name("Rahul Test")
    assert fetched_name is not None
    assert fetched_name.id == person_id
    
    # 4. Update Person (Seen Count increment)
    fetched.record_visit()
    assert test_db.update_person(fetched) is True
    
    re_fetched = test_db.get_person(person_id)
    assert re_fetched.seen_count == 2
    
    # 5. Get all embeddings
    embeddings = test_db.get_all_embeddings()
    assert len(embeddings) == 1
    assert embeddings[0][0] == person_id
    assert np.allclose(embeddings[0][1], dummy_embedding)
    assert embeddings[0][2] == "Rahul Test"
    assert embeddings[0][3] is True
    
    # 6. Delete Person
    assert test_db.delete_person(person_id) is True
    assert test_db.get_person(person_id) is None
