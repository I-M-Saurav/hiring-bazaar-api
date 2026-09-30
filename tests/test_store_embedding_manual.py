import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.supabase_client import get_supabase_client
from app.services.embedding_service import get_embedding_service
from app.services.profile_text_builder import build_candidate_profile_text

if __name__ == "__main__":
    client = get_supabase_client()
    embedding_service = get_embedding_service()

    # Step 1: create a fake user + candidate row (normally done via
    # Supabase Auth signup flow, which we build in Week 4). For now,
    # we insert directly to test the embeddings pipeline in isolation.
    test_user_id = str(uuid.uuid4())

    user_insert = client.table("users").insert({
        "id": test_user_id,
        "email": f"test_{test_user_id[:8]}@example.com",
        "role": "candidate",
    }).execute()
    print("Inserted test user:", user_insert.data)

    candidate_insert = client.table("candidates").insert({
        "id": test_user_id,
        "name": "Saurav Kumar",
        "branch": "Electronics & Communication Engineering",
        "cgpa": 7.516,
        "skills": ["Python", "React", "XGBoost", "System Design"],
    }).execute()
    print("Inserted test candidate:", candidate_insert.data)

    # Step 2: build profile text and generate embedding
    profile_text = build_candidate_profile_text(
        name="Saurav Kumar",
        skills=["Python", "React", "XGBoost", "System Design"],
        branch="Electronics & Communication Engineering",
    )
    embedding = embedding_service.embed_text(profile_text)
    print(f"\nGenerated embedding, dimension: {len(embedding)}")

    # Step 3: store the embedding in candidate_embeddings
    embedding_insert = client.table("candidate_embeddings").insert({
        "candidate_id": test_user_id,
        "embedding": embedding,
        "profile_text": profile_text,
    }).execute()
    print("\nInserted embedding record:", embedding_insert.data)

    print(f"\nDone. Test candidate_id: {test_user_id}")
    print("Check Supabase Table Editor -> candidate_embeddings to verify.")