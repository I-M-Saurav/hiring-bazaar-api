import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.supabase_client import get_supabase_client
from app.services.embedding_service import get_embedding_service
from app.services.profile_text_builder import build_candidate_profile_text

TEST_CANDIDATES = [
    {
        "name": "Priya Sharma",
        "branch": "Computer Science",
        "cgpa": 8.9,
        "skills": ["Java", "Spring Boot", "MySQL", "AWS", "Microservices"],
    },
    {
        "name": "Rahul Verma",
        "branch": "Computer Science",
        "cgpa": 7.2,
        "skills": ["Python", "Machine Learning", "PyTorch", "Deep Learning", "Computer Vision"],
    },
    {
        "name": "Ananya Iyer",
        "branch": "Electronics & Communication Engineering",
        "cgpa": 6.8,
        "skills": ["Arduino", "C", "Embedded Systems", "Circuit Design"],
    },
]

if __name__ == "__main__":
    client = get_supabase_client()
    embedding_service = get_embedding_service()

    for candidate_data in TEST_CANDIDATES:
        test_user_id = str(uuid.uuid4())

        client.table("users").insert({
            "id": test_user_id,
            "email": f"test_{test_user_id[:8]}@example.com",
            "role": "candidate",
        }).execute()

        client.table("candidates").insert({
            "id": test_user_id,
            "name": candidate_data["name"],
            "branch": candidate_data["branch"],
            "cgpa": candidate_data["cgpa"],
            "skills": candidate_data["skills"],
        }).execute()

        profile_text = build_candidate_profile_text(
            name=candidate_data["name"],
            skills=candidate_data["skills"],
            branch=candidate_data["branch"],
        )
        embedding = embedding_service.embed_text(profile_text)

        client.table("candidate_embeddings").insert({
            "candidate_id": test_user_id,
            "embedding": embedding,
            "profile_text": profile_text,
        }).execute()

        print(f"Inserted: {candidate_data['name']} ({test_user_id})")

    print("\nDone seeding test candidates.")