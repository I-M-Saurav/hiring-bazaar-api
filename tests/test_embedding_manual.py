import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.embedding_service import get_embedding_service
from app.services.profile_text_builder import build_candidate_profile_text

if __name__ == "__main__":
    service = get_embedding_service()

    profile_text = build_candidate_profile_text(
        name="Saurav Kumar",
        skills=["Python", "React", "XGBoost", "System Design"],
        branch="Electronics & Communication Engineering",
        projects=[
            {
                "title": "Distributed Key-Value Store with Raft Consensus",
                "description": "Implemented a distributed key-value store in Go with Raft consensus for leader election and log replication",
                "tech_stack": ["Go", "Raft consensus"],
            }
        ],
    )

    print("=" * 50)
    print("PROFILE TEXT TO EMBED:")
    print(profile_text)
    print("=" * 50)

    print("Generating embedding (first run downloads the model, ~80MB, be patient)...")
    embedding = service.embed_text(profile_text)

    print(f"Embedding dimension: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")
    print("=" * 50)