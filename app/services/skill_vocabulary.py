"""
Curated skill vocabulary for resume parsing.

Organized by category for maintainability. Each skill maps to its
canonical display form. Extraction is case-insensitive; the vocabulary
also includes common aliases/abbreviations that resolve to the same
canonical skill (e.g. "js" -> "JavaScript"), which is critical because
resumes rarely use fully standardized naming.

This is a starter set (~150 skills) covering the categories most
relevant to placements. It's structured to be trivially extensible
toward the 2000+ vocabulary mentioned in the blueprint (Section 5.1) —
just append entries, no logic changes needed.
"""

# canonical_name -> set of aliases (lowercase) that should also match
SKILL_VOCABULARY: dict[str, set[str]] = {
    # Programming languages
    "Python": {"python", "python3", "py"},
    "JavaScript": {"javascript", "js"},
    "TypeScript": {"typescript", "ts"},
    "C++": {"c++", "cpp"},
    "C": {"c programming"},
    "Java": {"java"},
    "Go": {"go", "golang"},
    "Rust": {"rust"},
    "SQL": {"sql"},
    "HTML": {"html", "html5"},
    "CSS": {"css", "css3"},

    # Web frameworks / libraries
    "React": {"react", "react.js", "reactjs"},
    "Next.js": {"next.js", "nextjs", "next js"},
    "Node.js": {"node.js", "nodejs", "node js"},
    "Express": {"express", "express.js", "expressjs"},
    "Vue.js": {"vue.js", "vuejs", "vue"},
    "Angular": {"angular", "angular.js"},
    "Django": {"django"},
    "Flask": {"flask"},
    "FastAPI": {"fastapi", "fast api"},
    "Socket.io": {"socket.io", "socketio"},
    "GraphQL": {"graphql"},
    "REST API": {"rest api", "restful api", "rest"},

    # Databases
    "MySQL": {"mysql"},
    "PostgreSQL": {"postgresql", "postgres"},
    "MongoDB": {"mongodb", "mongo"},
    "Redis": {"redis"},
    "Supabase": {"supabase"},
    "Firebase": {"firebase"},
    "SQLite": {"sqlite"},

    # Cloud / DevOps
    "AWS": {"aws", "amazon web services"},
    "Docker": {"docker"},
    "Kubernetes": {"kubernetes", "k8s"},
    "Git": {"git"},
    "GitHub": {"github"},
    "GitLab": {"gitlab"},
    "Linux": {"linux"},
    "CI/CD": {"ci/cd", "cicd", "continuous integration"},
    "Railway": {"railway"},
    "Vercel": {"vercel"},

    # ML / Data Science
    "Machine Learning": {"machine learning", "ml"},
    "Deep Learning": {"deep learning", "dl"},
    "XGBoost": {"xgboost"},
    "TensorFlow": {"tensorflow"},
    "PyTorch": {"pytorch"},
    "scikit-learn": {"scikit-learn", "sklearn", "scikit learn"},
    "Pandas": {"pandas"},
    "NumPy": {"numpy"},
    "SHAP": {"shap"},
    "NetworkX": {"networkx"},
    "spaCy": {"spacy"},
    "NLP": {"nlp", "natural language processing"},
    "Computer Vision": {"computer vision", "cv"},
    "Streamlit": {"streamlit"},

    # Systems / Networking
    "Distributed Systems": {"distributed systems"},
    "Raft Consensus": {"raft consensus", "raft"},
    "System Design": {"system design"},
    "WebRTC": {"webrtc"},
    "WebSockets": {"websockets", "websocket"},
    "Microservices": {"microservices"},
    "Kafka": {"kafka", "apache kafka"},

    # Tools
    "Figma": {"figma"},
    "Postman": {"postman"},
    "Arduino": {"arduino"},
    "Jupyter": {"jupyter", "jupyter notebook"},
    "VS Code": {"vs code", "vscode"},

    # Competitive programming / algorithmic
    "Competitive Programming": {"competitive programming", "cp"},
    "Data Structures": {"data structures", "dsa"},
    "Algorithms": {"algorithms"},

    # Security
    "SHA-256": {"sha-256", "sha256"},
    "Cryptography": {"cryptography"},

    # Mobile
    "React Native": {"react native"},
    "Flutter": {"flutter"},
    "Android": {"android development", "android"},
    "iOS": {"ios development", "ios"},
}


def build_alias_lookup() -> dict[str, str]:
    """
    Flattens SKILL_VOCABULARY into a single alias -> canonical_name lookup
    for O(1) matching, built once at module load.
    """
    lookup: dict[str, str] = {}
    for canonical, aliases in SKILL_VOCABULARY.items():
        lookup[canonical.lower()] = canonical
        for alias in aliases:
            lookup[alias.lower()] = canonical
    return lookup


ALIAS_TO_CANONICAL: dict[str, str] = build_alias_lookup()