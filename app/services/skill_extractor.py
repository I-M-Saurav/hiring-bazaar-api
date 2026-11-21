"""
Hybrid skill extraction (blueprint Section 5.1): pattern matching against
the curated vocabulary, plus semantic matching with the bi-encoder.

Layer 1 - pattern matching (EntityRuler-style)
  Every vocabulary alias is matched on word boundaries that also exclude
  + and # (so "C" is not found inside "C++" or "C#") and a preceding dot
  (so "js" is not found inside "Node.js"). Longer aliases are matched
  first. Short aliases that are also ordinary words get rules:
    CASE_SENSITIVE_ALIASES  only the technology's own casing counts:
                            "Go" (but not "go live"), "REST" (not
                            "rest"), "iOS" (not Cisco "IOS"), "Flask"
                            (not a lab flask), "Rust" (not corrosion) ...
    SKILLS_SECTION_ONLY     too ambiguous anywhere else, so only trusted
                            inside the skills section: "TS", "CV" (also
                            means resume), "DL", "CP", "py", "Railway"
                            (Indian Railways)
  These rules came from false positives found by running the parser over
  the Kaggle UpdatedResumeDataSet ("go live", "Central Railway", "FS, TS",
  "Firewall IOS Upgrade").

Layer 2 - semantic matching (all-MiniLM-L6-v2)
  Skills-section phrases that no pattern covers are embedded and compared
  with every vocabulary alias. A phrase maps to the closest skill when the
  cosine similarity is at least SEMANTIC_THRESHOLD (0.72). Calibration
  (tests/test_semantic_skill_threshold_manual.py): synonyms such as
  "Postgres DB" -> PostgreSQL score 0.74-1.0; unrelated phrases top out at
  0.67 ("jQuery" -> JavaScript). Only skills-section phrases are matched
  semantically, so ordinary sentences are never forced onto a skill.

Phrases that match neither layer are returned as unrecognised (real
skills missing from the vocabulary, such as "Kotlin"). They are not added
to skills, so they cannot distort skill_depth_score.
"""

import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from app.services.embedding_service import get_embedding_service
from app.services.resume_sections import ResumeSections
from app.services.skill_vocabulary import ALIAS_TO_CANONICAL

SEMANTIC_THRESHOLD = 0.72
MAX_SEMANTIC_PHRASE_WORDS = 4

# alias (lower-case) -> spellings that count, matched case-sensitively
CASE_SENSITIVE_ALIASES: dict[str, tuple[str, ...]] = {
    "go": ("Go",),
    "rest": ("REST",),
    "ios": ("iOS",),
    "ml": ("ML",),
    "c": ("C",),
    "rust": ("Rust",),
    "flask": ("Flask",),
    "express": ("Express",),
    "raft": ("Raft",),
}
# Extra context that must NOT follow a case-sensitive match
NEGATIVE_LOOKAHEAD: dict[str, str] = {
    "go": r"(?![\s\-]*live)",  # "Go live" / "Go-live" is a project milestone
}
SKILLS_SECTION_ONLY = frozenset({"ts", "cv", "dl", "cp", "py", "railway"})

# Category labels that often prefix a skills line ("Computer languages C++, ...")
_CATEGORY_LABEL = re.compile(
    r"^(?:computer|programming|scripting)?\s*languages?(?:\s+known)?|^software\s+packages?|"
    r"^tools(?:\s+and\s+technologies)?|^frameworks?(?:\s+and\s+libraries)?|^libraries|^databases?|"
    r"^technologies|^web\s+technologies|^operating\s+systems?|^others?|^soft\s+skills|^developer\s+tools|"
    r"^cloud(?:\s+platforms?)?|^platforms?",
    re.IGNORECASE,
)
_PHRASE_SPLIT = re.compile(r"[,;|•·●]|\s+and\s+")
_HUMAN_LANGUAGES = frozenset({
    "english", "hindi", "bengali", "telugu", "tamil", "marathi", "gujarati", "kannada", "malayalam",
    "punjabi", "urdu", "odia", "french", "german", "spanish", "japanese", "sanskrit",
})


@dataclass(frozen=True)
class SkillMatch:
    skill: str
    method: str  # "pattern" | "semantic"
    evidence: str
    score: float | None = None  # cosine similarity for semantic matches


def _boundary_pattern(alias_text: str, flags: int = 0, lookahead: str = "") -> re.Pattern[str]:
    # A dot before the alias is also a non-boundary, so "js" is not found
    # inside "Node.js" / "Next.js" (which would add a false JavaScript).
    return re.compile(r"(?<![a-zA-Z0-9+#.])" + re.escape(alias_text) + r"(?![a-zA-Z0-9+#])" + lookahead, flags)


def _snippet(text: str, match: re.Match[str], width: int = 40) -> str:
    start, end = max(0, match.start() - width), min(len(text), match.end() + width)
    return " ".join(text[start:end].split())


class SemanticSkillMatcher:
    """Nearest vocabulary alias by bi-encoder cosine similarity."""

    def __init__(self, threshold: float = SEMANTIC_THRESHOLD):
        self.threshold = threshold
        self._alias_texts = list(ALIAS_TO_CANONICAL)
        self._alias_skills = [ALIAS_TO_CANONICAL[a] for a in self._alias_texts]
        self._matrix: np.ndarray | None = None

    def _vocabulary_matrix(self) -> np.ndarray:
        if self._matrix is None:
            vectors = np.asarray(get_embedding_service().embed_batch(self._alias_texts), dtype=float)
            self._matrix = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return self._matrix

    def best_matches(self, phrases: list[str]) -> list[tuple[str, str, float]]:
        """(phrase, closest skill, similarity) for each phrase."""
        if not phrases:
            return []
        queries = np.asarray(get_embedding_service().embed_batch(phrases), dtype=float)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
        similarities = queries @ self._vocabulary_matrix().T
        best = similarities.argmax(axis=1)
        return [(p, self._alias_skills[i], float(similarities[row, i])) for row, (p, i) in enumerate(zip(phrases, best))]


class SkillExtractor:
    def __init__(self, semantic_matcher: SemanticSkillMatcher | None = None):
        self._semantic = semantic_matcher
        aliases = sorted(ALIAS_TO_CANONICAL, key=lambda a: (-len(a.split()), -len(a)))
        self._general: list[tuple[str, re.Pattern[str]]] = []
        self._skills_only: list[tuple[str, re.Pattern[str]]] = []
        for alias in aliases:
            skill = ALIAS_TO_CANONICAL[alias]
            if alias in CASE_SENSITIVE_ALIASES:
                lookahead = NEGATIVE_LOOKAHEAD.get(alias, "")
                for spelling in CASE_SENSITIVE_ALIASES[alias]:
                    self._general.append((skill, _boundary_pattern(spelling, 0, lookahead)))
            elif alias in SKILLS_SECTION_ONLY:
                self._skills_only.append((skill, _boundary_pattern(alias, re.IGNORECASE)))
            else:
                self._general.append((skill, _boundary_pattern(alias, re.IGNORECASE)))

    def _pattern_matches(self, text: str, skills_section: bool) -> dict[str, SkillMatch]:
        found: dict[str, SkillMatch] = {}
        patterns = self._general + (self._skills_only if skills_section else [])
        for skill, pattern in patterns:
            if skill in found:
                continue
            match = pattern.search(text)
            if match:
                found[skill] = SkillMatch(skill, "pattern", _snippet(text, match))
        return found

    def extract(self, text: str) -> list[str]:
        """Pattern layer over free text (no section information, so the
        skills-section-only aliases are not used). Kept for callers that
        only have plain text."""
        return sorted(self._pattern_matches(text, skills_section=False))

    @staticmethod
    def skill_phrases(skills_lines: list[str]) -> list[str]:
        phrases: list[str] = []
        for line in skills_lines:
            for raw in _PHRASE_SPLIT.split(line):
                phrase = _CATEGORY_LABEL.sub("", raw.strip(" .:()[]-*\t")).strip(" .:()[]-*\t")
                if phrase:
                    phrases.append(phrase)
        return phrases

    def extract_from_sections(
        self, sections: ResumeSections, full_text: str
    ) -> tuple[list[SkillMatch], list[str]]:
        """
        All three layers. Returns (matches sorted by skill, unrecognised
        skills-section phrases).
        """
        skills_text = sections.text("skills")
        found = self._pattern_matches(full_text, skills_section=False)
        for skill, match in self._pattern_matches(skills_text, skills_section=True).items():
            found.setdefault(skill, match)

        unrecognised: list[str] = []
        if skills_text:
            pending = []
            for phrase in self.skill_phrases(sections.lines("skills")):
                if self._pattern_matches(phrase, skills_section=True):
                    continue  # already covered by an exact alias
                if phrase.lower() in _HUMAN_LANGUAGES or len(phrase.split()) > MAX_SEMANTIC_PHRASE_WORDS:
                    continue
                pending.append(phrase)
            if self._semantic is not None:
                for phrase, skill, score in self._semantic.best_matches(pending):
                    if score >= self._semantic.threshold:
                        found.setdefault(skill, SkillMatch(skill, "semantic", phrase, round(score, 3)))
                    else:
                        unrecognised.append(phrase)
            else:
                unrecognised = pending

        return sorted(found.values(), key=lambda m: m.skill.lower()), unrecognised


@lru_cache
def get_skill_extractor() -> SkillExtractor:
    """Singleton with semantic matching on (vocabulary embeddings are cached)."""
    return SkillExtractor(SemanticSkillMatcher())
