import re
from dataclasses import dataclass, field


@dataclass
class ParsedContactInfo:
    """Basic structured fields extracted via deterministic patterns."""
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    cgpa: float | None = None
    graduation_year: int | None = None


@dataclass
class RawResumeText:
    """Result of PDF text extraction, before any NLP is applied."""
    full_text: str
    page_count: int
    lines: list[str] = field(default_factory=list)


class ResumeTextExtractor:
    """
    Stage 1 of the resume parsing pipeline: PDF -> raw text.

    Uses pdfplumber instead of simpler libraries (e.g. PyPDF2) because
    pdfplumber handles multi-column layouts and embedded tables correctly,
    both of which are common in resume formats and break naive extractors.
    """

    @staticmethod
    def extract(pdf_path: str) -> RawResumeText:
        import pdfplumber

        all_text_parts: list[str] = []
        with pdfplumber.open(pdf_path) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    all_text_parts.append(text)

        full_text = "\n".join(all_text_parts)
        lines = [line.strip() for line in full_text.split("\n") if line.strip()]

        return RawResumeText(
            full_text=full_text,
            page_count=page_count,
            lines=lines,
        )


class PatternFieldExtractor:
    """
    Stage 2 (partial) of the pipeline: deterministic pattern-based extraction
    for fields that follow predictable formats. Regex outperforms NER here
    because these fields (email, phone, CGPA) have consistent structure —
    a statistical NER model adds noise where a pattern match is exact.
    """

    EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")

    # Matches Indian and international phone formats: +91 98765 43210, 9876543210, etc.
    PHONE_PATTERN = re.compile(r"(?:\+?\d{1,3}[-.\s]?)?\d{10}\b")

    # Matches CGPA in forms like: "CGPA: 8.4", "CGPA - 8.4/10", "8.4 CGPA", "GPA: 8.4"
    CGPA_PATTERN = re.compile(
        r"(?:CGPA|GPA)\s*[:\-]?\s*(\d\.\d{1,3})(?:\s*/\s*10)?|"
        r"(\d\.\d{1,3})\s*/\s*10\s*(?:CGPA|GPA)?",
        re.IGNORECASE,
    )

    
    # Matches a standalone 4-digit year that looks like a graduation year (2020-2030 range)
    GRAD_YEAR_PATTERN = re.compile(r"\b(202[0-9]|2030)\b")

    @classmethod
    def extract_email(cls, text: str) -> str | None:
        match = cls.EMAIL_PATTERN.search(text)
        return match.group(0) if match else None

    @classmethod
    def extract_phone(cls, text: str) -> str | None:
        match = cls.PHONE_PATTERN.search(text)
        if not match:
            return None
        # Normalize: strip spaces/dashes, keep leading + if present
        raw = match.group(0)
        digits = re.sub(r"[^\d+]", "", raw)
        return digits

    @classmethod
    def extract_cgpa(cls, text: str) -> float | None:
        # Primary: explicit "CGPA: X.XX" style label
        match = cls.CGPA_PATTERN.search(text)
        if match:
            value = match.group(1) or match.group(2)
            try:
                cgpa = float(value)
                if 0.0 <= cgpa <= 10.0:
                    return cgpa
            except ValueError:
                pass

        # Fallback: scan line-by-line for a row mentioning "B.Tech" that
        # contains a decimal number NOT immediately followed by "%".
        # This handles flattened PDF tables (pdfplumber loses column
        # structure) where CGPA appears without an adjacent "CGPA" label,
        # alongside percentage values from other rows (e.g. Class X/XII
        # marks) that must be excluded.
        decimal_not_percent = re.compile(r"(\d{1,2}\.\d{1,3})(?!\s*%)")

        for line in text.split("\n"):
            if "b.tech" in line.lower() or "btech" in line.lower():
                candidates = decimal_not_percent.findall(line)
                for value in candidates:
                    try:
                        cgpa = float(value)
                        if 0.0 <= cgpa <= 10.0:
                            return cgpa
                    except ValueError:
                        continue

        return None

    @classmethod
    def extract_graduation_year(cls, text: str) -> int | None:
        """
        Returns the most likely graduation year: the latest year mentioned
        in the 2020-2030 range. Resumes often list multiple years (school,
        college start, expected graduation) — the max is a reasonable
        heuristic for "expected/actual graduation year".
        """
        matches = cls.GRAD_YEAR_PATTERN.findall(text)
        if not matches:
            return None
        years = [int(y) for y in matches]
        return max(years)


class NameExtractor:
    """
    Extracts candidate name using spaCy NER (PERSON entities), with a
    fallback heuristic: the first non-empty line of a resume is very
    commonly the candidate's name, since resumes are conventionally
    formatted with the name as the header.
    """

    def __init__(self, nlp):
        self._nlp = nlp

    def extract(self, raw: RawResumeText) -> str | None:
        # Heuristic fallback first (cheap): check first 3 lines for a
        # short, title-cased line that looks like a name.
        for line in raw.lines[:3]:
            if self._looks_like_name(line):
                return line

        # NER fallback: scan first 500 chars for a PERSON entity.
        doc = self._nlp(raw.full_text[:500])
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                return ent.text

        return None

    @staticmethod
    def _looks_like_name(line: str) -> bool:
        words = line.split()
        if not (1 <= len(words) <= 4):
            return False
        if any(char.isdigit() for char in line):
            return False
        if "@" in line or "http" in line.lower():
            return False
        # Most words should be capitalized (Title Case)
        capitalized = sum(1 for w in words if w[:1].isupper())
        return capitalized >= len(words) - 1

class SkillExtractor:
    """
    Stage 2 (skill extraction) of the resume parsing pipeline.

    Matches against the curated skill vocabulary using two techniques:
      1. Multi-word phrase matching (e.g. "Next.js", "System Design") —
         checked first since longer matches are more specific.
      2. Single-token matching against word boundaries — catches skills
         mentioned inline within sentences (e.g. "...using Go with Raft
         consensus..." inside a project bullet, not just a Skills section).

    This is the "EntityRuler-style pattern matching" half of the hybrid
    approach in Section 5.1. The "semantic similarity lookup" half is
    added in Week 2 once the bi-encoder (all-MiniLM-L6-v2) is available —
    that will catch skills phrased in ways this vocabulary doesn't
    explicitly list (paraphrases, unseen synonyms).
    """

    def __init__(self):
        from app.services.skill_vocabulary import ALIAS_TO_CANONICAL

        self._alias_lookup = ALIAS_TO_CANONICAL
        # Sort aliases by word count (longest first) so multi-word skills
        # like "system design" are matched before their component words
        # would otherwise be checked individually.
        self._sorted_aliases = sorted(
            self._alias_lookup.keys(), key=lambda s: -len(s.split())
        )

    def extract(self, text: str) -> list[str]:
        text_lower = text.lower()
        found_canonical: set[str] = set()

        for alias in self._sorted_aliases:
            # Exclude alphanumeric AND +/# from boundaries, so "C" inside
            # "C++" or "C#" doesn't falsely match standalone "C".
            pattern = (
                r"(?<![a-zA-Z0-9+#])"
                + re.escape(alias)
                + r"(?![a-zA-Z0-9+#])"
            )
            if re.search(pattern, text_lower):
                found_canonical.add(self._alias_lookup[alias])

        return sorted(found_canonical)
class ResumeParser:
    """
    Orchestrates the full resume parsing pipeline:
      1. PDF -> raw text (ResumeTextExtractor)
      2. Structured field extraction (PatternFieldExtractor, NameExtractor)
      3. Skill extraction (SkillExtractor)
    """

    def __init__(self):
        self._nlp = None  # lazy-loaded, spaCy model load is expensive
        self._skill_extractor = SkillExtractor()

    def _get_nlp(self):
        if self._nlp is None:
            import spacy
            self._nlp = spacy.load("en_core_web_lg")
        return self._nlp

    def parse(self, pdf_path: str) -> dict:
        """
        Full pipeline: returns a dict matching the structured profile
        shape from Section 5.1 of the blueprint (subset — projects,
        internships, cp_handles added in a later pass).
        """
        raw = ResumeTextExtractor.extract(pdf_path)
        name_extractor = NameExtractor(self._get_nlp())

        contact_info = ParsedContactInfo(
            name=name_extractor.extract(raw),
            email=PatternFieldExtractor.extract_email(raw.full_text),
            phone=PatternFieldExtractor.extract_phone(raw.full_text),
            cgpa=PatternFieldExtractor.extract_cgpa(raw.full_text),
            graduation_year=PatternFieldExtractor.extract_graduation_year(raw.full_text),
        )

        skills = self._skill_extractor.extract(raw.full_text)

        return {
            "name": contact_info.name,
            "email": contact_info.email,
            "phone": contact_info.phone,
            "cgpa": contact_info.cgpa,
            "graduation_year": contact_info.graduation_year,
            "skills": skills,
            "page_count": raw.page_count,
        }

    def parse_contact_info(self, pdf_path: str) -> tuple[RawResumeText, ParsedContactInfo]:
        """Kept for backward compatibility with the Stage A test script."""
        raw = ResumeTextExtractor.extract(pdf_path)
        name_extractor = NameExtractor(self._get_nlp())

        contact_info = ParsedContactInfo(
            name=name_extractor.extract(raw),
            email=PatternFieldExtractor.extract_email(raw.full_text),
            phone=PatternFieldExtractor.extract_phone(raw.full_text),
            cgpa=PatternFieldExtractor.extract_cgpa(raw.full_text),
            graduation_year=PatternFieldExtractor.extract_graduation_year(raw.full_text),
        )
        return raw, contact_info