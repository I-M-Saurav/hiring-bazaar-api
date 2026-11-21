"""
Resume section segmentation (blueprint Section 5.1).

Splits resume lines into canonical sections (education, experience,
projects, skills, achievements, responsibilities, summary,
certifications) so later stages know WHERE a line came from:
  - projects[] and internships[] are parsed from their own sections;
  - ambiguous short skill names ("TS", "CV", "Railway") are trusted only
    inside the skills section, where they almost always mean the
    technology (see SkillExtractor).

A line is a heading when, after stripping bullets and punctuation, it is a
known heading phrase, optionally followed by a separator and inline
content ("Skills: Python, SQL" or the flattened "Skills * Programming...").
Lines before the first heading are the "header" (name, contact details).
"""

import re
from dataclasses import dataclass, field

# Canonical section -> heading phrases (lower-case, punctuation-free)
SECTION_HEADINGS: dict[str, tuple[str, ...]] = {
    "education": (
        "education", "education details", "educational qualifications", "academic details",
        "academic qualifications", "scholastic achievements and education",
    ),
    "experience": (
        "internships", "internship", "experience", "work experience", "professional experience",
        "employment", "employment history", "work history", "internship experience",
        "industrial experience", "company details", "industry experience",
    ),
    "projects": (
        "projects", "project", "academic projects", "personal projects", "key projects",
        "technical projects", "project details", "projects undertaken",
    ),
    "skills": (
        "skills", "technical skills", "skill set", "skillset", "key skills", "core skills",
        "technical expertise", "technologies", "tools and technologies", "skills and expertise",
        "programming skills", "computer skills", "it skills", "technical proficiency",
    ),
    "achievements": (
        "achievements", "awards", "awards and achievements", "academic achievements",
        "awards scholarships academic achievements", "honors and awards", "accomplishments",
        "scholastic achievements",
    ),
    "responsibilities": (
        "positions of responsibility", "positions of responsibility extra curriculars",
        "positions of responsibility and extra curriculars", "extra curricular activities",
        "extracurricular activities", "extra curriculars", "leadership", "activities",
        "co curricular activities", "volunteering",
    ),
    "certifications": ("certifications", "certificates", "courses", "courses and certifications"),
    "summary": ("summary", "profile", "objective", "career objective", "about me", "profile summary"),
}

_PHRASE_TO_SECTION = {phrase: section for section, phrases in SECTION_HEADINGS.items() for phrase in phrases}
_MAX_HEADING_WORDS = max(len(p.split()) for p in _PHRASE_TO_SECTION)
_BULLET = re.compile(r"^[\s•●▪‣⁃·�*\-–—>]+")
_NON_WORD = re.compile(r"[^a-z0-9 ]+")


@dataclass
class ResumeSections:
    header: list[str] = field(default_factory=list)
    sections: dict[str, list[str]] = field(default_factory=dict)

    def lines(self, section: str) -> list[str]:
        return self.sections.get(section, [])

    def text(self, section: str) -> str:
        return "\n".join(self.lines(section))

    @property
    def found(self) -> list[str]:
        return [name for name, lines in self.sections.items() if lines]


def _normalise(text: str) -> str:
    text = _NON_WORD.sub(" ", text.lower().replace("&", " and "))
    return " ".join(text.split())


def _match_heading(line: str) -> tuple[str, str] | None:
    """
    Returns (section, inline_content) if the line starts with a heading.
    The heading must be the whole line, or be followed by an explicit
    separator (":", "*", "-", "|", "•"). Requiring the separator stops a
    sentence such as "Experience with React and Node" from being taken as
    a new section.
    """
    stripped = _BULLET.sub("", line).strip()
    words = stripped.split()
    for n in range(min(_MAX_HEADING_WORDS + 2, len(words)), 0, -1):
        candidate = " ".join(words[:n])
        section = _PHRASE_TO_SECTION.get(_normalise(candidate))
        if section is None:
            continue
        rest = " ".join(words[n:]).strip()
        if not rest:
            return section, ""
        if rest[0] in ":*-|–—•":
            return section, rest.lstrip(":*-|–—• ").strip()
    return None


def segment(lines: list[str]) -> ResumeSections:
    result = ResumeSections()
    current: str | None = None
    for line in lines:
        heading = _match_heading(line)
        if heading is not None:
            current, inline = heading
            result.sections.setdefault(current, [])
            if inline:
                result.sections[current].append(inline)
            continue
        if current is None:
            result.header.append(line)
        else:
            result.sections[current].append(line)
    return result
