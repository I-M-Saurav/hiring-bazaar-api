"""
Structured entries from resume sections (blueprint Section 5.1 output):
projects[], internships[] and cp_handles.

Entry segmentation (projects / experience sections)
  pdfplumber flattens layout, so an entry looks like:
      Title | Organisation            Month YYYY - Month YYYY   <- header
      • bullet ...                                               <- description
      wrapped continuation of the bullet                         <- continuation
  A non-bullet line starts a new entry when it looks like a header (has a
  "|" separator or a date range) and the current entry already has a
  description. Otherwise it belongs to the current entry: part of a header
  that wrapped onto two lines (title, then dates), or a continuation of the
  last bullet.

Internships
  role     = text before "|" in the header
  company  = text after "|" (minus dates); if there is no "|", the first
             ORG entity spaCy NER finds in the header line
  tier     = companies.tier convention (1 FAANG/top-tier, 2 product,
             3 service) from a small curated list; None when the company
             is not in it (compute_internship_tier then counts it as an
             internship of the lowest strength). The companies table can
             override this once it is populated.

CP handles
  A rating is a number that follows "max", "rating" or "rated" and sits
  within 60 characters of a platform name, so "Codeforces Round 1107" or
  "Global rank 366" are never read as ratings.
"""

import re
from dataclasses import dataclass, field
from datetime import date

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DATE = rf"(?:{_MONTH}\.?\s*,?\s*)?(?:19|20)\d{{2}}"
_PRESENT = r"(?:present|current|now|ongoing|till\s+date)"
DATE_RANGE = re.compile(rf"({_DATE})\s*(?:-|–|—|to)\s*({_DATE}|{_PRESENT})|({_DATE})", re.IGNORECASE)
_BULLET = re.compile(r"^[•●▪‣⁃·�*\-–—>]\s*")

# companies.tier convention: 1 = FAANG/top-tier, 2 = product, 3 = service
KNOWN_COMPANY_TIERS: dict[str, int] = {
    **{name: 1 for name in (
        "google", "microsoft", "amazon", "meta", "facebook", "apple", "netflix", "nvidia", "deepmind",
    )},
    **{name: 2 for name in (
        "adobe", "salesforce", "oracle", "atlassian", "flipkart", "uber", "swiggy", "zomato", "razorpay",
        "paytm", "phonepe", "cred", "intuit", "samsung", "qualcomm", "texas instruments", "intel",
        "linkedin", "walmart", "goldman sachs", "de shaw", "d. e. shaw", "tower research", "sprinklr",
        "rubrik", "nutanix", "cisco", "vmware", "zoho", "freshworks", "meesho", "groww", "zerodha",
    )},
    **{name: 3 for name in (
        "tcs", "tata consultancy services", "infosys", "wipro", "accenture", "cognizant", "capgemini",
        "hcl", "hcltech", "tech mahindra", "lti", "ltimindtree", "mphasis", "deloitte",
    )},
}

# "Data Science Intern at Microsoft Research, Bangalore" -> "Microsoft Research"
_AT_COMPANY = re.compile(r"(?:\bat|@)\s+([A-Z][\w&.'\- ]*?)\s*(?:,|\(|\||$|\s-\s|\s–\s)")
# spaCy sometimes tags a job title as ORG ("Data Science Intern"); such
# spans are never the company.
_ROLE_WORDS = re.compile(
    r"\b(?:intern|internship|engineer|developer|analyst|trainee|associate|scientist|manager|"
    r"consultant|researcher|designer|assistant|fellow)\b",
    re.IGNORECASE,
)

_PLATFORMS = {"codeforces": "codeforces", "codechef": "codechef", "leetcode": "leetcode"}
_RATING = re.compile(r"(?:max(?:imum)?(?:\s+rating)?|rating|rated)\s*[:\-]?\s*(?:of\s*)?(\d{3,4})", re.IGNORECASE)
_HANDLE = re.compile(r"handle\s*[:\-]?\s*@?([A-Za-z0-9_.\-]{2,32})", re.IGNORECASE)


@dataclass
class Entry:
    header: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)

    @property
    def header_text(self) -> str:
        return " ".join(self.header)

    @property
    def description(self) -> str:
        return " ".join(self.bullets)


def _is_header_like(line: str) -> bool:
    return "|" in line or DATE_RANGE.search(line) is not None


def split_entries(lines: list[str]) -> list[Entry]:
    entries: list[Entry] = []
    for line in lines:
        if _BULLET.match(line):
            if not entries:
                entries.append(Entry())
            entries[-1].bullets.append(_BULLET.sub("", line).strip())
        elif not entries or (entries[-1].bullets and _is_header_like(line)):
            entries.append(Entry(header=[line.strip()]))
        elif not entries[-1].bullets:
            entries[-1].header.append(line.strip())  # header wrapped onto two lines
        else:
            entries[-1].bullets[-1] += " " + line.strip()  # bullet continuation
    return [e for e in entries if e.header or e.bullets]


def _parse_date(text: str, is_end: bool) -> tuple[int, int] | None:
    text = text.strip().lower()
    if re.fullmatch(_PRESENT, text):
        today = date.today()
        return today.year, today.month
    year_match = re.search(r"(19|20)\d{2}", text)
    if not year_match:
        return None
    month_match = re.match(r"([a-z]{3,4})", text)
    month = _MONTHS.get(month_match.group(1)[:4] if month_match and month_match.group(1)[:4] in _MONTHS
                        else (month_match.group(1)[:3] if month_match else ""), 12 if is_end else 1)
    return int(year_match.group(0)), month


@dataclass(frozen=True)
class DateSpan:
    text: str
    start: tuple[int, int] | None
    end: tuple[int, int] | None

    @property
    def year(self) -> int | None:
        point = self.end or self.start
        return point[0] if point else None

    @property
    def duration_months(self) -> int | None:
        if not (self.start and self.end):
            return None
        months = (self.end[0] - self.start[0]) * 12 + (self.end[1] - self.start[1])
        return max(months, 1)


def find_date_span(text: str) -> DateSpan | None:
    match = DATE_RANGE.search(text)
    if not match:
        return None
    if match.group(3):
        point = _parse_date(match.group(3), is_end=True)
        return DateSpan(match.group(0), point, point)
    return DateSpan(match.group(0), _parse_date(match.group(1), False), _parse_date(match.group(2), True))


def _strip_dates(text: str) -> str:
    text = re.sub(r"\(\s*\)|\[\s*\]", " ", DATE_RANGE.sub(" ", text))
    return " ".join(text.split()).strip(" ,|-–")


def company_tier(company: str | None) -> int | None:
    if not company:
        return None
    name = company.lower()
    for known, tier in sorted(KNOWN_COMPANY_TIERS.items(), key=lambda kv: -len(kv[0])):
        if re.search(r"(?<![a-z])" + re.escape(known) + r"(?![a-z])", name):
            return tier
    return None


def parse_projects(lines: list[str], skill_finder) -> list[dict]:
    """skill_finder(text) -> list of canonical skills, for tech_stack."""
    projects = []
    for entry in split_entries(lines):
        header = entry.header_text
        span = find_date_span(header)
        title_part, _, org_part = header.partition("|")
        title = _strip_dates(title_part) or None
        projects.append({
            "title": title,
            "organization": _strip_dates(org_part) or None,
            "description": entry.description,
            "year": span.year if span else None,
            "dates": span.text if span else None,
            "tech_stack": skill_finder(f"{header} {entry.description}"),
        })
    return [p for p in projects if p["title"] or p["description"]]


def _role_and_company(header: str, nlp) -> tuple[str | None, str | None]:
    """
    Company, in order of reliability:
      1. the text after a "|" separator ("Role | Company  dates");
      2. an explicit "at Company" phrase;
      3. the first spaCy NER ORG entity that is not a job title;
      4. a company from KNOWN_COMPANY_TIERS named in the header.
    The role is the header with the company and dates removed.
    """
    role_part, sep, company_part = header.partition("|")
    if sep:
        return _strip_dates(role_part) or None, _strip_dates(company_part) or None

    clean = _strip_dates(header)
    at_match = _AT_COMPANY.search(clean + ",")
    if at_match:
        company = at_match.group(1).strip()
        role = clean[: at_match.start()].strip(" ,-–") or None
        return role, company or None

    if nlp is not None:
        orgs = [ent.text for ent in nlp(clean).ents if ent.label_ == "ORG" and not _ROLE_WORDS.search(ent.text)]
        if orgs:
            role = " ".join(clean.replace(orgs[0], " ").split()).strip(" ,-–") or None
            return role, orgs[0]

    # 4. a company from the curated list, plus trailing capitalised words
    #    ("Infosys Limited")
    for known in sorted(KNOWN_COMPANY_TIERS, key=len, reverse=True):
        match = re.search(r"(?<![A-Za-z])" + re.escape(known) + r"(?:\s+[A-Z][\w.&]*)*", clean, re.IGNORECASE)
        if match:
            company = match.group(0).strip()
            role = " ".join(clean.replace(company, " ").split()).strip(" ,-–") or None
            return role, company
    return clean or None, None


def parse_internships(lines: list[str], nlp=None) -> list[dict]:
    """nlp: optional spaCy pipeline, used to find the company (ORG) when the header has no '|' or 'at'."""
    internships = []
    for entry in split_entries(lines):
        header = entry.header_text
        span = find_date_span(header)
        role, company = _role_and_company(header, nlp)
        internships.append({
            "role": role,
            "company": company,
            "tier": company_tier(company),
            "year": span.year if span else None,
            "dates": span.text if span else None,
            "duration_months": span.duration_months if span else None,
            "description": entry.description,
        })
    return [i for i in internships if i["role"] or i["company"]]


def parse_cp_handles(text: str) -> dict:
    """
    {"codeforces": handle, "codeforces_rating": int, "codechef_rating": int,
    "leetcode_rating": int, ...}; keys only for what was found.
    """
    found: dict = {}
    lower = text.lower()
    for rating_match in _RATING.finditer(text):
        rating = int(rating_match.group(1))
        if not 600 <= rating <= 4000:
            continue
        window_start, window_end = max(0, rating_match.start() - 60), rating_match.end() + 60
        window = lower[window_start:window_end]
        # nearest platform name to the rating
        best: tuple[int, str] | None = None
        for name in _PLATFORMS:
            for m in re.finditer(name, window):
                distance = abs((window_start + m.start()) - rating_match.start())
                if best is None or distance < best[0]:
                    best = (distance, name)
        if best is None:
            continue
        platform = _PLATFORMS[best[1]]
        key = f"{platform}_rating"
        found[key] = max(found.get(key, 0), rating)
        handle = _HANDLE.search(text[rating_match.end(): rating_match.end() + 80])
        if handle and platform not in found:
            found[platform] = handle.group(1)
    return found
