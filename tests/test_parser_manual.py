import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.services.resume_parser import ResumeParser

if __name__ == "__main__":
    pdf_path = "tests/sample_resumes/23116088_Placement_sde_2026-09-20_15_42_13.pdf"

    parser = ResumeParser()
    result = parser.parse(pdf_path)

    print("=" * 50)
    print("FULL PARSED PROFILE:")
    print("=" * 50)
    print(f"  Name:              {result['name']}")
    print(f"  Email:             {result['email']}")
    print(f"  Phone:             {result['phone']}")
    print(f"  CGPA:              {result['cgpa']}")
    print(f"  Graduation Year:   {result['graduation_year']}")
    print(f"  Page Count:        {result['page_count']}")
    print(f"  Skills ({len(result['skills'])} found):")
    for skill in result["skills"]:
        print(f"    - {skill}")
    print("=" * 50)