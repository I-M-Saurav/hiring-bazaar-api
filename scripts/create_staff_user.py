"""
Creates (or promotes) a TPO or recruiter account. Self-signup only ever
creates candidates (see supabase/migrations/20261121_auth_roles_and_rls.sql),
so staff accounts are made here, by an admin, with the service_role key.

The person is INVITED by email: Supabase sends them a link to set their own
password, so no password is handled by this script. If an account with the
email already exists, it is promoted instead of invited.

Usage (from hiring-bazaar-api with the venv active):
  python scripts/create_staff_user.py --email tpo@iitr.ac.in --role tpo --college "IIT Roorkee"
  python scripts/create_staff_user.py --email hr@acme.com --role recruiter --company "Acme" --company-tier 2

--college / --company are looked up by exact name and created if missing.
Optional: --redirect-to https://your-frontend/auth/callback for the invite link.

Note: Supabase's built-in email service is rate-limited (a few emails per
hour). For more invites, configure custom SMTP in the Supabase dashboard.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.core.supabase_client import get_supabase_client


def find_or_create(client, table: str, name: str, extra: dict) -> str:
    rows = client.table(table).select("id").eq("name", name).limit(1).execute().data
    if rows:
        return rows[0]["id"]
    created = client.table(table).insert({"name": name, **extra}).execute().data
    print(f"Created {table[:-1] if table != 'companies' else 'company'} '{name}'")
    return created[0]["id"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or promote a TPO / recruiter account.")
    parser.add_argument("--email", required=True)
    parser.add_argument("--role", required=True, choices=["tpo", "recruiter"])
    parser.add_argument("--college", help="College name (required for --role tpo)")
    parser.add_argument("--college-tier", type=int, choices=[1, 2, 3])
    parser.add_argument("--company", help="Company name (required for --role recruiter)")
    parser.add_argument("--company-tier", type=int, choices=[1, 2, 3], help="1 FAANG, 2 product, 3 service")
    parser.add_argument("--redirect-to", help="URL the invite link returns to")
    args = parser.parse_args()

    if args.role == "tpo" and not args.college:
        parser.error("--college is required for a TPO")
    if args.role == "recruiter" and not args.company:
        parser.error("--company is required for a recruiter")

    client = get_supabase_client()
    email = args.email.strip().lower()

    existing = client.table("users").select("id").eq("email", email).limit(1).execute().data
    if existing:
        user_id = existing[0]["id"]
        print(f"Account exists ({user_id}); promoting it.")
    else:
        options = {"redirect_to": args.redirect_to} if args.redirect_to else {}
        user_id = client.auth.admin.invite_user_by_email(email, options).user.id
        print(f"Invited {email}; Supabase has emailed them a link to set their password.")

    update: dict = {"role": args.role, "college_id": None, "company_id": None}
    if args.college:
        update["college_id"] = find_or_create(
            client, "colleges", args.college, {"tier": args.college_tier} if args.college_tier else {}
        )
    if args.company:
        update["company_id"] = find_or_create(
            client, "companies", args.company, {"tier": args.company_tier} if args.company_tier else {}
        )

    # The signup trigger created the users row as 'candidate' plus an empty
    # candidates profile; staff accounts get the right role and no profile.
    client.table("users").upsert({"id": user_id, "email": email, **update}, on_conflict="id").execute()
    try:
        client.table("candidates").delete().eq("id", user_id).execute()
    except Exception as exc:  # e.g. an existing candidate with applications (foreign keys)
        print(f"Warning: kept the old candidate profile ({exc}). The role change still applies.")
    print(f"{email} is now a {args.role}"
          + (f" for college {update['college_id']}" if update["college_id"] else "")
          + (f" at company {update['company_id']}" if update["company_id"] else "") + ".")


if __name__ == "__main__":
    main()
