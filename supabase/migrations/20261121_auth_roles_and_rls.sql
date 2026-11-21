-- =============================================================================
-- Week 4: Supabase Auth roles + Row Level Security
-- Run once in the Supabase SQL editor (Dashboard -> SQL Editor -> New query).
-- Safe to re-run: every object is created with OR REPLACE / IF EXISTS guards.
--
-- No tables or columns change. This adds:
--   1. a signup trigger: every new auth user becomes a CANDIDATE
--      (TPO / recruiter accounts are created by scripts/create_staff_user.py);
--   2. helper functions for policies;
--   3. read-only RLS policies for signed-in users;
--   4. removes table access from the anon (signed-out) key.
--
-- Access model: the frontend (supabase-js, signed in) may only READ, and only
-- what its role may see. Every write goes through FastAPI, which uses the
-- service_role key (bypasses RLS) and checks the caller's role itself.
-- =============================================================================


-- 1. Signup trigger -----------------------------------------------------------
-- Role is always 'candidate'. A role sent in signup metadata is ignored, so no
-- one can make themselves a TPO or recruiter. The college may be chosen at
-- signup (raw_user_meta_data.college_id) and is kept only if it exists.
create or replace function public.handle_new_auth_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
declare
    chosen_college uuid;
begin
    begin
        chosen_college := nullif(new.raw_user_meta_data ->> 'college_id', '')::uuid;
    exception when invalid_text_representation then
        chosen_college := null;
    end;
    if chosen_college is not null and not exists (select 1 from public.colleges where id = chosen_college) then
        chosen_college := null;
    end if;

    insert into public.users (id, email, role, college_id)
    values (new.id, new.email, 'candidate', chosen_college)
    on conflict (id) do nothing;

    insert into public.candidates (id, name)
    values (new.id, nullif(new.raw_user_meta_data ->> 'name', ''))
    on conflict (id) do nothing;

    return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
    after insert on auth.users
    for each row execute function public.handle_new_auth_user();


-- 2. Helper functions ---------------------------------------------------------
-- SECURITY DEFINER so policies can read public.users without recursing into
-- the users table's own RLS policy.
create or replace function public.app_role()
returns text language sql stable security definer set search_path = public as $$
    select role from public.users where id = auth.uid()
$$;

create or replace function public.app_college_id()
returns uuid language sql stable security definer set search_path = public as $$
    select college_id from public.users where id = auth.uid()
$$;

-- Is this candidate in the calling TPO's college?
create or replace function public.is_tpo_of(candidate uuid)
returns boolean language sql stable security definer set search_path = public as $$
    select public.app_role() = 'tpo'
       and exists (
           select 1 from public.users u
           where u.id = candidate and u.college_id = public.app_college_id()
       )
$$;

-- Has this candidate applied to a JD the calling recruiter owns?
create or replace function public.is_recruiter_of(candidate uuid)
returns boolean language sql stable security definer set search_path = public as $$
    select public.app_role() = 'recruiter'
       and exists (
           select 1 from public.applications a
           join public.job_descriptions j on j.id = a.jd_id
           where a.candidate_id = candidate and j.recruiter_id = auth.uid()
       )
$$;

revoke all on function public.app_role(), public.app_college_id(),
    public.is_tpo_of(uuid), public.is_recruiter_of(uuid) from public, anon;
grant execute on function public.app_role(), public.app_college_id(),
    public.is_tpo_of(uuid), public.is_recruiter_of(uuid) to authenticated;


-- 3. Read policies for signed-in users -----------------------------------------
-- users
drop policy if exists users_read on public.users;
create policy users_read on public.users for select to authenticated
    using (id = auth.uid() or public.is_tpo_of(id));

-- candidates
drop policy if exists candidates_read on public.candidates;
create policy candidates_read on public.candidates for select to authenticated
    using (id = auth.uid() or public.is_tpo_of(id) or public.is_recruiter_of(id));

-- readiness_scores
drop policy if exists readiness_read on public.readiness_scores;
create policy readiness_read on public.readiness_scores for select to authenticated
    using (candidate_id = auth.uid() or public.is_tpo_of(candidate_id) or public.is_recruiter_of(candidate_id));

-- applications
drop policy if exists applications_read on public.applications;
create policy applications_read on public.applications for select to authenticated
    using (
        candidate_id = auth.uid()
        or public.is_tpo_of(candidate_id)
        or exists (select 1 from public.job_descriptions j where j.id = jd_id and j.recruiter_id = auth.uid())
    );

-- job_descriptions: active JDs are visible to every signed-in user (JD feed);
-- drafts/closed JDs only to their recruiter and to TPOs of their college.
drop policy if exists jds_read on public.job_descriptions;
create policy jds_read on public.job_descriptions for select to authenticated
    using (
        status = 'active'
        or recruiter_id = auth.uid()
        or (public.app_role() = 'tpo' and college_id = public.app_college_id())
    );

-- colleges and companies are reference data
drop policy if exists colleges_read on public.colleges;
create policy colleges_read on public.colleges for select to authenticated using (true);
drop policy if exists companies_read on public.companies;
create policy companies_read on public.companies for select to authenticated using (true);

-- candidate_embeddings: no policy on purpose. Only the backend reads it.


-- 4. Signed-out (anon) key: no table access --------------------------------------
-- RLS already hid every row (no anon policies); this also removes the grants.
revoke select on all tables in schema public from anon;
alter default privileges in schema public revoke select on tables from anon;
