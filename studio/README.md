# Agentic Academy — Sanity Studio (legacy)

> **No longer used by the site.** Since December 2026 all content lives as files in
> `academy-web/content/` (see `../CONTENT_GUIDE.md`). This Studio and its seed are kept
> for reference only; editing here does not change the website.

The content backend for the platform. Editors create and edit courses here; the
Next.js site in `../academy-web` renders whatever lives in this dataset.

Comes seeded with a real course — *Building Agentic AI Systems* — structured so
its capstone (Repo Copilot, a multi-agent codebase assistant) is built up one
milestone per module. The modeling rationale is in `CONTENT_MODEL.md`.

## Files

| File | What it is |
|------|------------|
| `schemaTypes.ts` | The content model: `course`, `module`, `lesson`, `resource`, `project`, `projectMilestone`, taxonomy (`topic`, `skill`, `technology`), `person`. |
| `structure.ts` | Studio desk structure. |
| `queries.ts` | Ready-to-run GROQ queries (paste into the Vision tool). |
| `course-seed.ndjson` | The full seeded course, importable in one command. |
| `sanity.config.ts` / `sanity.cli.ts` | Studio + CLI config. |

## Setup

1. `npm install`
2. Create/link a free Sanity project and write a `.env`:
   `npx sanity login` then `npx sanity init --env` (choose "create new project", dataset `production`).
   Or copy `.env.example` to `.env` and paste your project id from https://www.sanity.io/manage.
3. Import the course: `npm run import`
4. Run the Studio: `npm run dev` → http://localhost:3333

## Using it

Open **Courses → Building Agentic AI Systems**. The `Curriculum` tab lists the
eight modules in order; each module links its lessons and its build milestone.
Because resources (videos, docs) are their own documents, editing one link
updates every lesson that uses it.
