# Agentic Academy — Next.js frontend

A Next.js 15 (App Router) platform that renders courses from your Sanity Studio.
Add or edit courses in the Studio and the site updates itself.

## Stack (current best practices)

- Next.js 15, App Router, React Server Components
- next-sanity v12 with the Live Content API (`defineLive` -> `sanityFetch` + `SanityLive`)
- Typed GROQ via `defineQuery` (works with `sanity typegen`)
- Portable Text rendering with a custom code-block serializer
- Tailwind CSS v4
- `stega: false` on metadata/static-param fetches (no invisible chars in `<head>`)
- Tag-based on-demand revalidation webhook at `/api/revalidate`

## Layout

This app lives beside the Studio in one repo:

```
academy/
├── studio/        # the Sanity Studio (schemaTypes.ts, sanity.config.ts, ...)
└── academy-web/   # this app
```

## Setup

1. `npm install`
2. `cp .env.local.example .env.local` (Windows: `copy .env.local.example .env.local`)
   and set `NEXT_PUBLIC_SANITY_PROJECT_ID` to the same project id your Studio uses
   (find it at https://www.sanity.io/manage).
3. Make sure the course content is in that dataset. From `../studio`: `npm run import`.
4. Allow the app to read the project (run once from `../studio`):
   `npx sanity cors add http://localhost:3000 --credentials`
5. `npm run dev` and open http://localhost:3000

## Pages

- `/` — course catalog
- `/courses/[slug]` — course overview: modules, lessons, and the build milestone per module
- `/courses/[slug]/[lesson]` — a lesson: objectives, Portable Text body with code samples, resources, and a "mark complete" toggle

## Type safety (optional but recommended)

From `../studio` run `sanity schema extract`, copy `schema.json` into this app,
then `npm run typegen`. Your `defineQuery` results become fully typed — replace the
`as any` casts in the pages with the generated types.

## Notes

- `SANITY_API_READ_TOKEN` is only needed for draft previews / Visual Editing; the
  public site reads published content without it.
- For production, set the same env vars on your host (e.g. Vercel), add your live
  URL to CORS origins, and set `NEXT_PUBLIC_SANITY_STUDIO_URL`.
