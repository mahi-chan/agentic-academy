# Agentic Academy

Full AI and data science courses you learn by building a real project, one milestone per
module, plus a **Daily digest** of tech news, a repo of the day and productivity tools with
setup steps, and a **Workflows and tools** catalog of every recommended repo and tool. Every
night at 11:07 PM (Dhaka time) a GitHub Action publishes the next queued course and a new
digest through a pull request, with no API key needed.

![Next.js](https://img.shields.io/badge/Next.js-15-black?logo=next.js)
![Tailwind](https://img.shields.io/badge/Tailwind_CSS-v4-38BDF8?logo=tailwindcss)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript)
![License](https://img.shields.io/badge/License-MIT-green)

## Features

- **Full courses:** modules, lessons with objectives, code, exercises with hints and
  solutions, quizzes, build milestones and a capstone project
- **Daily digest:** latest tech updates with sources, GitHub workflows and skills, repo of
  the day and tools to set up, each as a card that opens its catalog page
- **Workflows and tools catalog:** every pick has its own page with why it helps, setup and
  usage; the catalog filters by AI, Agentic AI, Data science and CSE
- **Content as files:** every course and digest is a file in the repo, so each day is one
  reviewable, revertible pull request
- **Static site:** `next build` exports plain HTML to `academy-web/out`; host it anywhere
- Light and dark mode, reading progress, local "mark complete" per lesson

## Project structure

```
agentic-academy/
├── academy-web/                 # Next.js 15 static site
│   ├── content/
│   │   ├── courses/<slug>/      # course.json + lessons/*.md
│   │   ├── queue/<slug>/        # courses waiting for their night
│   │   ├── workflows/<slug>.md  # one catalog entry per repo or tool
│   │   └── digest/YYYY-MM-DD.md # one digest per day
│   ├── scripts/validate.mjs     # content validator (npm run validate)
│   ├── scripts/nightly.mjs      # nightly publish: queued course + digest (no LLM)
│   └── src/                     # pages, components, content loader
├── .github/workflows/           # Content check on every PR; Nightly publish at 11:07 PM Dhaka
├── CONTENT_GUIDE.md             # file formats and quality bar (read this first)
├── DEPLOY.md                    # hosting notes
└── studio/                      # legacy Sanity Studio (no longer used by the site)
```

## Run it locally

```bash
cd academy-web
npm ci
npm run dev          # http://localhost:3000
npm run check        # validate content + production build
```

No environment variables are needed.

## Adding content

Read [CONTENT_GUIDE.md](CONTENT_GUIDE.md). In short: add a folder under
`academy-web/content/courses/` or a file under `academy-web/content/digest/`, run
`npm run validate`, and open a pull request. The **Content check** workflow must pass
before merging.

## Tech stack

| Layer | Technology |
|---|---|
| Framework | Next.js 15 (App Router, static export) |
| Styling | Tailwind CSS v4 |
| Content | Markdown + JSON in the repo (gray-matter, react-markdown, remark-gfm) |
| Language | TypeScript |

## License

MIT
