# Content guide

Everything the site shows comes from files in `academy-web/content/`. There is no CMS
step: add or edit files, open a pull request, and the site rebuilds from the repo.

Two things keep the site growing every night:

- **Courses are written ahead of time** (by Claude or a person) into `content/queue/`,
  each planned for one night. The site does not show queued courses.
- **The nightly publish** (`.github/workflows/nightly-publish.yml`, 11:07 PM Asia/Dhaka)
  is a script with no LLM and no API key. It moves that night's course from the queue to
  `content/courses/`, writes the daily digest from public news feeds and the GitHub
  search API, adds the day's GitHub picks to the workflow catalog, validates and builds
  the site, and merges the result through a pull request. See "Nightly publish" below.

This guide is the contract for both. Anyone adding content by hand follows the same rules.

```
academy-web/content/
├── courses/
│   └── <course-slug>/
│       ├── course.json            # course, modules, milestones, capstone
│       └── lessons/
│           └── <lesson-slug>.md   # one file per lesson (frontmatter + markdown)
├── queue/
│   └── <course-slug>/             # same layout as courses/, waiting for its night
├── workflows/
│   └── <slug>.md                  # one catalog entry: a GitHub repo or a tool
└── digest/
    └── YYYY-MM-DD.md              # one file per day (frontmatter + optional markdown)
```

Pages built from these files:

| URL | Source |
|---|---|
| `/` | newest digest, its GitHub picks as cards, 6 newest courses |
| `/courses/` | every course, newest `publishedOn` first |
| `/courses/<course-slug>/` | `course.json` |
| `/courses/<course-slug>/<lesson-slug>/` | `lessons/<lesson-slug>.md` |
| `/digest/` | every digest, newest first |
| `/digest/YYYY-MM-DD/` | `digest/YYYY-MM-DD.md`, with its picks as cards |
| `/workflows/` | the workflow catalog: every entry as a card, newest first, filterable by area |
| `/workflows/<slug>/` | `workflows/<slug>.md`: why it helps, setup and usage |

## Dates and naming

- **All dates are Asia/Dhaka dates** (UTC+6), written `YYYY-MM-DD`. A run that starts at
  11:07 PM Dhaka on 14 December uses `2026-12-14`, even though it is still the 14th
  in UTC too; a manual run after midnight Dhaka uses the new Dhaka date (a late scheduled run keeps the night it was scheduled for; see "Nightly publish").
- The validator rejects dates later than today in Dhaka, except for queued courses,
  whose `publishedOn` is the night they are planned for.
- Slugs (course folders, module slugs, lesson file names) are `lowercase-kebab-case`,
  ASCII only, unique within their course. A course slug is never reused.

## Course: `courses/<slug>/course.json`

```json
{
  "slug": "practical-time-series-forecasting",
  "title": "Practical Time Series Forecasting",
  "tagline": "One sentence: what you can do at the end.",
  "level": "intermediate",
  "track": "data-science",
  "language": "English",
  "publishedOn": "2026-12-14",
  "estimatedHours": 30,
  "primaryTopic": "Forecasting",
  "topics": ["Time series", "Feature engineering"],
  "skills": ["Backtesting forecasts"],
  "technologies": [
    {"title": "Python", "category": "language", "url": "https://www.python.org"}
  ],
  "authors": [{"name": "Agentic Academy", "role": "Instructor"}],
  "learningObjectives": ["...", "...", "..."],
  "prerequisites": ["..."],
  "description": "Markdown. Two or three short paragraphs: who it is for, what you build.",
  "resources": [
    {"title": "...", "url": "https://...", "type": "documentation", "source": "...", "note": "Why it is worth the time."}
  ],
  "capstone": {
    "title": "...",
    "tagline": "...",
    "problemStatement": "The real problem the capstone solves.",
    "overview": "Markdown (optional).",
    "successCriteria": ["...", "...", "..."],
    "finalDeliverable": "Markdown (optional)."
  },
  "project": {
    "title": "Store-sales forecaster",
    "summary": "The one thing the learner builds across the whole course, in two sentences.",
    "whatYouBuild": ["One line per part of the finished project", "...", "..."],
    "setup": "Markdown: folder layout, the install command, where the data comes from.",
    "finalResult": "What the learner has at the end; the capstone finishes it."
  },
  "modules": [
    {
      "slug": "foundations",
      "title": "Foundations of forecasting",
      "summary": "One sentence.",
      "objectives": ["...", "..."],
      "estimatedMinutes": 240,
      "lessons": ["what-makes-a-series-forecastable", "your-first-baseline"],
      "milestone": {
        "title": "M1 · Baseline forecaster",
        "goal": "What the learner builds after this module.",
        "deliverable": "The concrete artifact.",
        "acceptanceCriteria": ["...", "..."],
        "estimatedMinutes": 120,
        "buildNotes": "Markdown (optional).",
        "tasks": ["Step the learner does, in order", "..."],
        "starterCode": "Markdown with a fenced code block: the file to start from, with TODOs.",
        "expectedOutput": "Markdown: what a working result prints or shows. Describe the shape, never invent exact numbers.",
        "solution": "Markdown with a fenced code block: a checkpoint solution. The site shows it folded."
      }
    }
  ]
}
```

Allowed values:

- `level`: `beginner`, `intermediate`, `advanced`
- `track`: `ai`, `data-science`, `ml-engineering`, `agents`, `mlops`, `other`
- `technologies[].category`: `language`, `framework`, `library`, `platform`, `tool`
- `resources[].type`: `video`, `documentation`, `article`, `course`, `repository`, `paper`, `tool`, `dataset`

Module order and lesson order are the array order. Do not number module titles
("1. Foundations"); the site numbers them. The `lessons` array lists lesson slugs, and
each one must have a matching `lessons/<slug>.md` file. Every lesson file must be listed.

## Lesson: `courses/<slug>/lessons/<lesson-slug>.md`

````markdown
---
title: "Your first baseline forecast"
type: handsOn            # concept | handsOn | assessment
estimatedMinutes: 40
objectives:
  - "Fit a seasonal-naive baseline"
  - "Score it with a time-based split"
resources:
  - title: "statsmodels time series docs"
    url: "https://www.statsmodels.org/stable/tsa.html"
    type: documentation
    source: "statsmodels"
    note: "Reference for every model used here."
exercises:
  - title: "Beat the baseline"
    prompt: |
      Add a 7-day moving average model and compare its MAE with the
      seasonal-naive baseline on the same split.
    hint: "Use `rolling(7).mean()` and shift it by one day."
    solution: |
      ```python
      pred = y.rolling(7).mean().shift(1)
      ```
videos:
  - youtubeId: "T-D1OfcDW1M"   # the 11 characters after watch?v=
    title: "What is Retrieval-Augmented Generation (RAG)?"   # exactly as oEmbed returns it
    channel: "IBM Technology"                                 # oEmbed author_name
    minutes: 18            # optional; only if you saw the length
    note: "Optional: which part to watch and why."
quiz:
  - question: "Why must a time series split never shuffle rows?"
    options:
      - "Shuffling is slow"
      - "Future rows would leak into training"
      - "Pandas does not allow it"
    answer: 1            # 0-based index of the right option
    explanation: "Training on the future makes the test score look better than reality."
---

Short intro paragraph: why this lesson matters.

## Section heading

Explanation in plain language, then code.

```python title="baseline.py"
import pandas as pd
```

### Key takeaways

- ...
````

Body rules:

- Plain markdown with GitHub extras (tables, task lists, strikethrough). Raw HTML is
  not rendered.
- Start sections at `##`; use `###` for small labels like "Key takeaways". Never use a
  top-level `#`; the page already shows the title.
- Code fences carry a language (`python`, `bash`, `sql`, `json`, `typescript`, `text`).
  An optional `title="file.py"` after the language shows as the file name.
- Use YAML `|` blocks for multi-line exercise prompts, hints and solutions.
- Wrap any YAML string containing `: `, `#`, quotes or a leading special character in
  double quotes.

## Quality bar for a full course

Courses with `publishedOn` on or after `2026-12-14` must meet this, and the validator
enforces it. Think Coursera or Udemy: a learner should finish with real skills and a
portfolio project.

- **Topic:** mostly AI and data science (ML, deep learning, LLMs, agents, RAG, NLP,
  computer vision, MLOps, statistics, data engineering for ML, analytics). Check
  `content/courses/` first and never repeat a course; prefer a topic the catalog lacks.
- **Size:** at least 5 modules, at least 2 lessons per module, at least 12 lessons in
  total; 20 to 45 estimated hours is typical.
- **Every module:** a summary, objectives, and a project `milestone` with at least 2
  acceptance criteria (see the build-along project rules below).
- **Every lesson:** at least 2 objectives and at least 600 words of real teaching
  (explanations, worked examples, pitfalls), not an outline.
- **Hands-on lessons:** at least one complete, runnable code block using current
  library APIs. Pin nothing that does not exist.
- **Practice:** at least 1 exercise and at least 3 quiz questions per module, each quiz
  question with an `explanation`.
- **Build-along project (every course):** a `project` in course.json, and a
  `milestone` in every module with at least 2 `tasks`, `starterCode`, `expectedOutput`
  and a `solution`. Each milestone adds to the same project, in the same files, so the
  learner builds it step by step. The capstone finishes that project, not a new one.
  Starter code and solutions must be runnable and use the same file and function names
  as the lessons.
- **Video tutorials (every course):** each lesson may list up to 2 `videos`, and every
  module needs at least one lesson with a video (the validator warns for each lesson
  without one). Use public YouTube tutorials from reputable sources (official channels,
  university courses, well-known teachers) that teach what the lesson teaches.
  **Never invent or guess a video id.** Check each id on the day you add it with
  `https://www.youtube.com/oembed?url=https://www.youtube.com/watch?v=<id>&format=json`:
  it must return a title and author, and copy `title` and `channel` from that answer. A
  video that does not answer, is private or does not allow embedding is left out. If no
  fitting video exists for a lesson, leave it without one rather than guess.
- **Capstone:** a problem statement and at least 3 success criteria.
- **Resources:** at least 3 course-level resources from official docs, papers or
  well-known courses, every link `https`. Only link pages you have actually opened.
- **Freshness:** use current model names, library versions and APIs. If something has
  changed recently, say so in the lesson.

## Course queue: `queue/<slug>/`

A queued course has exactly the layout and rules of a published course (`course.json`
plus `lessons/`), and the validator checks it against the full quality bar now, so the
night it goes live cannot fail on it.

- Set `publishedOn` to the Dhaka night it should go live. Each night has at most one
  queued course (the validator checks).
- The nightly publish takes the queued course with the **earliest** `publishedOn`,
  re-dates it to that night and moves the folder to `courses/`. A missed night therefore
  just shifts the queue by a day; nothing is lost.
- When the queue is empty, the night goes out with the digest only, and the run log says
  so. Keep at least a few days queued.
- Never queue a slug or title that is already published.

## Workflow catalog: `workflows/<slug>.md`

Every GitHub repo, skill collection and tool the digest recommends is one catalog entry
with its own page. The digest only lists the slugs, so the digest page stays a quick
list of cards and the full explanation lives one click away.

````markdown
---
name: "owner/repo"              # or a tool's name
kind: repo                      # repo | tool
url: "https://github.com/owner/repo"   # a repo must be https://github.com/owner/repo
area: "Agentic AI"              # AI | Agentic AI | Data science | CSE
addedOn: "2026-12-16"           # the date of the digest that first features it
category: "Terminal"            # tools only: Git, Terminal, Python, Data, Productivity, ...
pricing: "Free, open source (MIT)"   # tools only, optional
description: "One or two sentences: what it is. The card shows about three lines."
tags: ["mcp", "agents"]
whyUseful: |
  Markdown. Who should use it and what it saves them.
setup: |
  Exact install steps from its README or official docs, in code blocks.
usage: |
  A short real example, or the two or three things to do on day one.
---

Optional extra markdown shown at the end of the page.
````

- The file name is the slug: lowercase-kebab-case, usually the repo name
  (`github-mcp-server.md`); use `owner-repo` when the name is taken.
- One entry per repository or tool: the validator rejects two entries with the same `url`.
- `area` drives the catalog filter. AI: models, inference, training, vision, NLP.
  Agentic AI: agent skills, MCP servers, coding-agent workflows, agent frameworks.
  Data science: analysis, dataframes, visualisation, data engineering, notebooks.
  CSE: algorithms, systems, databases, developer tooling, terminal tools.

## Daily digest: `digest/YYYY-MM-DD.md`

````markdown
---
date: 2026-12-16
title: "Short headline for the day"
summary: "Two sentences: the biggest stories and why they matter."
news:
  - title: "What happened, in plain words"
    summary: "2 to 3 sentences. Say what the source says, nothing more."
    category: "AI"            # AI | Data science | Developer tools | Open source | Cloud & infra | Security | Hardware | Research | Industry
    source: "Publisher name"
    url: "https://..."
githubPicks:                    # GitHub workflows and skills: 5 to 8 catalog slugs (kind: repo)
  - github-mcp-server
  - polars
repoOfTheDay: superpowers       # one catalog slug (kind: repo)
tools:                          # at least 2 catalog slugs (kind: tool)
  - lazygit
  - zoxide
workflow:                       # optional, a short how-to shown on the digest page
  title: "A workflow worth copying"
  summary: "One sentence."
  steps: |
    1. ...
    2. ...
  links:
    - title: "Guide"
      url: "https://..."
---

Optional extra markdown, for example a link to tonight's new course.
````

Digest rules:

- **News:** at least 5 items, ideally 8 to 12, covering all of tech: AI and models,
  data science, developer tools, open source, cloud, security, hardware and research.
  Every item links its original source, published within the last 48 hours. State only
  what the source says, and never invent numbers or quotes. The nightly script takes the
  title and the feed's own short description, and fills up with the most discussed
  Hacker News stories of the day.
- **GitHub workflows and skills (`githubPicks`):** 5 to 8 repositories a day, required
  from 2026-12-15, spread across the four areas. Each slug must have a catalog entry
  with `kind: repo`. A repository is never featured twice, as a pick or as repo of the
  day (the validator checks).
- **Repo of the day:** one catalog repo worth starring, never repeated.
- **Tools:** at least 2 catalog entries with `kind: tool`. Featuring a tool again is
  allowed but flagged.
- Every catalog entry a digest adds should have `addedOn` equal to that digest's date.
- Leave out anything you could not verify.

## Validate and build

From `academy-web/`:

```bash
npm ci               # install exactly what package-lock.json lists
npm run validate     # checks every course, queued course, digest and catalog entry
npm run build        # static export to academy-web/out
npm run check        # both of the above, plus a check that every page was exported
npm run nightly      # the nightly script (writes files; DRY_RUN=1 only prints)
```

`npm run validate` prints `error` lines with the file and the problem and exits 1 on any
error. Fix every error. Warnings are worth fixing but do not block.

## Nightly publish

`.github/workflows/nightly-publish.yml` runs at 11:07 PM Asia/Dhaka (17:07 UTC), with
two backup times (12:37 AM and 3:07 AM Dhaka), and whenever someone presses **Run
workflow** on the Actions tab, optionally with a Dhaka date. GitHub can start scheduled
runs hours late, so a scheduled run publishes the Dhaka date of 12 hours before it
started: a run that starts at 4 AM still publishes the night before. Scheduled runs
always publish; only a manual run with **Publish** unticked is a test run. It uses only the
repository's built-in `GITHUB_TOKEN`: no API key and no LLM.

1. If `digest/<date>.md` already exists, it stops and changes nothing.
2. `scripts/nightly.mjs` moves the next queued course live (see "Course queue") and
   writes the digest: news from public RSS feeds and Hacker News, 7 GitHub picks (2
   Agentic AI, 2 AI, 2 Data science, 1 CSE) from the GitHub search API among
   well-starred, recently active repositories the catalog does not have yet, a repo of
   the day (a new, already popular AI or agent repository) and 2 tools. Setup and usage
   come from each README's install and usage sections. Each pick becomes a catalog entry.
3. It runs `npm run validate`, `npm run build` and the page-export check.
4. **Only if all three pass,** it commits to `content/<date>`, opens a pull request into
   `master` titled `Daily content <date>: <course title>` and squash-merges it, so each
   night is one commit on `master` that Vercel deploys. If pull requests from Actions are
   turned off in the repo settings, it pushes that one commit to `master` directly.
5. **If a check fails,** nothing reaches `master`: it opens the pull request titled
   `[check failed] ...` and leaves it open, and GitHub emails the repo owner that the run
   failed. Fix the files on that branch, let the Content check pass, then merge it.

Pull requests opened by the workflow don't start the separate **Content check**, which
is why the nightly run does the same checks itself before merging.

## Writing courses for the queue

1. Start from the latest `master` on a new branch, for example `queue/<course-slug>`.
2. Read `content/courses/` and `content/queue/` so the new course does not repeat one.
3. Write the course folder under `content/queue/` following this guide, with
   `publishedOn` set to the first free night after the last queued course.
4. Run `npm run check` until it passes with no errors.
5. Open a pull request into `master` titled `Queue: <course title> (<date>)`, wait for
   the Content check to pass, and squash-merge it. Never merge a failing pull request,
   and never weaken the validator to get a pass.

To undo a bad night: revert that night's commit on `master` (`git revert <sha>`) in a
new pull request.
