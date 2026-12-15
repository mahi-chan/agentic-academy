# Content guide

Everything the site shows comes from files in `academy-web/content/`. There is no CMS
step: add or edit files, open a pull request, and the site rebuilds from the repo.

This guide is the contract for the **nightly run** that adds one full course and one
daily digest every night. A human adding content follows the same rules.

```
academy-web/content/
├── courses/
│   └── <course-slug>/
│       ├── course.json            # course, modules, milestones, capstone
│       └── lessons/
│           └── <lesson-slug>.md   # one file per lesson (frontmatter + markdown)
└── digest/
    └── YYYY-MM-DD.md              # one file per day (frontmatter + optional markdown)
```

Pages built from these files:

| URL | Source |
|---|---|
| `/` | newest digest + 6 newest courses |
| `/courses/` | every course, newest `publishedOn` first |
| `/courses/<course-slug>/` | `course.json` |
| `/courses/<course-slug>/<lesson-slug>/` | `lessons/<lesson-slug>.md` |
| `/digest/` | every digest, newest first |
| `/digest/YYYY-MM-DD/` | `digest/YYYY-MM-DD.md` |

## Dates and naming

- **All dates are Asia/Dhaka dates** (UTC+6), written `YYYY-MM-DD`. A run that starts at
  11:07 PM Dhaka on 14 December uses `2026-12-14`, even though it is still the 14th
  in UTC too; a run after midnight Dhaka uses the new Dhaka date.
- The validator rejects dates later than today in Dhaka.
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

## Daily digest: `digest/YYYY-MM-DD.md`

````markdown
---
date: 2026-12-14
title: "Short headline for the day"
summary: "Two sentences: the biggest stories and why they matter."
news:
  - title: "What happened, in plain words"
    summary: "2 to 3 sentences in your own words. Say what the source says, nothing more."
    category: "AI"            # AI | Data science | Developer tools | Open source | Cloud & infra | Security | Hardware | Research | Industry
    source: "Publisher name"
    url: "https://..."
githubPicks:                    # GitHub workflows and skills: 5 to 8 repos, shown first on the page
  - name: "owner/repo"
    url: "https://github.com/owner/repo"
    area: "Agentic AI"          # AI | Agentic AI | Data science | CSE
    description: "One sentence: what it is."
    whyUseful: |
      Markdown. Who should use it and what it saves them.
    setup: |
      Exact install steps from its README, in code blocks.
    usage: |
      A short real example or the two or three things to do on day one.
    tags: ["skills", "mcp"]     # optional
repoOfTheDay:
  name: "owner/repo"
  url: "https://github.com/owner/repo"
  description: "One sentence."
  whyItMatters: |
    Markdown. Who should use it and what it saves them.
  setup: |
    ```bash
    git clone https://github.com/owner/repo
    ```
  usage: |
    Markdown with a short real example.
  tags: ["skills", "agents"]
tools:
  - name: "Tool name"
    url: "https://official-site"
    category: "Terminal"        # e.g. Terminal, Editor, AI coding, Notes, Automation, Data
    pricing: "Free"             # optional
    whatItDoes: "One or two sentences."
    setup: |
      Numbered steps with exact install commands for Windows, macOS and Linux where they differ.
    usage: |
      The two or three things to do with it on day one.
workflow:                       # optional
  title: "A workflow worth copying"
  summary: "One sentence."
  steps: |
    1. ...
    2. ...
  links:
    - title: "Guide"
      url: "https://..."
---

Optional extra markdown (a short note, a tip of the day).
````

Digest rules:

- **News:** at least 5 items, ideally 8 to 12, covering all of tech: AI and models,
  data science, developer tools, open source, cloud, security, hardware and research.
  Every item links its original source (the company blog, paper, release notes or a
  reputable outlet), published within the last 48 hours. Write summaries in your own
  words, state only what the source says, and never invent numbers or quotes.
- **GitHub workflows and skills (`githubPicks`):** 5 to 8 public GitHub repositories
  every day, required from 2026-12-15. Spread them across the four areas: AI (models,
  inference, training), Agentic AI (agent skills, MCP servers, Claude Code or Cursor
  workflows, agent frameworks), Data science, and CSE (algorithms, systems, developer
  tooling). Open each repo page on the day and take setup and usage from its README or
  official docs; run the example if you can. Never repeat a repo from any earlier
  digest's `githubPicks` or `repoOfTheDay` (the validator checks). The page shows this
  section first, before the news.
- **Repo of the day:** a public repository worth starring, often a collection of
  agent skills, prompts, MCP servers, workflows or a tool. Never repeat one (the
  validator checks). Give real setup and usage steps taken from its README.
- **Tools:** at least 2 productivity or workflow tools with install steps and day-one
  usage. Repeating a tool is allowed but flagged.
- Leave out anything you could not verify.

## Validate and build

From `academy-web/`:

```bash
npm ci               # install exactly what package-lock.json lists
npm run validate     # checks every course and digest against this guide
npm run build        # static export to academy-web/out
npm run check        # both of the above
```

`npm run validate` prints `error` lines with the file and the problem and exits 1 on any
error. Fix every error. Warnings are worth fixing but do not block.

## Nightly run checklist

The nightly run starts at 11:07 PM Asia/Dhaka. It never installs packages itself: the
**Content check** GitHub Actions workflow (`.github/workflows/content-check.yml`) runs
`npm ci`, `npm run validate`, `npm run build` and a page-export check on every pull
request into `master`.

1. Start from the latest `master`. Create the branch `content/YYYY-MM-DD`.
2. Read `content/courses/` and `content/digest/` so the new course, the GitHub picks and
   the repo of the day do not repeat earlier ones.
3. Write the new course folder and `digest/YYYY-MM-DD.md` following this guide.
4. Commit with the message `content: YYYY-MM-DD course "<title>" + daily digest`.
5. Open a pull request into `master` titled `Daily content YYYY-MM-DD: <course title>`,
   listing the course, its module titles and the digest headline.
6. **Wait for the Content check to pass.** If it passes, merge the pull request
   (squash) so each day is one commit on `master` that can be reverted on its own.
7. **If the check fails,** read the log, push a fix to the same branch and wait again.
   If it still fails, leave the pull request open and unmerged and report what failed.
   Never merge a failing pull request, and never weaken the validator to get a pass.

To undo a bad day: revert that day's commit on `master` (`git revert <sha>`) in a new
pull request.
