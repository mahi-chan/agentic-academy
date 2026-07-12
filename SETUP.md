# Agentic Academy — setup

Everything for a multi-course learning platform. Three ways to use it, fastest first.

```
D:\academy\
├─ SETUP.md                     ← you are here
├─ agent-course-website.html    ← the course as a single web page (zero setup)
├─ studio\                      ← Sanity backend: edit courses here
└─ academy-web\                 ← Next.js site: the real platform
```

---

## Option 1 — Just see the course (0 setup, 10 seconds)

Double-click `agent-course-website.html`. It opens in your browser with the full
course, code samples, videos, and progress tracking. Nothing to install.

---

## Option 2 — Run the real platform yourself

You need **Node.js 18+** (install the LTS from https://nodejs.org). Open a
terminal (PowerShell) in `D:\academy`.

### A. Start the backend (Sanity Studio)

```
cd studio
npm install
npx sanity login
npx sanity init --env
```

When `init` asks: choose **Create new project**, name the dataset **production**,
and if it asks about output path / overwriting files, keep the existing project
(it only needs to write your project id into a `.env` file).

Load the course content and open the Studio:

```
npm run import
npm run dev
```

The Studio opens at http://localhost:3333 — you can see and edit every course,
module, and lesson here.

### B. Start the frontend (the website)

Open a **second** terminal in `D:\academy`.

```
cd academy-web
npm install
copy .env.local.example .env.local
```

Open `academy-web\.env.local` and set `NEXT_PUBLIC_SANITY_PROJECT_ID` to the same
project id the Studio created (you can copy it from `studio\.env`, or find it at
https://www.sanity.io/manage).

Let the site read your Sanity project (run once, from the `studio` folder):

```
cd ..\studio
npx sanity cors add http://localhost:3000 --credentials
cd ..\academy-web
npm run dev
```

Open http://localhost:3000 — your live platform. Edit a course in the Studio and
the site updates.

The only step no tool can do for you is the Sanity sign-in (Option 2A, `sanity
login`) — a free account, about a minute.

---

## Option 3 — Let Google Antigravity do Option 2 for you

Antigravity is an agentic IDE — its agent runs the terminal and browser for you.

1. Install it from https://antigravity.google and sign in.
2. Open the `D:\academy` folder as your workspace.
3. Paste this to the agent:

> Set up and run this project. It has a `studio/` folder (a Sanity Studio) and an
> `academy-web/` folder (a Next.js 15 app). Do this: 1) In `studio/`: `npm install`,
> then walk me through `npx sanity login` and `npx sanity init --env` to create a
> free project with a dataset named `production`, and copy the resulting project id
> into `academy-web/.env.local` (from `academy-web/.env.local.example`). 2) In
> `studio/`: `npm run import` to load `course-seed.ndjson`. 3) Run
> `npx sanity cors add http://localhost:3000 --credentials`. 4) In `academy-web/`:
> `npm install`, then start the Studio (port 3333) and the site (port 3000) and
> open the site in the browser. Pause and ask me whenever you need me to sign in
> to Sanity.

It handles the installs, imports, and servers; you approve steps and sign in to
Sanity when asked.

---

## What each part is

- `studio/` — the content model + the seeded *Building Agentic AI Systems* course.
  Edit `schemaTypes.ts` to change the data shape; add courses through the Studio UI.
- `academy-web/` — App Router site (Next.js 15 + next-sanity Live Content API +
  Portable Text + Tailwind v4). Reads whatever is in your Sanity dataset.
- `agent-course-website.html` — a standalone copy of the flagship course for
  offline reading, no backend needed.

## Deploying later

Push `academy-web` to Vercel, set the same `NEXT_PUBLIC_SANITY_*` env vars there,
add your live URL to Sanity CORS, and run `npx sanity deploy` in `studio` to host
the editing UI. See `academy-web/README.md` and `studio/README.md` for details.
