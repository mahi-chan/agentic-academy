# Agentic Academy

A multi-course learning platform where every course is learned by building a real project, one milestone per module. Built with Next.js 15, Sanity CMS, and Tailwind CSS v4.

![Next.js](https://img.shields.io/badge/Next.js-15-black?logo=next.js)
![Sanity](https://img.shields.io/badge/Sanity-v3-F03E2F?logo=sanity)
![Tailwind](https://img.shields.io/badge/Tailwind_CSS-v4-38BDF8?logo=tailwindcss)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Features

- **Structured curriculum** — courses, modules, and lessons with ordered progression
- **Project-based learning** — each module maps to a real project milestone
- **Live content updates** — edit in Sanity Studio, see changes on the site immediately
- **Dark mode** — automatic light and dark theme support
- **Responsive design** — optimized for desktop, tablet, and mobile
- **Reading progress** — scroll-based position tracking within lessons
- **Server-side rendering** — fast page loads with Next.js App Router and React Server Components

---

## Project Structure

```
academy/
├── academy-web/              # Next.js 15 frontend
│   ├── src/
│   │   ├── app/              # App Router pages and layouts
│   │   ├── components/       # Reusable UI components
│   │   └── sanity/           # Sanity client, queries, helpers
│   ├── .env.local.example
│   └── package.json
│
├── studio/                   # Sanity Studio (CMS backend)
│   ├── schemaTypes.ts        # Content model definitions
│   ├── structure.ts          # Studio desk structure
│   ├── queries.ts            # GROQ queries
│   ├── course-seed.ndjson    # Seed data
│   └── package.json
│
├── agent-course-website.html # Standalone offline course page
└── README.md
```

---

## Getting Started

### Prerequisites

- [Node.js](https://nodejs.org/) 18 or later (LTS recommended)
- A free [Sanity.io](https://www.sanity.io/) account

### 1. Clone the Repository

```bash
git clone https://github.com/mahi-chan/agentic-academy.git
cd agentic-academy
```

### 2. Set Up the Backend (Sanity Studio)

```bash
cd studio
npm install
npx sanity login
npx sanity init --env
```

When prompted, create a new project and name the dataset `production`.

Import the seed content and start the Studio:

```bash
npm run import
npm run dev
```

The Studio will be available at `http://localhost:3333`.

### 3. Set Up the Frontend (Next.js)

Open a second terminal:

```bash
cd academy-web
npm install
```

Create the environment file:

```bash
# Windows
copy .env.local.example .env.local

# macOS / Linux
cp .env.local.example .env.local
```

Edit `academy-web/.env.local` and set `NEXT_PUBLIC_SANITY_PROJECT_ID` to your Sanity project ID. You can find it in `studio/.env` or at [sanity.io/manage](https://www.sanity.io/manage).

Add the frontend origin to Sanity CORS:

```bash
cd ../studio
npx sanity cors add http://localhost:3000 --credentials
```

Start the development server:

```bash
cd ../academy-web
npm run dev
```

The site will be available at `http://localhost:3000`.

---

## Content Model

The platform uses a structured content model designed around learning paths:

```
                    course
      ┌───────────────┼───────────────────────────┐
      │ modules[] (ordered)          capstone (ref)│
      ▼                                            ▼
   module ──── milestone (ref) ──────────────► project
      │ lessons[] (ordered)         milestones[] (ordered)
      ▼
   lesson ──── resources[] (ref) ──► resource

  Taxonomy:  topic (hierarchical) · skill (flat) · technology (faceted)
  People:    person (reusable authors / instructors)
```

See [studio/CONTENT_MODEL.md](studio/CONTENT_MODEL.md) for full details.

---

## Components

| Component | Description |
|---|---|
| `CourseCard` | Displays course overview with level, hours, and module count |
| `ModuleAccordion` | Expandable module list with smooth collapse animation |
| `LessonProgress` | Tracks and displays lesson completion |
| `LessonDiagram` | Renders visual diagrams within lessons |
| `ReadingProgress` | Scroll-based reading progress indicator |

---

## Deployment

### Frontend — Vercel

1. Push this repository to GitHub.
2. Import the repository on [vercel.com](https://vercel.com).
3. Add the following environment variables:
   - `NEXT_PUBLIC_SANITY_PROJECT_ID`
   - `NEXT_PUBLIC_SANITY_DATASET` — set to `production`
   - `NEXT_PUBLIC_SANITY_API_VERSION` — set to `2026-02-01`
   - `SANITY_API_READ_TOKEN` — required for draft previews
4. Deploy.

### Studio — Sanity

```bash
cd studio
npx sanity deploy
```

Then add the production URL to CORS:

```bash
npx sanity cors add https://your-site.vercel.app --credentials
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Framework | Next.js 15 (App Router, React Server Components) |
| CMS | Sanity v3 |
| Styling | Tailwind CSS v4 |
| Language | TypeScript 5 |
| Content Rendering | Portable Text |
| Image Handling | @sanity/image-url |

---

## Contributing

Contributions are welcome. To get started:

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a pull request.

---

## License

This project is licensed under the [MIT License](LICENSE).
