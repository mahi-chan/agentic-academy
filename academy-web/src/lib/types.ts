// Content types. These mirror the files under academy-web/content —
// see CONTENT_GUIDE.md at the repo root for the authoring rules.

export type Level = 'beginner' | 'intermediate' | 'advanced'
export type Track = 'ai' | 'data-science' | 'ml-engineering' | 'agents' | 'mlops' | 'other'
export type LessonType = 'concept' | 'handsOn' | 'assessment'

export type Technology = {title: string; category?: string; url?: string; description?: string}
export type Resource = {title: string; url: string; type: string; source?: string; note?: string}

export type Milestone = {
  title: string
  goal: string
  deliverable?: string
  acceptanceCriteria?: string[]
  estimatedMinutes?: number
  buildNotes?: string
  // Build-along project step: what to do, code to start from, what a working
  // result looks like, and a checkpoint solution (markdown, shown collapsed).
  tasks?: string[]
  starterCode?: string
  expectedOutput?: string
  solution?: string
}

// The one project a learner builds across the whole course. Each module's
// milestone adds to it and the capstone finishes it.
export type Project = {
  title: string
  summary: string
  whatYouBuild: string[]
  setup: string
  finalResult: string
}

// A public YouTube tutorial embedded in a lesson. The id must be checked to
// exist before it is added (see CONTENT_GUIDE.md); never invent one.
export type Video = {youtubeId: string; title: string; channel: string; minutes?: number; note?: string}

export type Module = {
  slug: string
  title: string
  summary: string
  objectives?: string[]
  estimatedMinutes?: number
  lessons: string[]
  milestone?: Milestone
}

export type Capstone = {
  title: string
  tagline?: string
  problemStatement: string
  overview?: string
  successCriteria?: string[]
  finalDeliverable?: string
}

export type Course = {
  slug: string
  title: string
  tagline: string
  level: Level
  language?: string
  track: Track
  publishedOn: string
  updatedOn?: string
  estimatedHours: number
  primaryTopic?: string
  topics?: string[]
  skills?: string[]
  technologies?: Technology[]
  authors?: {name: string; role?: string}[]
  learningObjectives: string[]
  prerequisites?: string[]
  description: string
  resources?: Resource[]
  capstone: Capstone
  project?: Project
  modules: Module[]
}

export type QuizQuestion = {question: string; options: string[]; answer: number; explanation?: string}
export type Exercise = {title: string; prompt: string; hint?: string; solution?: string}

export type Lesson = {
  slug: string
  courseSlug: string
  title: string
  type: LessonType
  estimatedMinutes: number
  objectives: string[]
  resources: Resource[]
  exercises: Exercise[]
  quiz: QuizQuestion[]
  videos: Video[]
  body: string
}

export type NewsItem = {title: string; summary: string; category: string; source: string; url: string}
// One entry in the workflow catalog (content/workflows/<slug>.md): a GitHub
// repo or a tool, with why it helps, setup steps and how to use it. Digests
// point at entries by slug, so each pick has its own page at /workflows/<slug>/.
export type WorkflowArea = 'AI' | 'Agentic AI' | 'Data science' | 'CSE'
export type CatalogEntry = {
  slug: string
  name: string
  kind: 'repo' | 'tool'
  url: string
  area: WorkflowArea
  addedOn: string
  category?: string
  pricing?: string
  description: string
  tags: string[]
  whyUseful: string
  setup: string
  usage: string
  body: string
  // Date of the first digest that featured this entry, and in which section.
  featuredOn?: string
  featuredAs?: 'githubPick' | 'repoOfTheDay' | 'tool'
}
export type Workflow = {title: string; summary: string; steps: string; links?: {title: string; url: string}[]}

export type Digest = {
  date: string
  title: string
  summary: string
  news: NewsItem[]
  // Each of these is a slug in the digest file, resolved to its catalog entry.
  githubPicks: CatalogEntry[]
  repoOfTheDay?: CatalogEntry
  tools: CatalogEntry[]
  workflow?: Workflow
  body: string
}
