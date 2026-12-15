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
}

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
  body: string
}

export type NewsItem = {title: string; summary: string; category: string; source: string; url: string}
export type RepoPick = {
  name: string
  url: string
  description: string
  whyItMatters: string
  setup?: string
  usage?: string
  tags?: string[]
}
export type ToolPick = {
  name: string
  url: string
  category: string
  whatItDoes: string
  setup: string
  usage: string
  pricing?: string
}
export type GithubPick = {
  name: string
  url: string
  area: 'AI' | 'Agentic AI' | 'Data science' | 'CSE'
  description: string
  whyUseful: string
  setup: string
  usage: string
  tags?: string[]
}
export type Workflow = {title: string; summary: string; steps: string; links?: {title: string; url: string}[]}

export type Digest = {
  date: string
  title: string
  summary: string
  news: NewsItem[]
  githubPicks?: GithubPick[]
  repoOfTheDay: RepoPick
  tools: ToolPick[]
  workflow?: Workflow
  body: string
}
