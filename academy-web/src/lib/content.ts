// Build-time content loader. Everything the site shows comes from files in
// academy-web/content, read with Node's fs during `next build` (static export).
import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'
import type {CatalogEntry, Course, Digest, Lesson, WorkflowArea} from './types'

const ROOT = path.join(process.cwd(), 'content')
const COURSES = path.join(ROOT, 'courses')
const DIGEST = path.join(ROOT, 'digest')
const WORKFLOWS = path.join(ROOT, 'workflows')

function dirs(p: string) {
  if (!fs.existsSync(p)) return []
  return fs
    .readdirSync(p, {withFileTypes: true})
    .filter((d) => d.isDirectory() && !d.name.startsWith('_'))
    .map((d) => d.name)
}

function asDate(v: unknown): string {
  // gray-matter parses bare YAML dates into Date objects; normalise to YYYY-MM-DD.
  if (v instanceof Date) return v.toISOString().slice(0, 10)
  return String(v ?? '')
}

let courseCache: Course[] | null = null

export function getCourses(): Course[] {
  if (courseCache) return courseCache
  courseCache = dirs(COURSES)
    .map((slug) => {
      const file = path.join(COURSES, slug, 'course.json')
      const c = JSON.parse(fs.readFileSync(file, 'utf8')) as Course
      return {...c, slug}
    })
    .sort((a, b) => (b.publishedOn || '').localeCompare(a.publishedOn || '') || a.title.localeCompare(b.title))
  return courseCache
}

export function getCourse(slug: string): Course | undefined {
  return getCourses().find((c) => c.slug === slug)
}

export function getLesson(courseSlug: string, lessonSlug: string): Lesson | undefined {
  const file = path.join(COURSES, courseSlug, 'lessons', lessonSlug + '.md')
  if (!fs.existsSync(file)) return undefined
  const {data, content} = matter(fs.readFileSync(file, 'utf8'))
  return {
    slug: lessonSlug,
    courseSlug,
    title: data.title,
    type: data.type || 'concept',
    estimatedMinutes: data.estimatedMinutes || 20,
    objectives: data.objectives || [],
    resources: data.resources || [],
    exercises: data.exercises || [],
    quiz: data.quiz || [],
    videos: data.videos || [],
    body: content,
  }
}

export function courseLessonOrder(course: Course) {
  return course.modules.flatMap((m) =>
    m.lessons.map((slug) => {
      const l = getLesson(course.slug, slug)
      return {
        slug,
        moduleTitle: m.title,
        title: l?.title || slug,
        type: l?.type || 'concept',
        estimatedMinutes: l?.estimatedMinutes || 0,
      }
    }),
  )
}

type RawDigest = Record<string, unknown> & {date: string; body: string}
let rawDigestCache: RawDigest[] | null = null

function rawDigests(): RawDigest[] {
  if (rawDigestCache) return rawDigestCache
  if (!fs.existsSync(DIGEST)) return (rawDigestCache = [])
  rawDigestCache = fs
    .readdirSync(DIGEST)
    .filter((f) => /^\d{4}-\d{2}-\d{2}\.md$/.test(f))
    .map((f) => {
      const {data, content} = matter(fs.readFileSync(path.join(DIGEST, f), 'utf8'))
      return {...data, date: asDate(data.date) || f.slice(0, 10), body: content}
    })
    .sort((a, b) => b.date.localeCompare(a.date))
  return rawDigestCache
}

const slugs = (v: unknown): string[] => (Array.isArray(v) ? v.map(String) : v ? [String(v)] : [])

let workflowCache: CatalogEntry[] | null = null

// The workflow catalog, newest first. Each file is content/workflows/<slug>.md.
export function getWorkflows(): CatalogEntry[] {
  if (workflowCache) return workflowCache
  if (!fs.existsSync(WORKFLOWS)) return (workflowCache = [])
  // Where each entry was first featured (oldest digest wins).
  const featured = new Map<string, {date: string; as: CatalogEntry['featuredAs']}>()
  for (const d of [...rawDigests()].reverse()) {
    const mark = (list: string[], as: CatalogEntry['featuredAs']) =>
      list.forEach((s) => featured.has(s) || featured.set(s, {date: d.date, as}))
    mark(slugs(d.githubPicks), 'githubPick')
    mark(slugs(d.repoOfTheDay), 'repoOfTheDay')
    mark(slugs(d.tools), 'tool')
  }
  workflowCache = fs
    .readdirSync(WORKFLOWS)
    .filter((f) => f.endsWith('.md') && !f.startsWith('_'))
    .map((f) => {
      const slug = f.slice(0, -3)
      const {data, content} = matter(fs.readFileSync(path.join(WORKFLOWS, f), 'utf8'))
      const fe = featured.get(slug)
      return {
        ...(data as Omit<CatalogEntry, 'slug' | 'addedOn' | 'tags' | 'body'>),
        slug,
        addedOn: asDate(data.addedOn),
        tags: (data.tags as string[]) || [],
        body: content,
        featuredOn: fe?.date,
        featuredAs: fe?.as,
      }
    })
    .sort((a, b) => b.addedOn.localeCompare(a.addedOn) || a.name.localeCompare(b.name))
  return workflowCache
}

export function getWorkflow(slug: string) {
  return getWorkflows().find((w) => w.slug === slug)
}

export const WORKFLOW_AREAS: WorkflowArea[] = ['AI', 'Agentic AI', 'Data science', 'CSE']

let digestCache: Digest[] | null = null

export function getDigests(): Digest[] {
  if (digestCache) return digestCache
  const lookup = (list: string[]) => list.map((s) => getWorkflow(s)).filter((w): w is CatalogEntry => !!w)
  digestCache = rawDigests().map((d) => ({
    ...(d as unknown as Omit<Digest, 'githubPicks' | 'repoOfTheDay' | 'tools'>),
    githubPicks: lookup(slugs(d.githubPicks)),
    repoOfTheDay: lookup(slugs(d.repoOfTheDay))[0],
    tools: lookup(slugs(d.tools)),
  }))
  return digestCache
}

export function getDigest(date: string) {
  return getDigests().find((d) => d.date === date)
}

export function formatDate(iso: string) {
  const [y, m, d] = iso.split('-').map(Number)
  return new Date(Date.UTC(y, m - 1, d)).toLocaleDateString('en-US', {
    weekday: 'long',
    year: 'numeric',
    month: 'long',
    day: 'numeric',
    timeZone: 'UTC',
  })
}

export const TRACK_LABEL: Record<string, string> = {
  ai: 'AI',
  'data-science': 'Data science',
  'ml-engineering': 'ML engineering',
  agents: 'Agents',
  mlops: 'MLOps',
  other: 'Course',
}
