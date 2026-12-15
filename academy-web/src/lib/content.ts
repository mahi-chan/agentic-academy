// Build-time content loader. Everything the site shows comes from files in
// academy-web/content, read with Node's fs during `next build` (static export).
import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'
import type {Course, Digest, Lesson} from './types'

const ROOT = path.join(process.cwd(), 'content')
const COURSES = path.join(ROOT, 'courses')
const DIGEST = path.join(ROOT, 'digest')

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

let digestCache: Digest[] | null = null

export function getDigests(): Digest[] {
  if (digestCache) return digestCache
  if (!fs.existsSync(DIGEST)) return (digestCache = [])
  digestCache = fs
    .readdirSync(DIGEST)
    .filter((f) => /^\d{4}-\d{2}-\d{2}\.md$/.test(f))
    .map((f) => {
      const {data, content} = matter(fs.readFileSync(path.join(DIGEST, f), 'utf8'))
      return {...(data as Omit<Digest, 'date' | 'body'>), date: asDate(data.date) || f.slice(0, 10), body: content}
    })
    .sort((a, b) => b.date.localeCompare(a.date))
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
