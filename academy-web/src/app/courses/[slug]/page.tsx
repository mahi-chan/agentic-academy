import Link from 'next/link'
import {notFound} from 'next/navigation'
import {courseLessonOrder, formatDate, getCourse, getCourses} from '@/lib/content'
import {Markdown} from '@/components/Markdown'
import {ModuleAccordion} from '@/components/ModuleAccordion'
import {ProjectPanel} from '@/components/ProjectPanel'
import {ResourceList} from '@/components/ResourceList'

type Params = {params: Promise<{slug: string}>}

export const dynamicParams = false

export function generateStaticParams() {
  return getCourses().map((c) => ({slug: c.slug}))
}

export async function generateMetadata({params}: Params) {
  const {slug} = await params
  const c = getCourse(slug)
  return {title: c?.title || 'Course', description: c?.tagline}
}

function Pill({children}: {children: React.ReactNode}) {
  return (
    <span className="rounded-full bg-white/70 px-3 py-1 text-stone-700 dark:bg-stone-900/50 dark:text-stone-300">
      {children}
    </span>
  )
}

function Checklist({title, items}: {title: string; items?: string[]}) {
  if (!items?.length) return null
  return (
    <div className="rounded-2xl border border-stone-200/70 bg-white/60 p-5 dark:border-stone-800 dark:bg-stone-900/30">
      <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">{title}</p>
      <ul className="mt-3 space-y-2">
        {items.map((o) => (
          <li key={o} className="flex gap-3 font-serif text-[1.02rem] leading-7 text-stone-700 dark:text-stone-300">
            <span className="mt-2.5 h-1.5 w-1.5 flex-none rounded-full bg-teal-500/80" aria-hidden="true" />
            {o}
          </li>
        ))}
      </ul>
    </div>
  )
}

export default async function CoursePage({params}: Params) {
  const {slug} = await params
  const course = getCourse(slug)
  if (!course) notFound()

  const order = courseLessonOrder(course)
  const bySlug = Object.fromEntries(order.map((l) => [l.slug, l]))
  const modules = course.modules.map((m) => ({...m, lessonInfo: m.lessons.map((s) => bySlug[s])}))
  const first = order[0]

  return (
    <article className="mx-auto max-w-3xl animate-in">
      <Link href="/courses/" className="text-sm text-stone-500 hover:text-teal-700 dark:hover:text-teal-400">
        ← All courses
      </Link>

      <header className="mt-5 rounded-3xl border border-stone-200/70 bg-gradient-to-br from-teal-50/70 via-[#f4f3ee] to-[#f4f3ee] p-7 sm:p-9 dark:border-stone-800 dark:from-teal-950/25 dark:via-stone-900/20 dark:to-stone-900/20">
        <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
          {course.level} course · published {formatDate(course.publishedOn).replace(/^\w+, /, '')}
        </p>
        <h1 className="mt-2 text-3xl font-medium tracking-tight text-stone-800 sm:text-4xl dark:text-stone-100">
          {course.title}
        </h1>
        <p className="mt-3 font-serif text-lg leading-8 text-stone-700 dark:text-stone-300">{course.tagline}</p>
        <div className="mt-5 flex flex-wrap items-center gap-2 text-xs">
          <Pill>~{course.estimatedHours} hours</Pill>
          <Pill>{course.modules.length} modules</Pill>
          <Pill>{order.length} lessons</Pill>
          {(course.technologies || []).map((t) => (
            <span
              key={t.title}
              className="rounded-full border border-teal-200/70 px-3 py-1 text-teal-800 dark:border-teal-900/50 dark:text-teal-300"
            >
              {t.title}
            </span>
          ))}
        </div>
        {first && (
          <Link
            href={'/courses/' + course.slug + '/' + first.slug + '/'}
            className="mt-6 inline-flex items-center gap-2 rounded-full bg-teal-700 px-5 py-2.5 text-sm font-medium text-white transition hover:bg-teal-800"
          >
            Start the course →
          </Link>
        )}
      </header>

      <div className="mt-8">
        <Markdown>{course.description}</Markdown>
      </div>

      <div className="mt-6 grid gap-4 sm:grid-cols-2">
        <Checklist title="What you'll learn" items={course.learningObjectives} />
        <Checklist title="Before you start" items={course.prerequisites} />
      </div>

      {course.project ? (
        <ProjectPanel project={course.project} modules={course.modules} capstone={course.capstone} />
      ) : (
        course.capstone && (
        <div className="mt-6 rounded-2xl border border-teal-200/70 bg-teal-50/60 p-5 dark:border-teal-900/50 dark:bg-teal-950/15">
          <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
            Your capstone
          </p>
          <p className="mt-1 font-serif text-lg text-stone-800 dark:text-stone-100">{course.capstone.title}</p>
          {course.capstone.tagline && (
            <p className="mt-1 font-serif text-[0.95rem] leading-7 text-stone-600 dark:text-stone-400">
              {course.capstone.tagline}
            </p>
          )}
          <p className="mt-3 font-serif text-[0.98rem] leading-7 text-stone-700 dark:text-stone-300">
            {course.capstone.problemStatement}
          </p>
          {course.capstone.overview && <Markdown>{course.capstone.overview}</Markdown>}
          {course.capstone.successCriteria && course.capstone.successCriteria.length > 0 && (
            <>
              <p className="mt-4 text-[11px] font-medium uppercase tracking-widest text-teal-700 dark:text-teal-400">
                Done when
              </p>
              <ul className="mt-2 space-y-1.5">
                {course.capstone.successCriteria.map((s) => (
                  <li key={s} className="flex gap-2 text-sm text-stone-700 dark:text-stone-300">
                    <span className="text-teal-600">✓</span>
                    {s}
                  </li>
                ))}
              </ul>
            </>
          )}
          {course.capstone.finalDeliverable && <Markdown>{course.capstone.finalDeliverable}</Markdown>}
        </div>
      ))}

      <h2 className="mt-12 text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Modules</h2>
      <p className="mt-1 text-sm text-stone-500">Tap a module to expand its lessons and its project milestone.</p>
      <ModuleAccordion modules={modules} courseSlug={course.slug} />

      <ResourceList items={course.resources || []} title="Course resources" />
    </article>
  )
}
