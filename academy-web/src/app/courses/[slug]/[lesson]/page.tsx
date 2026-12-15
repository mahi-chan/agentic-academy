import Link from 'next/link'
import {notFound} from 'next/navigation'
import {courseLessonOrder, getCourse, getCourses, getLesson} from '@/lib/content'
import {Markdown} from '@/components/Markdown'
import {Quiz} from '@/components/Quiz'
import {Exercises} from '@/components/Exercises'
import {LessonVideos} from '@/components/LessonVideos'
import {ResourceList} from '@/components/ResourceList'
import {LessonProgress} from '@/components/LessonProgress'
import {ReadingProgress} from '@/components/ReadingProgress'
import {LessonDiagram} from '@/components/LessonDiagram'

type Params = {params: Promise<{slug: string; lesson: string}>}

export const dynamicParams = false

export function generateStaticParams() {
  return getCourses().flatMap((c) =>
    c.modules.flatMap((m) => m.lessons.map((lesson) => ({slug: c.slug, lesson}))),
  )
}

export async function generateMetadata({params}: Params) {
  const {slug, lesson} = await params
  const l = getLesson(slug, lesson)
  const c = getCourse(slug)
  return {title: l ? `${l.title} · ${c?.title}` : 'Lesson'}
}

const TYPE_LABEL: Record<string, string> = {handsOn: 'Hands-on', concept: 'Concept', assessment: 'Assessment'}

export default async function LessonPage({params}: Params) {
  const {slug, lesson} = await params
  const course = getCourse(slug)
  const d = getLesson(slug, lesson)
  if (!course || !d) notFound()

  const order = courseLessonOrder(course)
  const idx = order.findIndex((l) => l.slug === lesson)
  const prev = idx > 0 ? order[idx - 1] : null
  const next = idx >= 0 && idx < order.length - 1 ? order[idx + 1] : null
  const moduleTitle = order[idx]?.moduleTitle
  const isHandsOn = d.type === 'handsOn'
  // If this lesson closes a module, point to that module's project milestone.
  const modIdx = course.modules.findIndex((m) => m.lessons[m.lessons.length - 1] === lesson)
  const closing = modIdx >= 0 ? course.modules[modIdx].milestone : undefined

  return (
    <>
      <ReadingProgress />
      <article className="reading animate-in">
        <nav className="flex items-center gap-1.5 text-sm text-stone-400">
          <Link href={'/courses/' + slug + '/'} className="hover:text-teal-700 dark:hover:text-teal-400">
            {course.title}
          </Link>
          {moduleTitle && (
            <>
              <span aria-hidden="true">/</span>
              <span className="truncate">{moduleTitle}</span>
            </>
          )}
        </nav>

        <header className="mt-6 border-b border-stone-200/70 pb-6 dark:border-stone-800">
          <div className="flex flex-wrap items-center gap-3">
            <span
              className={
                'rounded-md px-2.5 py-1 text-[11px] font-medium uppercase tracking-wide ' +
                (isHandsOn
                  ? 'bg-teal-100 text-teal-800 dark:bg-teal-950/50 dark:text-teal-300'
                  : d.type === 'assessment'
                    ? 'bg-amber-100 text-amber-800 dark:bg-amber-950/50 dark:text-amber-300'
                    : 'bg-stone-100 text-stone-600 dark:bg-stone-800 dark:text-stone-300')
              }
            >
              {TYPE_LABEL[d.type] || 'Concept'}
            </span>
            {idx >= 0 && (
              <span className="text-xs font-medium text-teal-700 dark:text-teal-400">
                Lesson {idx + 1} of {order.length}
              </span>
            )}
            <span className="flex items-center gap-1.5 text-xs text-stone-400">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-teal-500/70" aria-hidden="true" />
              {d.estimatedMinutes} min
            </span>
          </div>
          <h1 className="mt-3 text-3xl font-medium tracking-tight text-stone-800 sm:text-[2.15rem] dark:text-stone-100">
            {d.title}
          </h1>
        </header>

        {d.objectives.length > 0 && (
          <div className="mt-6 rounded-2xl border border-stone-200/70 bg-white/60 p-5 dark:border-stone-800 dark:bg-stone-900/30">
            <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
              What you'll take away
            </p>
            <ul className="mt-3 space-y-2">
              {d.objectives.map((o, i) => (
                <li key={i} className="flex gap-3 font-serif text-[1.02rem] leading-7 text-stone-700 dark:text-stone-300">
                  <span className="mt-2.5 h-1.5 w-1.5 flex-none rounded-full bg-teal-500/80" aria-hidden="true" />
                  {o}
                </li>
              ))}
            </ul>
          </div>
        )}

        <LessonVideos videos={d.videos} />

        <LessonDiagram slug={lesson} />

        <div className="mt-2">
          <Markdown>{d.body}</Markdown>
        </div>

        {d.exercises.length > 0 && <Exercises items={d.exercises} />}
        {d.quiz.length > 0 && <Quiz questions={d.quiz} />}

        {closing && course.project && (
          <div className="mt-10 rounded-2xl border border-teal-200/70 bg-teal-50/60 p-5 dark:border-teal-900/50 dark:bg-teal-950/15">
            <p className="text-[11px] font-medium uppercase tracking-widest text-teal-700 dark:text-teal-400">
              Project milestone {modIdx + 1}: {course.project.title}
            </p>
            <p className="mt-1 font-medium text-stone-800 dark:text-stone-100">{closing.title}</p>
            <p className="mt-1 font-serif text-[0.98rem] leading-7 text-stone-600 dark:text-stone-400">{closing.goal}</p>
            <Link
              href={'/courses/' + slug + '/#milestone-' + (modIdx + 1)}
              className="mt-3 inline-flex text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
            >
              Open the tasks, starter code and checkpoint solution →
            </Link>
          </div>
        )}

        <div className="mt-10 flex items-center justify-between border-t border-stone-200/70 pt-6 dark:border-stone-800">
          <LessonProgress lessonId={slug + '/' + lesson} />
          <Link
            href={'/courses/' + slug + '/'}
            className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
          >
            Course home
          </Link>
        </div>

        <nav className="mt-6 grid gap-3 sm:grid-cols-2">
          {prev ? (
            <Link
              href={'/courses/' + slug + '/' + prev.slug + '/'}
              className="group flex flex-col rounded-2xl border border-stone-200/70 bg-white/60 p-4 transition hover:border-teal-300 hover:bg-teal-50/40 dark:border-stone-800 dark:bg-stone-900/30 dark:hover:border-teal-800"
            >
              <span className="text-xs text-stone-400">← Previous</span>
              <span className="mt-1 text-sm font-medium text-stone-700 group-hover:text-teal-800 dark:text-stone-200 dark:group-hover:text-teal-300">
                {prev.title}
              </span>
            </Link>
          ) : (
            <span className="hidden sm:block" />
          )}
          {next ? (
            <Link
              href={'/courses/' + slug + '/' + next.slug + '/'}
              className="group flex flex-col rounded-2xl border border-stone-200/70 bg-white/60 p-4 text-right transition hover:border-teal-300 hover:bg-teal-50/40 dark:border-stone-800 dark:bg-stone-900/30 dark:hover:border-teal-800"
            >
              <span className="text-xs text-stone-400">Next →</span>
              <span className="mt-1 text-sm font-medium text-stone-700 group-hover:text-teal-800 dark:text-stone-200 dark:group-hover:text-teal-300">
                {next.title}
              </span>
            </Link>
          ) : (
            <Link
              href={'/courses/' + slug + '/'}
              className="group flex flex-col rounded-2xl border border-teal-200/70 bg-teal-50/50 p-4 text-right transition hover:border-teal-300 dark:border-teal-900/50 dark:bg-teal-950/20"
            >
              <span className="text-xs text-teal-600 dark:text-teal-400">Course complete</span>
              <span className="mt-1 text-sm font-medium text-teal-800 dark:text-teal-300">Back to overview →</span>
            </Link>
          )}
        </nav>

        <ResourceList items={d.resources} />
      </article>
    </>
  )
}
