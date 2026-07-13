import Link from 'next/link'
import {notFound} from 'next/navigation'
import {client} from '@/sanity/client'
import {sanityFetch} from '@/sanity/live'
import {LESSON_QUERY, COURSE_NAV_QUERY, ALL_LESSON_PATHS_QUERY} from '@/sanity/queries'
import {Body} from '@/sanity/portable-text'
import {LessonProgress} from '@/components/LessonProgress'
import {ReadingProgress} from '@/components/ReadingProgress'
import {LessonDiagram} from '@/components/LessonDiagram'

type Params = {params: Promise<{slug: string; lesson: string}>}

type NavLesson = {slug: string; title: string; lessonType?: string}

export async function generateStaticParams() {
  const courses = await client.withConfig({useCdn: false}).fetch(ALL_LESSON_PATHS_QUERY)
  const params: {slug: string; lesson: string}[] = []
  for (const c of (courses as any[]) || []) {
    for (const m of c.modules || []) {
      for (const l of m.lessons || []) {
        if (c.course && l?.slug) params.push({slug: c.course, lesson: l.slug})
      }
    }
  }
  return params
}

export async function generateMetadata({params}: Params) {
  const {lesson} = await params
  const {data} = await sanityFetch({query: LESSON_QUERY, params: {slug: lesson}, stega: false})
  return {title: (data as any)?.title || 'Lesson'}
}

export default async function LessonPage({params}: Params) {
  const {slug, lesson} = await params

  const [{data: lessonData}, {data: navData}] = await Promise.all([
    sanityFetch({query: LESSON_QUERY, params: {slug: lesson}}),
    sanityFetch({query: COURSE_NAV_QUERY, params: {slug}}),
  ])

  const d = lessonData as any
  if (!d) notFound()

  const order: NavLesson[] = ((navData as any)?.modules || []).flatMap((m: any) => m.lessons || [])
  const idx = order.findIndex((l) => l.slug === lesson)
  const prev = idx > 0 ? order[idx - 1] : null
  const next = idx >= 0 && idx < order.length - 1 ? order[idx + 1] : null
  const isHandsOn = d.lessonType === 'handsOn'

  return (
    <>
      <ReadingProgress />
      <article className="reading animate-in">
        <nav className="flex items-center gap-1.5 text-sm text-stone-400">
          <Link href={'/courses/' + slug} className="hover:text-teal-700 dark:hover:text-teal-400">
            {d.parent?.course?.title || 'Course'}
          </Link>
          {d.parent?.title && (
            <>
              <span aria-hidden="true">/</span>
              <span className="truncate">{d.parent.title}</span>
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
                  : 'bg-stone-100 text-stone-600 dark:bg-stone-800 dark:text-stone-300')
              }
            >
              {isHandsOn ? 'Hands-on' : 'Concept'}
            </span>
            {idx >= 0 && (
              <span className="text-xs font-medium text-teal-700 dark:text-teal-400">
                Lesson {idx + 1} of {order.length}
              </span>
            )}
            <span className="flex items-center gap-1.5 text-xs text-stone-400">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-teal-500/70" aria-hidden="true" />
              {d.estimatedMinutes} min read
            </span>
          </div>
          <h1 className="mt-3 text-3xl font-medium tracking-tight text-stone-800 sm:text-[2.15rem] dark:text-stone-100">
            {d.title}
          </h1>
        </header>

        {d.objectives && d.objectives.length > 0 && (
          <div className="mt-6 rounded-2xl border border-stone-200/70 bg-white/60 p-5 dark:border-stone-800 dark:bg-stone-900/30">
            <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
              What you'll take away
            </p>
            <ul className="mt-3 space-y-2">
              {d.objectives.map((o: string, i: number) => (
                <li key={i} className="flex gap-3 font-serif text-[1.02rem] leading-7 text-stone-700 dark:text-stone-300">
                  <span className="mt-1.5 h-1.5 w-1.5 flex-none rounded-full bg-teal-500/80" aria-hidden="true" />
                  {o}
                </li>
              ))}
            </ul>
          </div>
        )}

        <LessonDiagram slug={lesson} />

        <div className="mt-2">
          <Body value={d.body} />
        </div>

        <div className="mt-10 flex items-center justify-between border-t border-stone-200/70 pt-6 dark:border-stone-800">
          <LessonProgress lessonId={d._id} />
          <Link
            href={'/courses/' + slug}
            className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
          >
            Course home
          </Link>
        </div>

        <nav className="mt-6 grid gap-3 sm:grid-cols-2">
          {prev ? (
            <Link
              href={'/courses/' + slug + '/' + prev.slug}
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
              href={'/courses/' + slug + '/' + next.slug}
              className="group flex flex-col rounded-2xl border border-stone-200/70 bg-white/60 p-4 text-right transition hover:border-teal-300 hover:bg-teal-50/40 dark:border-stone-800 dark:bg-stone-900/30 dark:hover:border-teal-800"
            >
              <span className="text-xs text-stone-400">Next →</span>
              <span className="mt-1 text-sm font-medium text-stone-700 group-hover:text-teal-800 dark:text-stone-200 dark:group-hover:text-teal-300">
                {next.title}
              </span>
            </Link>
          ) : (
            <Link
              href={'/courses/' + slug}
              className="group flex flex-col rounded-2xl border border-teal-200/70 bg-teal-50/50 p-4 text-right transition hover:border-teal-300 dark:border-teal-900/50 dark:bg-teal-950/20"
            >
              <span className="text-xs text-teal-600 dark:text-teal-400">Course complete</span>
              <span className="mt-1 text-sm font-medium text-teal-800 dark:text-teal-300">Back to overview →</span>
            </Link>
          )}
        </nav>

        {d.resources && d.resources.length > 0 && (
          <section className="mt-10 border-t border-stone-200/70 pt-6 dark:border-stone-800">
            <h2 className="text-lg font-medium text-stone-800 dark:text-stone-100">Further reading</h2>
            <ul className="mt-3 space-y-2">
              {d.resources.map((r: any) => (
                <li key={r._id}>
                  <a
                    href={r.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="flex items-start gap-3 rounded-xl border border-stone-200/70 p-3 transition hover:border-teal-300 dark:border-stone-800 dark:hover:border-teal-800"
                  >
                    <span className="rounded bg-teal-50 px-2 py-1 text-[10px] font-medium uppercase text-teal-800 dark:bg-teal-950/50 dark:text-teal-300">
                      {r.type}
                    </span>
                    <span className="text-sm">
                      <span className="font-medium text-stone-700 dark:text-stone-200">{r.title}</span>
                      {r.note && <span className="block text-stone-500">{r.note}</span>}
                    </span>
                  </a>
                </li>
              ))}
            </ul>
          </section>
        )}
      </article>
    </>
  )
}
