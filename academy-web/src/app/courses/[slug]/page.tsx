import Link from 'next/link'
import {notFound} from 'next/navigation'
import {client} from '@/sanity/client'
import {sanityFetch} from '@/sanity/live'
import {COURSE_QUERY, COURSE_SLUGS_QUERY} from '@/sanity/queries'
import {Body} from '@/sanity/portable-text'
import {ModuleAccordion} from '@/components/ModuleAccordion'

type Params = {params: Promise<{slug: string}>}

export async function generateStaticParams() {
  const slugs = await client.withConfig({useCdn: false}).fetch(COURSE_SLUGS_QUERY)
  return (slugs as any[]).map((s) => ({slug: s.slug}))
}

export async function generateMetadata({params}: Params) {
  const {slug} = await params
  const {data} = await sanityFetch({query: COURSE_QUERY, params: {slug}, stega: false})
  return {title: (data as any)?.title || 'Course'}
}

export default async function CoursePage({params}: Params) {
  const {slug} = await params
  const {data} = await sanityFetch({query: COURSE_QUERY, params: {slug}})
  const course = data as any
  if (!course) notFound()

  const totalLessons = (course.modules || []).reduce(
    (n: number, m: any) => n + (m.lessons || []).length,
    0,
  )

  return (
    <article className="mx-auto max-w-3xl animate-in">
      <Link href="/" className="text-sm text-stone-500 hover:text-teal-700 dark:hover:text-teal-400">
        ← All courses
      </Link>

      <header className="mt-5 rounded-3xl border border-stone-200/70 bg-gradient-to-br from-teal-50/70 via-[#f4f3ee] to-[#f4f3ee] p-7 sm:p-9 dark:border-stone-800 dark:from-teal-950/25 dark:via-stone-900/20 dark:to-stone-900/20">
        <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
          {course.level} course
        </p>
        <h1 className="mt-2 text-3xl font-medium tracking-tight text-stone-800 sm:text-4xl dark:text-stone-100">
          {course.title}
        </h1>
        <p className="mt-3 font-serif text-lg leading-8 text-stone-700 dark:text-stone-300">
          {course.tagline}
        </p>
        <div className="mt-5 flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-full bg-white/70 px-3 py-1 text-stone-700 dark:bg-stone-900/50 dark:text-stone-300">
            ~{course.estimatedHours} hours
          </span>
          <span className="rounded-full bg-white/70 px-3 py-1 text-stone-700 dark:bg-stone-900/50 dark:text-stone-300">
            {(course.modules || []).length} modules
          </span>
          <span className="rounded-full bg-white/70 px-3 py-1 text-stone-700 dark:bg-stone-900/50 dark:text-stone-300">
            {totalLessons} lessons
          </span>
          {(course.technologies || []).map((t: any) => (
            <span key={t._id} className="rounded-full border border-teal-200/70 px-3 py-1 text-teal-800 dark:border-teal-900/50 dark:text-teal-300">
              {t.title}
            </span>
          ))}
        </div>
      </header>

      {course.description && (
        <div className="mt-8">
          <Body value={course.description} />
        </div>
      )}

      {course.capstone && (
        <div className="mt-6 rounded-2xl border border-teal-200/70 bg-teal-50/60 p-5 dark:border-teal-900/50 dark:bg-teal-950/15">
          <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
            Your capstone
          </p>
          <p className="mt-1 font-serif text-lg text-stone-800 dark:text-stone-100">
            {course.capstone.title}
          </p>
          {course.capstone.tagline && (
            <p className="mt-1 font-serif text-[0.95rem] leading-7 text-stone-600 dark:text-stone-400">
              {course.capstone.tagline}
            </p>
          )}
        </div>
      )}

      <h2 className="mt-12 text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Modules</h2>
      <p className="mt-1 text-sm text-stone-500">Tap a module to expand its lessons.</p>
      <ModuleAccordion modules={course.modules || []} courseSlug={slug} />
    </article>
  )
}
