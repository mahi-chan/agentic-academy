import {sanityFetch} from '@/sanity/live'
import {COURSES_QUERY} from '@/sanity/queries'
import {CourseCard} from '@/components/CourseCard'

export default async function HomePage() {
  const {data} = await sanityFetch({query: COURSES_QUERY})
  const courses = (data as any[]) || []

  return (
    <div className="animate-in">
      <section className="mb-10 rounded-3xl border border-stone-200/70 bg-gradient-to-br from-teal-50/70 via-[#f4f3ee] to-[#f4f3ee] p-8 sm:p-10 dark:border-stone-800 dark:from-teal-950/25 dark:via-stone-900/20 dark:to-stone-900/20">
        <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
          Learn by building
        </p>
        <h1 className="mt-2 max-w-2xl text-3xl font-medium tracking-tight text-stone-800 sm:text-4xl dark:text-stone-100">
          Courses you finish with a real project in hand
        </h1>
        <p className="mt-3 max-w-2xl font-serif text-lg leading-8 text-stone-600 dark:text-stone-300">
          Every course here is a hands-on build. You don't just read about the ideas — you ship a real,
          portfolio-ready project, one milestone per module.
        </p>
      </section>

      {courses.length === 0 ? (
        <p className="rounded-2xl border border-dashed border-stone-300 p-10 text-center text-sm text-stone-500 dark:border-stone-700">
          No courses yet. Import the seed content into your dataset, then refresh.
        </p>
      ) : (
        <div className="grid gap-5 sm:grid-cols-2">
          {courses.map((c) => (
            <CourseCard key={c._id} course={c} />
          ))}
        </div>
      )}
    </div>
  )
}
