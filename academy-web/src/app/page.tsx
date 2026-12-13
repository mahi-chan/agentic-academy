import Link from 'next/link'
import {getCourses, getDigests} from '@/lib/content'
import {CourseCard} from '@/components/CourseCard'
import {DigestCard} from '@/components/DigestCard'

export default function HomePage() {
  const courses = getCourses()
  const [latest] = getDigests()

  return (
    <div className="animate-in">
      <section className="mb-10 rounded-3xl border border-stone-200/70 bg-gradient-to-br from-teal-50/70 via-[#f4f3ee] to-[#f4f3ee] p-8 sm:p-10 dark:border-stone-800 dark:from-teal-950/25 dark:via-stone-900/20 dark:to-stone-900/20">
        <p className="text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
          Learn by building
        </p>
        <h1 className="mt-2 max-w-2xl text-3xl font-medium tracking-tight text-stone-800 sm:text-4xl dark:text-stone-100">
          Full AI and data science courses, plus a daily digest
        </h1>
        <p className="mt-3 max-w-2xl font-serif text-lg leading-8 text-stone-600 dark:text-stone-300">
          Every course is a hands-on build with modules, exercises, quizzes and a capstone project. Every night
          there's a new course and a digest of what changed in tech, a repo worth starring and tools worth setting
          up.
        </p>
      </section>

      {latest && (
        <section className="mb-12">
          <div className="mb-4 flex items-baseline justify-between">
            <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Daily digest</h2>
            <Link href="/digest/" className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400">
              All digests →
            </Link>
          </div>
          <DigestCard digest={latest} featured />
        </section>
      )}

      <section>
        <div className="mb-4 flex items-baseline justify-between">
          <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Latest courses</h2>
          <Link href="/courses/" className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400">
            All courses →
          </Link>
        </div>
        <div className="grid gap-5 sm:grid-cols-2">
          {courses.slice(0, 6).map((c) => (
            <CourseCard key={c.slug} course={c} />
          ))}
        </div>
      </section>
    </div>
  )
}
