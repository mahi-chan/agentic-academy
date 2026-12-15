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
        <div className="mt-6 flex flex-wrap gap-3 text-sm font-medium">
          {latest && (
            <Link
              href={'/digest/' + latest.date + '/'}
              className="rounded-full bg-amber-600 px-4 py-2 text-white hover:bg-amber-700 dark:bg-amber-500 dark:text-stone-900 dark:hover:bg-amber-400"
            >
              Read today's digest
            </Link>
          )}
          <Link
            href="/courses/"
            className="rounded-full bg-teal-700 px-4 py-2 text-white hover:bg-teal-800 dark:bg-teal-500 dark:text-stone-900 dark:hover:bg-teal-400"
          >
            Browse all {courses.length} courses
          </Link>
        </div>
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
          {latest.githubPicks && latest.githubPicks.length > 0 && (
            <div className="mt-6">
              <div className="mb-3 flex items-baseline justify-between">
                <h3 className="text-base font-medium tracking-tight text-stone-800 dark:text-stone-100">
                  Today's GitHub workflows and skills
                </h3>
                <Link
                  href={'/digest/' + latest.date + '/#github'}
                  className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
                >
                  Setup steps →
                </Link>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                {latest.githubPicks.map((g) => (
                  <Link
                    key={g.url}
                    href={'/digest/' + latest.date + '/#github'}
                    className="block rounded-2xl border border-teal-200/70 bg-teal-50/40 p-4 transition hover:border-teal-400 dark:border-teal-900/50 dark:bg-teal-950/15"
                  >
                    <p className="text-xs font-medium uppercase tracking-[0.12em] text-amber-700 dark:text-amber-400">
                      {g.area}
                    </p>
                    <p className="mt-1 font-mono text-sm font-medium text-teal-800 dark:text-teal-300">{g.name}</p>
                    <p className="mt-1 text-sm leading-6 text-stone-600 dark:text-stone-400">{g.description}</p>
                  </Link>
                ))}
              </div>
            </div>
          )}
          <div className="mt-6">
            <div className="mb-3 flex items-baseline justify-between">
              <h3 className="text-base font-medium tracking-tight text-stone-800 dark:text-stone-100">Top stories</h3>
              <Link
                href={'/digest/' + latest.date + '/#news'}
                className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
              >
                All {latest.news.length} updates →
              </Link>
            </div>
            <ul className="space-y-2">
              {latest.news.slice(0, 5).map((n) => (
                <li key={n.url} className="text-sm leading-6 text-stone-700 dark:text-stone-300">
                  <span className="mr-2 rounded-full bg-stone-100 px-2 py-0.5 text-xs text-stone-600 dark:bg-stone-800 dark:text-stone-300">
                    {n.category}
                  </span>
                  {n.title}
                </li>
              ))}
            </ul>
          </div>
        </section>
      )}

      <section>
        <div className="mb-4 flex items-baseline justify-between">
          <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Latest courses</h2>
          <Link href="/courses/" className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400">
            All {courses.length} courses →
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
