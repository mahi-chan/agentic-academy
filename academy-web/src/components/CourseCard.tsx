import Link from 'next/link'
import type {Course} from '@/lib/types'
import {TRACK_LABEL, formatDate} from '@/lib/content'

export function CourseCard({course}: {course: Course}) {
  const lessons = course.modules.reduce((n, m) => n + m.lessons.length, 0)
  return (
    <Link
      href={'/courses/' + course.slug + '/'}
      className="group relative flex flex-col overflow-hidden rounded-2xl border border-stone-200/80 bg-white/70 p-6 shadow-[0_1px_2px_rgba(0,0,0,0.03)] transition duration-200 hover:-translate-y-1 hover:border-teal-300 hover:shadow-[0_10px_30px_rgba(15,118,110,0.10)] dark:border-stone-800 dark:bg-stone-900/40 dark:hover:border-teal-800"
    >
      <span
        className="absolute inset-x-0 top-0 h-0.5 origin-left scale-x-0 bg-teal-600 transition-transform duration-300 group-hover:scale-x-100"
        aria-hidden="true"
      />
      <div className="flex items-center justify-between gap-2">
        <span className="rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-800 dark:bg-teal-950/40 dark:text-teal-300">
          {course.primaryTopic || TRACK_LABEL[course.track] || 'Course'}
        </span>
        <span className="text-xs text-stone-400">
          {course.modules.length} modules · {lessons} lessons
        </span>
      </div>
      <h3 className="mt-4 text-lg font-medium tracking-tight text-stone-800 group-hover:text-teal-800 dark:text-stone-100 dark:group-hover:text-teal-300">
        {course.title}
      </h3>
      <p className="mt-2 flex-1 font-serif text-[0.98rem] leading-7 text-stone-600 dark:text-stone-400">
        {course.tagline}
      </p>
      <div className="mt-5 flex items-center gap-3 text-xs text-stone-500">
        <span className="capitalize">{course.level}</span>
        <span aria-hidden="true">·</span>
        <span>~{course.estimatedHours} hours</span>
        <span aria-hidden="true">·</span>
        <span>{formatDate(course.publishedOn).replace(/^\w+, /, '')}</span>
        <span className="ml-auto font-medium text-teal-700 transition group-hover:translate-x-0.5 dark:text-teal-400">
          Start →
        </span>
      </div>
    </Link>
  )
}
