import {getCourses, TRACK_LABEL} from '@/lib/content'
import {CourseCard} from '@/components/CourseCard'

export const metadata = {title: 'Courses'}

export default function CoursesPage() {
  const courses = getCourses()
  const tracks = Array.from(new Set(courses.map((c) => c.track)))
  return (
    <div className="animate-in">
      <h1 className="text-3xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Courses</h1>
      <p className="mt-2 font-serif text-lg text-stone-600 dark:text-stone-400">
        {courses.length} {courses.length === 1 ? 'course' : 'courses'}, newest first.{' '}
        {tracks.length > 1 && <>Tracks: {tracks.map((t) => TRACK_LABEL[t] || t).join(', ')}.</>}
      </p>
      <div className="mt-8 grid gap-5 sm:grid-cols-2">
        {courses.map((c) => (
          <CourseCard key={c.slug} course={c} />
        ))}
      </div>
    </div>
  )
}
