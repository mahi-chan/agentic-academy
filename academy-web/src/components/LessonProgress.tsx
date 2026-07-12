'use client'

import {useEffect, useState} from 'react'

const KEY = 'academy-lessons-done'

export function LessonProgress({lessonId}: {lessonId: string}) {
  const [done, setDone] = useState(false)

  useEffect(() => {
    try {
      const set = JSON.parse(localStorage.getItem(KEY) || '{}')
      setDone(Boolean(set[lessonId]))
    } catch {}
  }, [lessonId])

  function toggle() {
    try {
      const set = JSON.parse(localStorage.getItem(KEY) || '{}')
      if (set[lessonId]) delete set[lessonId]
      else set[lessonId] = true
      localStorage.setItem(KEY, JSON.stringify(set))
      setDone(Boolean(set[lessonId]))
    } catch {}
  }

  return (
    <button
      onClick={toggle}
      className={
        'inline-flex items-center gap-2 rounded-full px-5 py-2.5 text-sm font-medium transition active:scale-95 ' +
        (done
          ? 'bg-teal-700 text-white hover:bg-teal-800'
          : 'border border-teal-600/70 text-teal-800 hover:bg-teal-50 dark:text-teal-300 dark:hover:bg-teal-950/30')
      }
    >
      <span
        className={
          'flex h-4 w-4 items-center justify-center rounded-full text-[10px] ' +
          (done ? 'bg-white/20 text-white' : 'border border-teal-500/70')
        }
        aria-hidden="true"
      >
        {done ? '✓' : ''}
      </span>
      {done ? 'Completed' : 'Mark complete'}
    </button>
  )
}
