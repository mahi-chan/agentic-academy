'use client'

import {useState} from 'react'
import Link from 'next/link'

type Lesson = {
  _id: string
  title: string
  slug: string
  lessonType?: string
  estimatedMinutes?: number
}
type Milestone = {title?: string; goal?: string}
type Module = {
  _id: string
  title: string
  summary?: string
  lessons?: Lesson[]
  milestone?: Milestone
}

export function ModuleAccordion({modules, courseSlug}: {modules: Module[]; courseSlug: string}) {
  const [open, setOpen] = useState<Record<number, boolean>>({0: true})

  return (
    <ol className="mt-5 space-y-3">
      {modules.map((m, i) => {
        const isOpen = !!open[i]
        return (
          <li
            key={m._id}
            className="overflow-hidden rounded-2xl border border-stone-200/80 bg-white/60 shadow-[0_1px_2px_rgba(0,0,0,0.03)] transition hover:border-stone-300 dark:border-stone-800 dark:bg-stone-900/40"
          >
            <button
              type="button"
              onClick={() => setOpen((o) => ({...o, [i]: !o[i]}))}
              aria-expanded={isOpen}
              className="flex w-full items-center gap-4 px-5 py-4 text-left transition hover:bg-teal-50/50 dark:hover:bg-teal-950/15"
            >
              <span className="flex h-9 w-9 flex-none items-center justify-center rounded-xl bg-teal-700/90 text-sm font-medium text-white">
                {i + 1}
              </span>
              <span className="min-w-0 flex-1">
                <span className="block font-medium text-stone-800 dark:text-stone-100">{m.title}</span>
                {m.summary && (
                  <span className="mt-0.5 block truncate font-serif text-sm text-stone-500 dark:text-stone-400">
                    {m.summary}
                  </span>
                )}
              </span>
              <span
                className={
                  'flex-none text-xl leading-none text-teal-600/80 transition-transform duration-300 ' +
                  (isOpen ? 'rotate-90' : '')
                }
                aria-hidden="true"
              >
                ›
              </span>
            </button>

            <div className={'collapsible ' + (isOpen ? 'open' : '')}>
              <div className="collapsible-inner">
                <div className="px-5 pb-5">
                  <ul className="space-y-1 border-t border-stone-100 pt-3 dark:border-stone-800">
                    {(m.lessons || []).map((les) => (
                      <li key={les._id}>
                        <Link
                          href={'/courses/' + courseSlug + '/' + les.slug}
                          className="group flex items-center justify-between rounded-lg px-2.5 py-2 text-sm transition hover:bg-teal-50/60 dark:hover:bg-teal-950/25"
                        >
                          <span className="flex items-center gap-2.5">
                            <span
                              className={
                                'rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide ' +
                                (les.lessonType === 'handsOn'
                                  ? 'bg-teal-100 text-teal-800 dark:bg-teal-950/50 dark:text-teal-300'
                                  : 'bg-stone-100 text-stone-600 dark:bg-stone-800 dark:text-stone-300')
                              }
                            >
                              {les.lessonType === 'handsOn' ? 'Hands-on' : 'Concept'}
                            </span>
                            <span className="text-stone-700 group-hover:text-teal-800 dark:text-stone-300 dark:group-hover:text-teal-300">
                              {les.title}
                            </span>
                          </span>
                          <span className="text-xs text-stone-400">{les.estimatedMinutes} min</span>
                        </Link>
                      </li>
                    ))}
                  </ul>
                  {m.milestone && (
                    <div className="mt-4 rounded-xl border border-teal-200/60 bg-teal-50/60 p-4 dark:border-teal-900/40 dark:bg-teal-950/15">
                      <p className="text-[11px] font-medium uppercase tracking-widest text-teal-700 dark:text-teal-400">
                        Build milestone
                      </p>
                      <p className="mt-1 text-sm font-medium text-stone-800 dark:text-stone-100">{m.milestone.title}</p>
                      <p className="mt-1 font-serif text-[0.95rem] leading-7 text-stone-600 dark:text-stone-400">
                        {m.milestone.goal}
                      </p>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </li>
        )
      })}
    </ol>
  )
}
