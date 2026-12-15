'use client'

import {useState} from 'react'
import Link from 'next/link'
import type {Module} from '@/lib/types'

type LessonInfo = {slug: string; title: string; type: string; estimatedMinutes: number}
type ModuleView = Module & {lessonInfo: LessonInfo[]}

const TYPE_LABEL: Record<string, string> = {handsOn: 'Hands-on', concept: 'Concept', assessment: 'Assessment'}

export function ModuleAccordion({modules, courseSlug}: {modules: ModuleView[]; courseSlug: string}) {
  const [open, setOpen] = useState<Record<number, boolean>>({0: true})

  return (
    <ol className="mt-5 space-y-3">
      {modules.map((m, i) => {
        const isOpen = !!open[i]
        return (
          <li
            key={m.slug}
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
                    {m.lessonInfo.map((les) => (
                      <li key={les.slug}>
                        <Link
                          href={'/courses/' + courseSlug + '/' + les.slug + '/'}
                          className="group flex items-center justify-between gap-3 rounded-lg px-2.5 py-2 text-sm transition hover:bg-teal-50/60 dark:hover:bg-teal-950/25"
                        >
                          <span className="flex items-center gap-2.5">
                            <span
                              className={
                                'flex-none rounded px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wide ' +
                                (les.type === 'handsOn'
                                  ? 'bg-teal-100 text-teal-800 dark:bg-teal-950/50 dark:text-teal-300'
                                  : les.type === 'assessment'
                                    ? 'bg-amber-100 text-amber-800 dark:bg-amber-950/50 dark:text-amber-300'
                                    : 'bg-stone-100 text-stone-600 dark:bg-stone-800 dark:text-stone-300')
                              }
                            >
                              {TYPE_LABEL[les.type] || 'Concept'}
                            </span>
                            <span className="text-stone-700 group-hover:text-teal-800 dark:text-stone-300 dark:group-hover:text-teal-300">
                              {les.title}
                            </span>
                          </span>
                          <span className="flex-none text-xs text-stone-400">{les.estimatedMinutes} min</span>
                        </Link>
                      </li>
                    ))}
                  </ul>
                  {m.milestone && (
                    <div className="mt-4 rounded-xl border border-teal-200/60 bg-teal-50/60 p-4 dark:border-teal-900/40 dark:bg-teal-950/15">
                      <p className="text-[11px] font-medium uppercase tracking-widest text-teal-700 dark:text-teal-400">
                        Project milestone
                      </p>
                      <p className="mt-1 text-sm font-medium text-stone-800 dark:text-stone-100">{m.milestone.title}</p>
                      <p className="mt-1 font-serif text-[0.95rem] leading-7 text-stone-600 dark:text-stone-400">
                        {m.milestone.goal}
                      </p>
                      {m.milestone.deliverable && (
                        <p className="mt-2 text-sm text-stone-600 dark:text-stone-400">
                          <span className="font-medium text-stone-700 dark:text-stone-300">Deliverable: </span>
                          {m.milestone.deliverable}
                        </p>
                      )}
                      <Link
                        href={'/courses/' + courseSlug + '/#milestone-' + (i + 1)}
                        className="mt-2 inline-flex text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
                      >
                        Tasks, starter code and solution →
                      </Link>
                      {m.milestone.acceptanceCriteria && m.milestone.acceptanceCriteria.length > 0 && (
                        <ul className="mt-2 space-y-1">
                          {m.milestone.acceptanceCriteria.map((a) => (
                            <li key={a} className="flex gap-2 text-sm text-stone-600 dark:text-stone-400">
                              <span className="text-teal-600">✓</span>
                              {a}
                            </li>
                          ))}
                        </ul>
                      )}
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
