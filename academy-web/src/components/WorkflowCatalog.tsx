'use client'

import {useEffect, useState} from 'react'
import type {CatalogEntry, WorkflowArea} from '@/lib/types'
import {WorkflowCard} from './WorkflowCard'

const AREAS: WorkflowArea[] = ['AI', 'Agentic AI', 'Data science', 'CSE']
const KINDS = [
  {id: 'all', label: 'Repos and tools'},
  {id: 'repo', label: 'GitHub repos'},
  {id: 'tool', label: 'Tools'},
] as const
const hashOf = (a: string) => a.toLowerCase().replace(/\s+/g, '-')

// Filterable grid of catalog cards. The area filter is kept in the URL hash
// (for example /workflows/#agentic-ai) so a filtered view can be shared.
export function WorkflowCatalog({entries}: {entries: CatalogEntry[]}) {
  const [area, setArea] = useState<WorkflowArea | 'all'>('all')
  const [kind, setKind] = useState<'all' | 'repo' | 'tool'>('all')

  useEffect(() => {
    const h = window.location.hash.slice(1)
    const match = AREAS.find((a) => hashOf(a) === h)
    if (match) setArea(match)
  }, [])

  const pickArea = (a: WorkflowArea | 'all') => {
    setArea(a)
    history.replaceState(null, '', a === 'all' ? window.location.pathname : '#' + hashOf(a))
  }

  const shown = entries.filter((e) => (area === 'all' || e.area === area) && (kind === 'all' || e.kind === kind))
  const chip = (active: boolean) =>
    'rounded-full border px-3.5 py-1.5 text-sm transition ' +
    (active
      ? 'border-teal-700 bg-teal-700 text-white dark:border-teal-500 dark:bg-teal-500 dark:text-stone-900'
      : 'border-stone-300 bg-white/60 text-stone-700 hover:border-teal-400 hover:text-teal-800 dark:border-stone-700 dark:bg-stone-900/40 dark:text-stone-300')

  return (
    <div>
      <div className="mt-6 flex flex-wrap gap-2" role="group" aria-label="Filter by area">
        <button type="button" className={chip(area === 'all')} aria-pressed={area === 'all'} onClick={() => pickArea('all')}>
          All <span className="opacity-70">{entries.length}</span>
        </button>
        {AREAS.map((a) => {
          const n = entries.filter((e) => e.area === a).length
          return (
            <button key={a} type="button" className={chip(area === a)} aria-pressed={area === a} onClick={() => pickArea(a)}>
              {a} <span className="opacity-70">{n}</span>
            </button>
          )
        })}
      </div>
      <div className="mt-3 flex flex-wrap gap-4 text-sm" role="group" aria-label="Filter by kind">
        {KINDS.map((k) => (
          <button
            key={k.id}
            type="button"
            aria-pressed={kind === k.id}
            onClick={() => setKind(k.id)}
            className={
              'underline-offset-4 transition ' +
              (kind === k.id
                ? 'font-medium text-teal-800 underline dark:text-teal-300'
                : 'text-stone-500 hover:text-teal-700 dark:hover:text-teal-400')
            }
          >
            {k.label}
          </button>
        ))}
      </div>
      {shown.length === 0 ? (
        <p className="mt-8 rounded-2xl border border-dashed border-stone-300 p-10 text-center text-sm text-stone-500 dark:border-stone-700">
          Nothing here yet for this filter. New picks arrive with every night's digest.
        </p>
      ) : (
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {shown.map((e) => (
            <WorkflowCard key={e.slug} entry={e} />
          ))}
        </div>
      )}
    </div>
  )
}
