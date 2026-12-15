import Link from 'next/link'
import type {CatalogEntry} from '@/lib/types'

// Compact card for one catalog entry. The full explanation and setup steps
// live on the entry's own page, so a grid of these stays easy to scan.
export function WorkflowCard({entry, badge}: {entry: CatalogEntry; badge?: string}) {
  return (
    <Link
      href={'/workflows/' + entry.slug + '/'}
      className="group relative flex flex-col overflow-hidden rounded-2xl border border-stone-200/80 bg-white/70 p-5 shadow-[0_1px_2px_rgba(0,0,0,0.03)] transition duration-200 hover:-translate-y-1 hover:border-teal-300 hover:shadow-[0_10px_30px_rgba(15,118,110,0.10)] dark:border-stone-800 dark:bg-stone-900/40 dark:hover:border-teal-800"
    >
      <span
        className="absolute inset-x-0 top-0 h-0.5 origin-left scale-x-0 bg-teal-600 transition-transform duration-300 group-hover:scale-x-100"
        aria-hidden="true"
      />
      <div className="flex items-center justify-between gap-2">
        <span className="rounded-full bg-teal-50 px-3 py-1 text-xs font-medium text-teal-800 dark:bg-teal-950/40 dark:text-teal-300">
          {entry.area}
        </span>
        <span className="text-xs text-stone-400">
          {badge || (entry.kind === 'tool' ? entry.category || 'Tool' : 'GitHub repo')}
        </span>
      </div>
      <h3 className="mt-3 break-words font-mono text-[0.98rem] font-medium text-stone-800 group-hover:text-teal-800 dark:text-stone-100 dark:group-hover:text-teal-300">
        {entry.name}
      </h3>
      <p className="mt-2 line-clamp-3 flex-1 font-serif text-[0.96rem] leading-6 text-stone-600 dark:text-stone-400">
        {entry.description}
      </p>
      <div className="mt-4 flex items-center gap-2 text-xs text-stone-500">
        {entry.tags.slice(0, 3).map((t) => (
          <span key={t} className="rounded-full border border-stone-200 px-2 py-0.5 dark:border-stone-700">
            {t}
          </span>
        ))}
        <span className="ml-auto shrink-0 font-medium text-teal-700 transition group-hover:translate-x-0.5 dark:text-teal-400">
          Set up →
        </span>
      </div>
    </Link>
  )
}
