import type {Resource} from '@/lib/types'

export function ResourceList({items, title = 'Further reading'}: {items: Resource[]; title?: string}) {
  if (!items?.length) return null
  return (
    <section className="mt-10 border-t border-stone-200/70 pt-6 dark:border-stone-800">
      <h2 className="text-lg font-medium text-stone-800 dark:text-stone-100">{title}</h2>
      <ul className="mt-3 space-y-2">
        {items.map((r) => (
          <li key={r.url}>
            <a
              href={r.url}
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-start gap-3 rounded-xl border border-stone-200/70 p-3 transition hover:border-teal-300 dark:border-stone-800 dark:hover:border-teal-800"
            >
              <span className="rounded bg-teal-50 px-2 py-1 text-[10px] font-medium uppercase text-teal-800 dark:bg-teal-950/50 dark:text-teal-300">
                {r.type}
              </span>
              <span className="text-sm">
                <span className="font-medium text-stone-700 dark:text-stone-200">{r.title}</span>
                {r.source && <span className="text-stone-400"> · {r.source}</span>}
                {r.note && <span className="block text-stone-500">{r.note}</span>}
              </span>
            </a>
          </li>
        ))}
      </ul>
    </section>
  )
}
