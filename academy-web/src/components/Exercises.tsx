import type {Exercise} from '@/lib/types'
import {Markdown} from './Markdown'

export function Exercises({items}: {items: Exercise[]}) {
  return (
    <section className="mt-12 border-t border-stone-200/70 pt-8 dark:border-stone-800">
      <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Practice</h2>
      <ol className="mt-5 space-y-4">
        {items.map((ex, i) => (
          <li
            key={i}
            className="rounded-2xl border border-teal-200/60 bg-teal-50/40 p-5 dark:border-teal-900/40 dark:bg-teal-950/15"
          >
            <p className="text-[11px] font-medium uppercase tracking-widest text-teal-700 dark:text-teal-400">
              Exercise {i + 1}
            </p>
            <p className="mt-1 font-medium text-stone-800 dark:text-stone-100">{ex.title}</p>
            <div className="-my-3">
              <Markdown>{ex.prompt}</Markdown>
            </div>
            {ex.hint && (
              <details className="mt-3 text-sm">
                <summary className="cursor-pointer font-medium text-teal-700 dark:text-teal-400">Hint</summary>
                <div className="-my-3">
                  <Markdown>{ex.hint}</Markdown>
                </div>
              </details>
            )}
            {ex.solution && (
              <details className="mt-2 text-sm">
                <summary className="cursor-pointer font-medium text-teal-700 dark:text-teal-400">Solution</summary>
                <div className="-my-3">
                  <Markdown>{ex.solution}</Markdown>
                </div>
              </details>
            )}
          </li>
        ))}
      </ol>
    </section>
  )
}
