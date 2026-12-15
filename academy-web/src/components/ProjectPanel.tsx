import {Markdown} from '@/components/Markdown'
import type {Capstone, Module, Project} from '@/lib/types'

function Label({children}: {children: React.ReactNode}) {
  return (
    <p className="text-[11px] font-medium uppercase tracking-widest text-teal-700 dark:text-teal-400">{children}</p>
  )
}

function Fold({summary, children}: {summary: string; children: React.ReactNode}) {
  return (
    <details className="group mt-3 rounded-xl border border-stone-200/70 bg-white/70 dark:border-stone-800 dark:bg-stone-900/40">
      <summary className="cursor-pointer select-none list-none px-4 py-2.5 text-sm font-medium text-teal-800 marker:hidden hover:text-teal-600 dark:text-teal-300">
        <span className="mr-1.5 inline-block transition group-open:rotate-90" aria-hidden="true">
          ›
        </span>
        {summary}
      </summary>
      <div className="border-t border-stone-200/70 px-4 pb-2 dark:border-stone-800">{children}</div>
    </details>
  )
}

// The build-along project: shown up front on the course page, with every
// module's milestone as one step and the capstone as the finish line.
export function ProjectPanel({project, modules, capstone}: {project: Project; modules: Module[]; capstone: Capstone}) {
  return (
    <section id="project" className="mt-10 scroll-mt-20">
      <div className="rounded-3xl border border-teal-200/70 bg-teal-50/60 p-6 sm:p-7 dark:border-teal-900/50 dark:bg-teal-950/15">
        <Label>Your build-along project</Label>
        <h2 className="mt-1.5 text-2xl font-medium tracking-tight text-stone-800 dark:text-stone-100">{project.title}</h2>
        <p className="mt-2 font-serif text-[1.02rem] leading-7 text-stone-700 dark:text-stone-300">{project.summary}</p>
        <div className="mt-4">
          <Label>What you will build</Label>
          <ul className="mt-2 space-y-1.5">
            {project.whatYouBuild.map((w) => (
              <li key={w} className="flex gap-2 text-sm text-stone-700 dark:text-stone-300">
                <span className="text-teal-600">✓</span>
                {w}
              </li>
            ))}
          </ul>
        </div>
        <Fold summary="Set up the project folder">
          <Markdown>{project.setup}</Markdown>
        </Fold>
        <p className="mt-4 font-serif text-[0.95rem] leading-7 text-stone-600 dark:text-stone-400">
          <span className="font-medium text-stone-700 dark:text-stone-300">At the end: </span>
          {project.finalResult}
        </p>
      </div>

      <ol className="relative mt-6 space-y-5 border-l-2 border-teal-200/80 pl-6 dark:border-teal-900/60">
        {modules.map((m, i) =>
          m.milestone ? (
            <li key={m.slug} id={'milestone-' + (i + 1)} className="relative scroll-mt-20">
              <span className="absolute -left-[2.15rem] top-0.5 flex h-7 w-7 items-center justify-center rounded-full bg-teal-700 text-xs font-medium text-white">
                {i + 1}
              </span>
              <p className="text-xs text-stone-500">After module {i + 1}: {m.title}</p>
              <h3 className="mt-0.5 font-medium text-stone-800 dark:text-stone-100">{m.milestone.title}</h3>
              <p className="mt-1 font-serif text-[0.98rem] leading-7 text-stone-600 dark:text-stone-400">{m.milestone.goal}</p>
              {m.milestone.tasks && m.milestone.tasks.length > 0 && (
                <>
                  <div className="mt-3">
                    <Label>Tasks</Label>
                  </div>
                  <ol className="mt-1.5 list-decimal space-y-1 pl-5 text-sm leading-6 text-stone-700 dark:text-stone-300">
                    {m.milestone.tasks.map((t) => (
                      <li key={t}>{t}</li>
                    ))}
                  </ol>
                </>
              )}
              {m.milestone.starterCode && (
                <Fold summary="Starter code">
                  <Markdown>{m.milestone.starterCode}</Markdown>
                </Fold>
              )}
              {m.milestone.expectedOutput && (
                <Fold summary="What a working result looks like">
                  <Markdown>{m.milestone.expectedOutput}</Markdown>
                  {m.milestone.acceptanceCriteria && m.milestone.acceptanceCriteria.length > 0 && (
                    <ul className="mb-3 space-y-1">
                      {m.milestone.acceptanceCriteria.map((a) => (
                        <li key={a} className="flex gap-2 text-sm text-stone-600 dark:text-stone-400">
                          <span className="text-teal-600">✓</span>
                          {a}
                        </li>
                      ))}
                    </ul>
                  )}
                </Fold>
              )}
              {m.milestone.solution && (
                <Fold summary="Checkpoint solution (try it yourself first)">
                  <Markdown>{m.milestone.solution}</Markdown>
                </Fold>
              )}
            </li>
          ) : null,
        )}
        <li id="capstone" className="relative scroll-mt-20">
          <span className="absolute -left-[2.15rem] top-0.5 flex h-7 w-7 items-center justify-center rounded-full bg-amber-500 text-xs font-medium text-white">
            ★
          </span>
          <p className="text-xs text-stone-500">Finish line: capstone</p>
          <h3 className="mt-0.5 font-medium text-stone-800 dark:text-stone-100">{capstone.title}</h3>
          {capstone.tagline && (
            <p className="mt-1 font-serif text-[0.98rem] leading-7 text-stone-600 dark:text-stone-400">{capstone.tagline}</p>
          )}
          <p className="mt-2 font-serif text-[0.98rem] leading-7 text-stone-700 dark:text-stone-300">
            {capstone.problemStatement}
          </p>
          {capstone.overview && <Markdown>{capstone.overview}</Markdown>}
          {capstone.successCriteria && capstone.successCriteria.length > 0 && (
            <>
              <div className="mt-3">
                <Label>Done when</Label>
              </div>
              <ul className="mt-2 space-y-1.5">
                {capstone.successCriteria.map((s) => (
                  <li key={s} className="flex gap-2 text-sm text-stone-700 dark:text-stone-300">
                    <span className="text-teal-600">✓</span>
                    {s}
                  </li>
                ))}
              </ul>
            </>
          )}
          {capstone.finalDeliverable && <Markdown>{capstone.finalDeliverable}</Markdown>}
        </li>
      </ol>
    </section>
  )
}
