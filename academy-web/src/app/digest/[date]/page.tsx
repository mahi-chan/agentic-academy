import Link from 'next/link'
import {notFound} from 'next/navigation'
import {formatDate, getDigest, getDigests} from '@/lib/content'
import {Markdown} from '@/components/Markdown'
import {WorkflowCard} from '@/components/WorkflowCard'

type Params = {params: Promise<{date: string}>}

export const dynamicParams = false

export function generateStaticParams() {
  const dates = getDigests().map((d) => ({date: d.date}))
  // Static export refuses an empty list, so emit one placeholder page until the first digest lands.
  return dates.length ? dates : [{date: 'none'}]
}

export async function generateMetadata({params}: Params) {
  const {date} = await params
  const d = getDigest(date)
  return {title: d ? `${d.title} · ${date}` : 'Daily digest', description: d?.summary}
}

function Label({children}: {children: React.ReactNode}) {
  return (
    <p className="text-xs font-medium uppercase tracking-[0.14em] text-amber-700 dark:text-amber-400">{children}</p>
  )
}

function SourceLink({href, children}: {href: string; children: React.ReactNode}) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="text-sm font-medium text-teal-700 underline underline-offset-2 hover:text-teal-600 dark:text-teal-400"
    >
      {children}
    </a>
  )
}

export default async function DigestPage({params}: Params) {
  const {date} = await params
  const d = getDigest(date)
  if (!d && date === 'none')
    return (
      <p className="mx-auto max-w-3xl rounded-2xl border border-dashed border-stone-300 p-10 text-center text-sm text-stone-500 dark:border-stone-700">
        No digest yet. The first one arrives tonight after 11 PM.
      </p>
    )
  if (!d) notFound()

  const all = getDigests()
  const idx = all.findIndex((x) => x.date === date)
  const newer = idx > 0 ? all[idx - 1] : null
  const older = idx < all.length - 1 ? all[idx + 1] : null
  const categories = Array.from(new Set(d.news.map((n) => n.category)))

  return (
    <article className="mx-auto max-w-3xl animate-in">
      <Link href="/digest/" className="text-sm text-stone-500 hover:text-teal-700 dark:hover:text-teal-400">
        ← All digests
      </Link>

      <header className="mt-5 rounded-3xl border border-amber-200/70 bg-gradient-to-br from-amber-50/80 via-[#f4f3ee] to-[#f4f3ee] p-7 sm:p-9 dark:border-amber-900/40 dark:from-amber-950/20 dark:via-stone-900/20 dark:to-stone-900/20">
        <Label>Daily digest · {formatDate(d.date)}</Label>
        <h1 className="mt-2 text-3xl font-medium tracking-tight text-stone-800 sm:text-4xl dark:text-stone-100">
          {d.title}
        </h1>
        <p className="mt-3 font-serif text-lg leading-8 text-stone-700 dark:text-stone-300">{d.summary}</p>
        <nav className="mt-5 flex flex-wrap gap-2 text-xs">
          {[
            ...(d.githubPicks.length ? [['#github', 'GitHub workflows and skills']] : []),
            ['#news', 'Latest updates'],
            ...(d.repoOfTheDay ? [['#repo', 'Repo of the day']] : []),
            ...(d.tools.length ? [['#tools', 'Tools']] : []),
            ...(d.workflow ? [['#workflow', 'Workflow']] : []),
          ].map(([href, label]) => (
            <a
              key={href}
              href={href}
              className="rounded-full bg-white/70 px-3 py-1 text-stone-700 hover:text-amber-800 dark:bg-stone-900/50 dark:text-stone-300"
            >
              {label}
            </a>
          ))}
        </nav>
      </header>

      {d.githubPicks.length > 0 && (
        <section id="github" className="mt-12 scroll-mt-24">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">
              GitHub workflows and skills
            </h2>
            <Link href="/workflows/" className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400">
              Full catalog →
            </Link>
          </div>
          <p className="mt-2 font-serif text-[1.02rem] leading-7 text-stone-600 dark:text-stone-400">
            Today's repositories across AI, agentic AI, data science and computer science. Open a card for setup steps
            and how to use it.
          </p>
          <div className="mt-5 grid gap-4 sm:grid-cols-2">
            {d.githubPicks.map((g) => (
              <WorkflowCard key={g.slug} entry={g} />
            ))}
          </div>
        </section>
      )}

      <section id="news" className="mt-12 scroll-mt-24">
        <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Latest updates</h2>
        {categories.map((cat) => (
          <div key={cat} className="mt-6">
            <Label>{cat}</Label>
            <ul className="mt-3 space-y-3">
              {d.news
                .filter((n) => n.category === cat)
                .map((n) => (
                  <li
                    key={n.url}
                    className="rounded-2xl border border-stone-200/70 bg-white/60 p-5 dark:border-stone-800 dark:bg-stone-900/30"
                  >
                    <p className="font-medium text-stone-800 dark:text-stone-100">{n.title}</p>
                    <p className="mt-1 font-serif text-[1.02rem] leading-7 text-stone-600 dark:text-stone-400">
                      {n.summary}
                    </p>
                    <p className="mt-2">
                      <SourceLink href={n.url}>{n.source}</SourceLink>
                    </p>
                  </li>
                ))}
            </ul>
          </div>
        ))}
      </section>

      {d.repoOfTheDay && (
        <section id="repo" className="mt-14 scroll-mt-24">
          <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Repo of the day</h2>
          <Link
            href={'/workflows/' + d.repoOfTheDay.slug + '/'}
            className="group mt-5 block rounded-2xl border border-teal-200/70 bg-teal-50/40 p-6 transition hover:border-teal-400 dark:border-teal-900/50 dark:bg-teal-950/15"
          >
            <Label>{d.repoOfTheDay.area}</Label>
            <p className="mt-1 font-mono text-lg font-medium text-teal-800 dark:text-teal-300">{d.repoOfTheDay.name}</p>
            <p className="mt-2 font-serif text-[1.05rem] leading-7 text-stone-700 dark:text-stone-300">
              {d.repoOfTheDay.description}
            </p>
            <p className="mt-4 text-sm font-medium text-teal-700 transition group-hover:translate-x-0.5 dark:text-teal-400">
              Why it matters, setup and usage →
            </p>
          </Link>
        </section>
      )}

      {d.tools.length > 0 && (
        <section id="tools" className="mt-14 scroll-mt-24">
          <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Tools to set up</h2>
          <div className="mt-5 grid gap-4 sm:grid-cols-2">
            {d.tools.map((t) => (
              <WorkflowCard key={t.slug} entry={t} />
            ))}
          </div>
        </section>
      )}

      {d.workflow && (
        <section id="workflow" className="mt-14 scroll-mt-24">
          <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">
            Workflow of the day: {d.workflow.title}
          </h2>
          <p className="mt-2 font-serif text-[1.05rem] leading-7 text-stone-600 dark:text-stone-400">
            {d.workflow.summary}
          </p>
          <Markdown>{d.workflow.steps}</Markdown>
          {d.workflow.links && d.workflow.links.length > 0 && (
            <ul className="mt-2 space-y-1">
              {d.workflow.links.map((l) => (
                <li key={l.url}>
                  <SourceLink href={l.url}>{l.title}</SourceLink>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}

      {d.body.trim() && (
        <section className="mt-12">
          <Markdown>{d.body}</Markdown>
        </section>
      )}

      <nav className="mt-14 grid gap-3 border-t border-stone-200/70 pt-6 sm:grid-cols-2 dark:border-stone-800">
        {older ? (
          <Link
            href={'/digest/' + older.date + '/'}
            className="rounded-2xl border border-stone-200/70 bg-white/60 p-4 text-sm hover:border-amber-300 dark:border-stone-800 dark:bg-stone-900/30"
          >
            <span className="text-xs text-stone-400">← Earlier</span>
            <span className="mt-1 block font-medium text-stone-700 dark:text-stone-200">{formatDate(older.date)}</span>
          </Link>
        ) : (
          <span className="hidden sm:block" />
        )}
        {newer && (
          <Link
            href={'/digest/' + newer.date + '/'}
            className="rounded-2xl border border-stone-200/70 bg-white/60 p-4 text-right text-sm hover:border-amber-300 dark:border-stone-800 dark:bg-stone-900/30"
          >
            <span className="text-xs text-stone-400">Later →</span>
            <span className="mt-1 block font-medium text-stone-700 dark:text-stone-200">{formatDate(newer.date)}</span>
          </Link>
        )}
      </nav>
    </article>
  )
}
