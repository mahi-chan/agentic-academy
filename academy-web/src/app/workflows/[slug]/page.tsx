import Link from 'next/link'
import {notFound} from 'next/navigation'
import {formatDate, getWorkflow, getWorkflows} from '@/lib/content'
import {Markdown} from '@/components/Markdown'
import {WorkflowCard} from '@/components/WorkflowCard'

type Params = {params: Promise<{slug: string}>}

export const dynamicParams = false

export function generateStaticParams() {
  const all = getWorkflows().map((w) => ({slug: w.slug}))
  // Static export refuses an empty list, so emit one placeholder until the first entry lands.
  return all.length ? all : [{slug: 'none'}]
}

export async function generateMetadata({params}: Params) {
  const {slug} = await params
  const w = getWorkflow(slug)
  return {title: w ? w.name : 'Workflows and tools', description: w?.description}
}

const FEATURED_AS = {githubPick: 'GitHub workflows and skills', repoOfTheDay: 'Repo of the day', tool: 'Tools to set up'}

function Section({title, children}: {title: string; children: React.ReactNode}) {
  return (
    <section className="mt-10">
      <h2 className="text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">{title}</h2>
      <div className="mt-2">{children}</div>
    </section>
  )
}

export default async function WorkflowPage({params}: Params) {
  const {slug} = await params
  const w = getWorkflow(slug)
  if (!w && slug === 'none')
    return (
      <p className="mx-auto max-w-3xl rounded-2xl border border-dashed border-stone-300 p-10 text-center text-sm text-stone-500 dark:border-stone-700">
        No workflows yet. The first ones arrive with tonight's digest.
      </p>
    )
  if (!w) notFound()

  const related = getWorkflows()
    .filter((x) => x.area === w.area && x.slug !== w.slug)
    .slice(0, 3)

  return (
    <article className="mx-auto max-w-3xl animate-in">
      <Link href="/workflows/" className="text-sm text-stone-500 hover:text-teal-700 dark:hover:text-teal-400">
        ← All workflows and tools
      </Link>

      <header className="mt-5 rounded-3xl border border-teal-200/70 bg-gradient-to-br from-teal-50/80 via-[#f4f3ee] to-[#f4f3ee] p-7 sm:p-9 dark:border-teal-900/40 dark:from-teal-950/25 dark:via-stone-900/20 dark:to-stone-900/20">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="rounded-full bg-teal-700 px-3 py-1 font-medium text-white dark:bg-teal-500 dark:text-stone-900">
            {w.area}
          </span>
          <span className="rounded-full bg-white/70 px-3 py-1 text-stone-600 dark:bg-stone-900/50 dark:text-stone-300">
            {w.kind === 'tool' ? w.category || 'Tool' : 'GitHub repo'}
            {w.pricing ? ` · ${w.pricing}` : ''}
          </span>
        </div>
        <h1 className="mt-4 break-words font-mono text-2xl font-medium tracking-tight text-stone-800 sm:text-3xl dark:text-stone-100">
          {w.name}
        </h1>
        <p className="mt-3 font-serif text-lg leading-8 text-stone-700 dark:text-stone-300">{w.description}</p>
        {w.tags.length > 0 && (
          <div className="mt-4 flex flex-wrap gap-1.5">
            {w.tags.map((t) => (
              <span
                key={t}
                className="rounded-full border border-teal-200/70 px-2.5 py-0.5 text-xs text-teal-800 dark:border-teal-900/50 dark:text-teal-300"
              >
                {t}
              </span>
            ))}
          </div>
        )}
        <div className="mt-6 flex flex-wrap items-center gap-3 text-sm">
          <a
            href={w.url}
            target="_blank"
            rel="noopener noreferrer"
            className="rounded-full bg-teal-700 px-4 py-2 font-medium text-white hover:bg-teal-800 dark:bg-teal-500 dark:text-stone-900 dark:hover:bg-teal-400"
          >
            {w.url.startsWith('https://github.com/') ? 'Open on GitHub' : 'Official site'} ↗
          </a>
          <nav className="flex gap-3 text-stone-600 dark:text-stone-400">
            <a href="#setup" className="hover:text-teal-700 dark:hover:text-teal-400">
              Setup
            </a>
            <a href="#usage" className="hover:text-teal-700 dark:hover:text-teal-400">
              Usage
            </a>
          </nav>
        </div>
      </header>

      <Section title="Why it's useful">
        <Markdown>{w.whyUseful}</Markdown>
      </Section>
      <div id="setup" className="scroll-mt-24">
        <Section title="Set it up">
          <Markdown>{w.setup}</Markdown>
        </Section>
      </div>
      <div id="usage" className="scroll-mt-24">
        <Section title="Use it">
          <Markdown>{w.usage}</Markdown>
        </Section>
      </div>
      {w.body.trim() && (
        <section className="mt-10">
          <Markdown>{w.body}</Markdown>
        </section>
      )}

      <p className="mt-10 border-t border-stone-200/70 pt-5 text-sm text-stone-500 dark:border-stone-800">
        {w.featuredOn ? (
          <>
            Featured in{' '}
            <Link
              href={'/digest/' + w.featuredOn + '/'}
              className="font-medium text-teal-700 underline underline-offset-2 dark:text-teal-400"
            >
              the digest of {formatDate(w.featuredOn)}
            </Link>
            {w.featuredAs ? ` under ${FEATURED_AS[w.featuredAs]}` : ''}.
          </>
        ) : (
          <>Added {formatDate(w.addedOn)}.</>
        )}
      </p>

      {related.length > 0 && (
        <section className="mt-10">
          <div className="mb-4 flex items-baseline justify-between">
            <h2 className="text-lg font-medium tracking-tight text-stone-800 dark:text-stone-100">More in {w.area}</h2>
            <Link
              href={'/workflows/#' + w.area.toLowerCase().replace(/\s+/g, '-')}
              className="text-sm font-medium text-teal-700 hover:text-teal-600 dark:text-teal-400"
            >
              See all →
            </Link>
          </div>
          <div className="grid gap-4 sm:grid-cols-3">
            {related.map((r) => (
              <WorkflowCard key={r.slug} entry={r} />
            ))}
          </div>
        </section>
      )}
    </article>
  )
}
