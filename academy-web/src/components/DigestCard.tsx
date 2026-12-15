import Link from 'next/link'
import type {Digest} from '@/lib/types'
import {formatDate} from '@/lib/content'

export function DigestCard({digest, featured = false}: {digest: Digest; featured?: boolean}) {
  return (
    <Link
      href={'/digest/' + digest.date + '/'}
      className={
        'group block rounded-2xl border p-6 transition hover:border-amber-300 dark:hover:border-amber-800 ' +
        (featured
          ? 'border-amber-200/80 bg-gradient-to-br from-amber-50/80 to-white/60 dark:border-amber-900/40 dark:from-amber-950/20 dark:to-stone-900/30'
          : 'border-stone-200/80 bg-white/60 dark:border-stone-800 dark:bg-stone-900/30')
      }
    >
      <p className="text-xs font-medium uppercase tracking-[0.14em] text-amber-700 dark:text-amber-400">
        {featured ? "Today's digest · " : ''}
        {formatDate(digest.date)}
      </p>
      <h3 className="mt-2 text-lg font-medium tracking-tight text-stone-800 group-hover:text-amber-800 dark:text-stone-100 dark:group-hover:text-amber-300">
        {digest.title}
      </h3>
      <p className="mt-2 font-serif text-[0.98rem] leading-7 text-stone-600 dark:text-stone-400">{digest.summary}</p>
      <p className="mt-4 text-xs text-stone-500">
        {digest.githubPicks?.length ? `${digest.githubPicks.length} GitHub picks · ` : ''}
        {digest.news.length} updates{digest.repoOfTheDay ? ` · Repo of the day: ${digest.repoOfTheDay.name}` : ''} · {digest.tools.length} tools
      </p>
    </Link>
  )
}
