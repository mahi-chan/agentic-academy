import './globals.css'
import type {Metadata} from 'next'
import Link from 'next/link'

export const metadata: Metadata = {
  title: {default: 'Agentic Academy', template: '%s · Agentic Academy'},
  description:
    'Full AI and data science courses you learn by building, plus a daily digest of tech news, a repo of the day and tools worth setting up.',
}

const NAV = [
  {href: '/courses/', label: 'Courses'},
  {href: '/workflows/', label: 'Workflows'},
  {href: '/digest/', label: 'Daily digest'},
]

export default function RootLayout({children}: {children: React.ReactNode}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#f4f3ee] text-stone-700 antialiased dark:bg-[#161719] dark:text-stone-300">
        <header className="sticky top-0 z-40 border-b border-stone-200/70 bg-[#f4f3ee]/85 backdrop-blur dark:border-stone-800/70 dark:bg-[#161719]/85">
          <div className="mx-auto flex max-w-5xl items-center justify-between gap-4 px-6 py-4">
            <Link href="/" className="flex items-center gap-2.5 font-medium text-stone-800 dark:text-stone-100">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-700/90 text-sm text-white">
                A
              </span>
              <span className="hidden sm:inline">Agentic Academy</span>
            </Link>
            <nav className="flex items-center gap-1 text-sm">
              {NAV.map((n) => (
                <Link
                  key={n.href}
                  href={n.href}
                  className="rounded-full px-3 py-1.5 text-stone-600 transition hover:bg-teal-50 hover:text-teal-800 dark:text-stone-300 dark:hover:bg-teal-950/30 dark:hover:text-teal-300"
                >
                  {n.label}
                </Link>
              ))}
            </nav>
          </div>
        </header>
        <main className="mx-auto max-w-5xl px-6 py-10">{children}</main>
        <footer className="mx-auto max-w-5xl px-6 pb-10 text-xs text-stone-400">
          New course and digest every night after 11 PM (Dhaka time).
        </footer>
      </body>
    </html>
  )
}
