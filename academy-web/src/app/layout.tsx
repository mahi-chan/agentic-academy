import './globals.css'
import type {Metadata} from 'next'
import Link from 'next/link'
import {SanityLive} from '@/sanity/live'

export const metadata: Metadata = {
  title: {default: 'Agentic Academy', template: '%s · Agentic Academy'},
  description: 'A multi-course platform where every course is learned by building a real project.',
}

export default async function RootLayout({children}: {children: React.ReactNode}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#f4f3ee] text-stone-700 antialiased dark:bg-[#161719] dark:text-stone-300">
        <header className="sticky top-0 z-40 border-b border-stone-200/70 bg-[#f4f3ee]/85 backdrop-blur dark:border-stone-800/70 dark:bg-[#161719]/85">
          <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-4">
            <Link href="/" className="flex items-center gap-2.5 font-medium text-stone-800 dark:text-stone-100">
              <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-teal-700/90 text-sm text-white">
                A
              </span>
              <span>Agentic Academy</span>
            </Link>
            <span className="text-sm text-stone-400">Learn by building</span>
          </div>
        </header>
        <main className="mx-auto max-w-5xl px-6 py-10">{children}</main>
        <SanityLive />
      </body>
    </html>
  )
}
