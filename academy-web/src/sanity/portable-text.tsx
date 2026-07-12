import {PortableText, type PortableTextComponents} from '@portabletext/react'

// A calm, soothing reading column: serif body on soft paper, muted teal
// section labels and callouts, and a gentle (not black) code surface.
const components: PortableTextComponents = {
  block: {
    normal: ({children}) => (
      <p className="my-5 font-serif text-[1.09rem] leading-[1.85] text-stone-700 dark:text-stone-300">
        {children}
      </p>
    ),
    h3: ({children}) => (
      <h3 className="mt-10 mb-3 text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">
        {children}
      </h3>
    ),
    h4: ({children}) => (
      <h4 className="mt-8 mb-2 text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
        {children}
      </h4>
    ),
    blockquote: ({children}) => (
      <blockquote className="my-6 rounded-r-xl border-l-4 border-teal-500/70 bg-teal-50/70 px-5 py-4 font-serif text-[1.05rem] leading-7 text-stone-700 dark:border-teal-600/60 dark:bg-teal-950/20 dark:text-stone-300">
        {children}
      </blockquote>
    ),
  },
  list: {
    bullet: ({children}) => <ul className="my-5 space-y-2.5">{children}</ul>,
    number: ({children}) => (
      <ol className="my-5 list-decimal space-y-2.5 pl-6 font-serif text-[1.05rem] leading-7 text-stone-700 marker:font-sans marker:text-sm marker:font-medium marker:text-teal-600 dark:text-stone-300">
        {children}
      </ol>
    ),
  },
  listItem: {
    bullet: ({children}) => (
      <li className="relative pl-7 font-serif text-[1.05rem] leading-7 text-stone-700 before:absolute before:left-0.5 before:top-[0.7rem] before:h-1.5 before:w-1.5 before:rounded-full before:bg-teal-500/80 dark:text-stone-300">
        {children}
      </li>
    ),
    number: ({children}) => <li className="pl-1">{children}</li>,
  },
  marks: {
    strong: ({children}) => <strong className="font-semibold text-stone-800 dark:text-stone-100">{children}</strong>,
    em: ({children}) => <em className="italic">{children}</em>,
    code: ({children}) => (
      <code className="rounded bg-teal-50 px-1.5 py-0.5 font-mono text-[0.88em] text-teal-800 dark:bg-teal-950/40 dark:text-teal-300">
        {children}
      </code>
    ),
    link: ({children, value}) => (
      <a
        href={value?.href}
        target="_blank"
        rel="noopener noreferrer"
        className="font-medium text-teal-700 underline underline-offset-2 hover:text-teal-600 dark:text-teal-400"
      >
        {children}
      </a>
    ),
  },
  types: {
    codeBlock: ({value}) => (
      <figure className="my-7 overflow-hidden rounded-xl border border-stone-700/60 bg-[#282c34] shadow-sm">
        <figcaption className="flex items-center justify-between border-b border-stone-700/50 bg-[#2d323b] px-4 py-2.5">
          <span className="flex items-center gap-2 text-xs text-stone-400">
            <span className="flex gap-1.5" aria-hidden="true">
              <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
              <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
              <span className="h-2.5 w-2.5 rounded-full bg-teal-600/70" />
            </span>
            <span className="ml-1.5 font-mono">{value?.filename || value?.language}</span>
          </span>
          <span className="text-[11px] uppercase tracking-widest text-stone-500">{value?.language}</span>
        </figcaption>
        <pre className="overflow-x-auto px-4 py-4 text-[0.85rem] leading-relaxed text-stone-200">
          <code className="font-mono">{value?.code}</code>
        </pre>
      </figure>
    ),
  },
}

export function Body({value}: {value: unknown}) {
  if (!value) return null
  return <PortableText value={value as never} components={components} />
}
