import ReactMarkdown, {type Components} from 'react-markdown'
import remarkGfm from 'remark-gfm'

// A calm reading column: serif body on soft paper, muted teal section labels,
// and a gentle code surface. Markdown comes from repo files (see CONTENT_GUIDE.md).
// Raw HTML in markdown is NOT rendered (react-markdown escapes it by default).

function CodeBlock({lang, title, code}: {lang: string; title?: string; code: string}) {
  return (
    <figure className="my-7 overflow-hidden rounded-xl border border-stone-700/60 bg-[#282c34] shadow-sm">
      <figcaption className="flex items-center justify-between border-b border-stone-700/50 bg-[#2d323b] px-4 py-2.5">
        <span className="flex items-center gap-2 text-xs text-stone-400">
          <span className="flex gap-1.5" aria-hidden="true">
            <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
            <span className="h-2.5 w-2.5 rounded-full bg-stone-600" />
            <span className="h-2.5 w-2.5 rounded-full bg-teal-600/70" />
          </span>
          <span className="ml-1.5 font-mono">{title || lang}</span>
        </span>
        <span className="text-[11px] uppercase tracking-widest text-stone-500">{lang}</span>
      </figcaption>
      <pre className="overflow-x-auto px-4 py-4 text-[0.85rem] leading-relaxed text-stone-200">
        <code className="font-mono">{code}</code>
      </pre>
    </figure>
  )
}

const components: Components = {
  p: ({children}) => (
    <p className="my-5 font-serif text-[1.09rem] leading-[1.85] text-stone-700 dark:text-stone-300">{children}</p>
  ),
  h1: ({children}) => (
    <h2 className="mt-10 mb-3 text-2xl font-medium tracking-tight text-stone-800 dark:text-stone-100">{children}</h2>
  ),
  h2: ({children}) => (
    <h2 className="mt-10 mb-3 text-xl font-medium tracking-tight text-stone-800 dark:text-stone-100">{children}</h2>
  ),
  h3: ({children}) => (
    <h3 className="mt-8 mb-2 text-xs font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
      {children}
    </h3>
  ),
  h4: ({children}) => (
    <h4 className="mt-6 mb-2 text-sm font-semibold text-stone-800 dark:text-stone-100">{children}</h4>
  ),
  blockquote: ({children}) => (
    <blockquote className="my-6 rounded-r-xl border-l-4 border-teal-500/70 bg-teal-50/70 px-5 py-1 font-serif text-[1.05rem] leading-7 text-stone-700 dark:border-teal-600/60 dark:bg-teal-950/20 dark:text-stone-300 [&>p]:my-3">
      {children}
    </blockquote>
  ),
  ul: ({children}) => (
    <ul className="md-ul my-5 space-y-2.5 font-serif text-[1.05rem] leading-7 text-stone-700 dark:text-stone-300">
      {children}
    </ul>
  ),
  ol: ({children}) => (
    <ol className="my-5 list-decimal space-y-2.5 pl-6 font-serif text-[1.05rem] leading-7 text-stone-700 marker:font-sans marker:text-sm marker:font-medium marker:text-teal-600 dark:text-stone-300">
      {children}
    </ol>
  ),
  li: ({children}) => <li className="pl-1 [&>p]:my-1">{children}</li>,
  strong: ({children}) => <strong className="font-semibold text-stone-800 dark:text-stone-100">{children}</strong>,
  em: ({children}) => <em className="italic">{children}</em>,
  a: ({children, href}) => (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      className="font-medium text-teal-700 underline underline-offset-2 hover:text-teal-600 dark:text-teal-400"
    >
      {children}
    </a>
  ),
  table: ({children}) => (
    <div className="my-6 overflow-x-auto rounded-xl border border-stone-200/80 dark:border-stone-800">
      <table className="w-full text-left text-sm">{children}</table>
    </div>
  ),
  th: ({children}) => (
    <th className="border-b border-stone-200 bg-stone-100/70 px-3 py-2 font-medium text-stone-700 dark:border-stone-800 dark:bg-stone-900/60 dark:text-stone-200">
      {children}
    </th>
  ),
  td: ({children}) => (
    <td className="border-b border-stone-100 px-3 py-2 align-top text-stone-700 dark:border-stone-800/70 dark:text-stone-300">
      {children}
    </td>
  ),
  hr: () => <hr className="my-10 border-stone-200 dark:border-stone-800" />,
  img: ({src, alt}) => (
    // eslint-disable-next-line @next/next/no-img-element
    <img src={typeof src === 'string' ? src : undefined} alt={alt || ''} className="my-6 rounded-xl" />
  ),
  pre: ({children}) => <>{children}</>,
  code: ({className, children, node}) => {
    const match = /language-([\w+-]+)/.exec(className || '')
    const text = String(children ?? '')
    const isBlock = Boolean(match) || text.includes('\n')
    if (!isBlock) {
      return (
        <code className="rounded bg-teal-50 px-1.5 py-0.5 font-mono text-[0.88em] text-teal-800 dark:bg-teal-950/40 dark:text-teal-300">
          {children}
        </code>
      )
    }
    const meta = String((node as any)?.data?.meta || '')
    const title = /title="([^"]+)"/.exec(meta)?.[1]
    return <CodeBlock lang={match?.[1] || 'text'} title={title} code={text.replace(/\n$/, '')} />
  },
}

export function Markdown({children}: {children?: string}) {
  if (!children || !children.trim()) return null
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
      {children}
    </ReactMarkdown>
  )
}
