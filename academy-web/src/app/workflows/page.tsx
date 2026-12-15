import {getWorkflows} from '@/lib/content'
import {WorkflowCatalog} from '@/components/WorkflowCatalog'

export const metadata = {
  title: 'Workflows and tools',
  description: 'GitHub repos, agent skills and tools worth adding to your setup, each with setup steps and how to use it.',
}

export default function WorkflowsPage() {
  const entries = getWorkflows()
  return (
    <div className="animate-in">
      <h1 className="text-3xl font-medium tracking-tight text-stone-800 dark:text-stone-100">Workflows and tools</h1>
      <p className="mt-2 max-w-2xl font-serif text-lg leading-8 text-stone-600 dark:text-stone-400">
        Every GitHub repo, agent skill and tool from the daily digest, newest first. Open a card for why it helps,
        how to set it up and how to use it.
      </p>
      <WorkflowCatalog entries={entries} />
    </div>
  )
}
