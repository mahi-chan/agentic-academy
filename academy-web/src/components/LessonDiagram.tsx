// Soft, soothing inline diagrams that visualize the key idea of a lesson.
// Rendered above the lesson body when the lesson slug matches one below.
// Colours are muted teal + warm gray so they read calmly on the paper canvas.

const TEAL = '#0f766e'
const TEAL_FILL = 'rgba(15,118,110,0.09)'
const EDGE = '#a8a29e'
const INK = '#57534e'

function Arrow({id}: {id: string}) {
  return (
    <marker id={id} markerWidth="9" markerHeight="9" refX="7" refY="3" orient="auto">
      <path d="M0,0 L7,3 L0,6 Z" fill={EDGE} />
    </marker>
  )
}

function Node({x, y, w, label, sub}: {x: number; y: number; w: number; label: string; sub?: string}) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={sub ? 46 : 34} rx="9" fill={TEAL_FILL} stroke={TEAL} strokeWidth="1.2" />
      <text x={x + w / 2} y={sub ? y + 20 : y + 21} textAnchor="middle" fontSize="13" fontWeight="500" fill={TEAL}>
        {label}
      </text>
      {sub && (
        <text x={x + w / 2} y={y + 36} textAnchor="middle" fontSize="10.5" fill={INK}>
          {sub}
        </text>
      )}
    </g>
  )
}

function Frame({title, children}: {title: string; children: React.ReactNode}) {
  return (
    <figure className="my-7 rounded-2xl border border-stone-200/70 bg-white/60 p-4 dark:border-stone-800 dark:bg-stone-900/30">
      <figcaption className="mb-1 text-[11px] font-medium uppercase tracking-[0.14em] text-teal-700 dark:text-teal-400">
        {title}
      </figcaption>
      {children}
    </figure>
  )
}

function AgentLoop() {
  return (
    <Frame title="The agent loop">
      <svg viewBox="0 0 620 150" width="100%" role="img" aria-label="Goal feeds the model, which calls a tool, observes the result, and loops until done.">
        <defs><Arrow id="a1" /></defs>
        <Node x={16} y={54} w={78} label="Goal" />
        <Node x={150} y={54} w={120} label="Model decides" />
        <Node x={318} y={54} w={104} label="Run tool" />
        <Node x={470} y={54} w={116} label="Observe result" />
        <line x1="96" y1="71" x2="146" y2="71" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a1)" />
        <line x1="272" y1="71" x2="314" y2="71" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a1)" />
        <line x1="424" y1="71" x2="466" y2="71" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a1)" />
        <path d="M528 88 C528 128, 210 128, 210 92" fill="none" stroke={EDGE} strokeWidth="1.4" strokeDasharray="4 4" markerEnd="url(#a1)" />
        <text x="360" y="122" textAnchor="middle" fontSize="11" fill={INK}>loop until the goal is met</text>
      </svg>
    </Frame>
  )
}

function ToolLoop() {
  return (
    <Frame title="Read, act, observe">
      <svg viewBox="0 0 620 150" width="100%" role="img" aria-label="The agent calls a tool against the repository and feeds the result back as an observation.">
        <defs><Arrow id="a2" /></defs>
        <Node x={40} y={54} w={110} label="Agent" sub="decides next step" />
        <Node x={250} y={54} w={120} label="Tool call" sub="read / search / test" />
        <Node x={470} y={54} w={110} label="Repository" sub="ground truth" />
        <line x1="152" y1="71" x2="246" y2="71" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a2)" />
        <line x1="372" y1="71" x2="466" y2="71" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a2)" />
        <path d="M470 96 C360 132, 200 132, 96 96" fill="none" stroke={EDGE} strokeWidth="1.4" strokeDasharray="4 4" markerEnd="url(#a2)" />
        <text x="300" y="126" textAnchor="middle" fontSize="11" fill={INK}>result returns as an observation</text>
      </svg>
    </Frame>
  )
}

function RagPipeline() {
  return (
    <Frame title="Retrieval pipeline">
      <svg viewBox="0 0 620 130" width="100%" role="img" aria-label="A query is embedded, matched against the vector store, and the top chunks are given to the model to answer.">
        <defs><Arrow id="a3" /></defs>
        <Node x={12} y={48} w={84} label="Question" />
        <Node x={126} y={48} w={78} label="Embed" />
        <Node x={234} y={48} w={110} label="Vector store" />
        <Node x={374} y={48} w={110} label="Top-k chunks" />
        <Node x={514} y={48} w={92} label="Answer" />
        <line x1="98" y1="65" x2="122" y2="65" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a3)" />
        <line x1="206" y1="65" x2="230" y2="65" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a3)" />
        <line x1="346" y1="65" x2="370" y2="65" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a3)" />
        <line x1="486" y1="65" x2="510" y2="65" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a3)" />
      </svg>
    </Frame>
  )
}

function MultiAgentGraph() {
  return (
    <Frame title="Planner → coder → reviewer">
      <svg viewBox="0 0 620 150" width="100%" role="img" aria-label="A planner hands work to a coder, a reviewer checks it and either loops back to the coder or finishes.">
        <defs><Arrow id="a4" /></defs>
        <Node x={30} y={52} w={104} label="Planner" />
        <Node x={214} y={52} w={104} label="Coder" />
        <Node x={398} y={52} w={116} label="Reviewer" />
        <rect x={556} y={57} width="48" height="34" rx="9" fill="rgba(87,83,78,0.08)" stroke={INK} strokeWidth="1.1" />
        <text x="580" y="78" textAnchor="middle" fontSize="12" fill={INK}>Done</text>
        <line x1="136" y1="69" x2="210" y2="69" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a4)" />
        <line x1="320" y1="69" x2="394" y2="69" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a4)" />
        <line x1="516" y1="69" x2="552" y2="69" stroke={EDGE} strokeWidth="1.4" markerEnd="url(#a4)" />
        <path d="M456 88 C456 128, 266 128, 266 92" fill="none" stroke={TEAL} strokeWidth="1.4" strokeDasharray="4 4" markerEnd="url(#a4)" />
        <text x="360" y="122" textAnchor="middle" fontSize="11" fill={TEAL}>changes requested → loop</text>
      </svg>
    </Frame>
  )
}

const MAP: Record<string, () => React.ReactElement> = {
  'why-agents': AgentLoop,
  'first-repo-qa-call': AgentLoop,
  'agent-computer-interface': ToolLoop,
  'implement-codebase-tools': ToolLoop,
  'semantic-retrieval-for-code': RagPipeline,
  'index-repo-embeddings': RagPipeline,
  'modeling-code-as-a-graph': RagPipeline,
  'decomposing-work-across-agents': MultiAgentGraph,
  'planner-coder-reviewer': MultiAgentGraph,
}

export function LessonDiagram({slug}: {slug: string}) {
  const Comp = MAP[slug]
  return Comp ? <Comp /> : null
}
