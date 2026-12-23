#!/usr/bin/env node
// Nightly publish, script only (no LLM, no API key). Run from academy-web/:
//   node scripts/nightly.mjs
//
// 1. Moves tonight's course from content/queue/ into content/courses/ (the
//    queued course with the earliest "publishedOn", re-dated to tonight).
// 2. Writes content/digest/<date>.md: news from public feeds, GitHub workflow
//    and skills picks from the GitHub search API, a repo of the day and two
//    tools. Every pick becomes a catalog entry in content/workflows/<slug>.md.
//
// Env: PUBLISH_DATE (YYYY-MM-DD, default today in Asia/Dhaka; with
// NIGHTLY_SCHEDULED=1 the Dhaka date 12 hours ago), GITHUB_TOKEN
// (for the GitHub API), GITHUB_OUTPUT / GITHUB_STEP_SUMMARY (set by Actions),
// DRY_RUN=1 to print what would be written without writing.
import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'
import yaml from 'js-yaml'

const CONTENT = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'content')
const COURSES = path.join(CONTENT, 'courses')
const QUEUE = path.join(CONTENT, 'queue')
const DIGEST = path.join(CONTENT, 'digest')
const WORKFLOWS = path.join(CONTENT, 'workflows')
const DRY = process.env.DRY_RUN === '1'
const TOKEN = process.env.GITHUB_TOKEN || process.env.GH_TOKEN || ''
const UA = 'agentic-academy-nightly'

const todayDhaka = new Date(Date.now() + 6 * 3600 * 1000).toISOString().slice(0, 10)
// Scheduled runs are meant for 11:07 PM Dhaka but GitHub can start them hours
// late, after midnight. Counting back 12 hours keeps a late run on the night it
// was scheduled for (11:07 PM -> same day, 5 AM next day -> the night before).
const scheduledNight = new Date(Date.now() + (6 - 12) * 3600 * 1000).toISOString().slice(0, 10)
const DATE = (process.env.PUBLISH_DATE || '').trim() || (process.env.NIGHTLY_SCHEDULED === '1' ? scheduledNight : todayDhaka)
if (!/^\d{4}-\d{2}-\d{2}$/.test(DATE)) fail(`PUBLISH_DATE must be YYYY-MM-DD, got "${DATE}"`)
if (DATE > todayDhaka) fail(`${DATE} is in the future (today in Dhaka is ${todayDhaka})`)
const DAY = Math.floor(Date.parse(DATE + 'T00:00:00Z') / 86400000)
const daysAgo = (n) => new Date(Date.parse(DATE + 'T00:00:00Z') - n * 86400000).toISOString().slice(0, 10)

const summary = []
const log = (...a) => console.log(...a)
function fail(msg) {
  console.error('nightly: ' + msg)
  process.exit(1)
}
function output(key, value) {
  if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, `${key}<<__EOF__\n${value}\n__EOF__\n`)
}
function finish(status) {
  output('status', status)
  output('date', DATE)
  const text = summary.join('\n')
  if (process.env.GITHUB_STEP_SUMMARY) fs.appendFileSync(process.env.GITHUB_STEP_SUMMARY, text + '\n')
  log('\n' + text)
}

/* ------------------------------ skip check ------------------------------ */

const digestFile = path.join(DIGEST, DATE + '.md')
if (fs.existsSync(digestFile)) {
  summary.push(`## Nightly publish ${DATE}`, '', `Skipped: the digest for ${DATE} is already published.`)
  finish('skip')
  process.exit(0)
}

/* ------------------------------ helpers ------------------------------ */

async function get(url, {json = true, headers = {}, timeout = 20000} = {}) {
  const ctrl = new AbortController()
  const t = setTimeout(() => ctrl.abort(), timeout)
  try {
    const res = await fetch(url, {headers: {'User-Agent': UA, ...headers}, signal: ctrl.signal})
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    return json ? await res.json() : await res.text()
  } finally {
    clearTimeout(t)
  }
}

function gh(pathAndQuery, {raw = false} = {}) {
  const headers = {Accept: raw ? 'application/vnd.github.raw' : 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}
  if (TOKEN) headers.Authorization = `Bearer ${TOKEN}`
  return get('https://api.github.com' + pathAndQuery, {json: !raw, headers})
}

const ENTITIES = {amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', hellip: '...', mdash: ', ', ndash: '-', rsquo: "'", lsquo: "'", rdquo: '"', ldquo: '"'}
function decode(s) {
  return s
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)))
    .replace(/&#x([0-9a-f]+);/gi, (_, n) => String.fromCodePoint(parseInt(n, 16)))
    .replace(/&([a-z]+);/gi, (m, n) => ENTITIES[n.toLowerCase()] ?? m)
}
const plain = (html) => decode(decode(html || '').replace(/<[^>]+>/g, ' ')).replace(/\s+/g, ' ').trim()

function clip(text, max) {
  if (text.length <= max) return text
  const cut = text.slice(0, max)
  const sentence = cut.lastIndexOf('. ')
  if (sentence > max * 0.5) return cut.slice(0, sentence + 1)
  return cut.slice(0, cut.lastIndexOf(' ')).replace(/[,;:\s]+$/, '') + '...'
}

function hostOf(url) {
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return ''
  }
}

/* ------------------------------ 1. course ------------------------------ */

let course = null
let queueLeft = 0
let queueEnds = ''
{
  const queued = fs.existsSync(QUEUE)
    ? fs
        .readdirSync(QUEUE, {withFileTypes: true})
        .filter((d) => d.isDirectory() && !d.name.startsWith('_'))
        .map((d) => {
          const file = path.join(QUEUE, d.name, 'course.json')
          return {slug: d.name, file, c: JSON.parse(fs.readFileSync(file, 'utf8'))}
        })
        .sort((a, b) => (a.c.publishedOn || '').localeCompare(b.c.publishedOn || '') || a.slug.localeCompare(b.slug))
    : []
  const next = queued[0]
  if (next) {
    if (fs.existsSync(path.join(COURSES, next.slug))) fail(`queue/${next.slug}: a published course already uses this slug`)
    if (next.c.publishedOn !== DATE) log(`Queued for ${next.c.publishedOn}, published on ${DATE}.`)
    next.c.publishedOn = DATE
    if (!DRY) {
      fs.writeFileSync(next.file, JSON.stringify(next.c, null, 2) + '\n')
      fs.renameSync(path.join(QUEUE, next.slug), path.join(COURSES, next.slug))
    }
    course = {slug: next.slug, title: next.c.title, tagline: next.c.tagline}
    const rest = queued.slice(1)
    queueLeft = rest.length
    queueEnds = rest.length ? rest[rest.length - 1].c.publishedOn : ''
  }
  summary.push(`## Nightly publish ${DATE}`, '')
  if (course) summary.push(`**Course:** ${course.title} (\`${course.slug}\`). ${queueLeft} left in the queue${queueEnds ? `, last one planned for ${queueEnds}` : ''}.`)
  else summary.push('**Course:** none tonight, the course queue (`content/queue/`) is empty. The digest still goes out.')
}

/* ------------------------------ 2. news ------------------------------ */

// Public feeds. Each is optional: a feed that fails or is slow is skipped.
const FEEDS = [
  {source: 'Ars Technica', url: 'https://feeds.arstechnica.com/arstechnica/index'},
  {source: 'TechCrunch', url: 'https://techcrunch.com/feed/'},
  {source: 'The Verge', url: 'https://www.theverge.com/rss/index.xml'},
  {source: 'GitHub Blog', url: 'https://github.blog/feed/', category: 'Developer tools'},
  {source: 'Hugging Face Blog', url: 'https://huggingface.co/blog/feed.xml', category: 'AI'},
  {source: 'MIT Technology Review', url: 'https://www.technologyreview.com/feed/'},
]
const NEWS_MAX = 14
const PER_FEED = 2
// Shopping deals and gift guides are not news.
const NOT_NEWS = /\b(deals?|on sale|best price|all-time low|% off|gift guide|gift ideas|coupon|black friday|cyber monday|prime day)\b/i
const CATEGORY_ORDER = ['AI', 'Security', 'Developer tools', 'Open source', 'Data science', 'Cloud & infra', 'Hardware', 'Research', 'Industry']

const CATEGORY_RULES = [
  ['Security', /\b(vulnerab\w*|ransomware|breach\w*|hack(ed|ers?|ing)?|cve-\d|malware|exploit\w*|phishing|zero-day|backdoor|spyware|cyber\w*)\b/i],
  ['AI', /\b(ai|a\.i\.|llms?|gpt[\w.-]*|chatgpt|claude|gemini|openai|anthropic|deepmind|mistral|copilot|machine learning|neural|chatbot|agents?|agentic|diffusion|transformer|inference)\b/i],
  ['Hardware', /\b(chips?|gpus?|nvidia|amd|intel|tsmc|semiconductor\w*|cpus?|processor|qualcomm|arm|wafer|laptop|smartphone|iphone|pixel)\b/i],
  ['Cloud & infra', /\b(aws|azure|google cloud|cloud|outage|data ?cent(er|re)s?|kubernetes|serverless|cdn|cloudflare)\b/i],
  ['Developer tools', /\b(developers?|programming|compiler|ide|vs ?code|python|javascript|typescript|rust|golang|api|sdk|git|npm|framework)\b/i],
  ['Open source', /\b(open[- ]source|linux|foss|license)\b/i],
  ['Data science', /\b(data ?sets?|analytics|database|sql|statistics|data science)\b/i],
  ['Research', /\b(research\w*|paper|study|scientists?|arxiv|university|physic\w*|quantum)\b/i],
]
const categorize = (text, fallback) => CATEGORY_RULES.find(([, re]) => re.test(text))?.[0] || fallback || 'Industry'

function parseFeed(xml) {
  const items = []
  const blocks = xml.match(/<item\b[\s\S]*?<\/item>/gi) || xml.match(/<entry\b[\s\S]*?<\/entry>/gi) || []
  for (const b of blocks) {
    const tag = (name) => (b.match(new RegExp(`<${name}\\b[^>]*>([\\s\\S]*?)</${name}>`, 'i')) || [])[1] || ''
    let link = plain(tag('link'))
    if (!link) link = (b.match(/<link\b[^>]*rel="alternate"[^>]*href="([^"]+)"/i) || b.match(/<link\b[^>]*href="([^"]+)"/i) || [])[1] || ''
    const date = tag('pubDate') || tag('published') || tag('updated') || tag('dc:date')
    items.push({
      title: plain(tag('title')),
      url: decode(link).trim(),
      summary: plain(tag('description') || tag('summary') || tag('content')),
      date: date ? new Date(plain(date)) : null,
    })
  }
  return items
}

async function collectNews() {
  // Window: the 48 hours before the end of DATE in Dhaka.
  const end = Date.parse(DATE + 'T23:59:59+06:00')
  const start = end - 48 * 3600 * 1000
  const fresh = (d) => d && !isNaN(d) && d.getTime() >= start && d.getTime() <= end + 3600 * 1000
  const news = []
  const seen = new Set()
  const add = (n) => {
    const key = n.url.replace(/[?#].*$/, '').replace(/\/+$/, '').toLowerCase()
    if (!n.title || !/^https:\/\//.test(n.url) || seen.has(key)) return false
    seen.add(key)
    news.push(n)
    return true
  }
  const results = await Promise.allSettled(FEEDS.map((f) => get(f.url, {json: false})))
  results.forEach((r, i) => {
    const f = FEEDS[i]
    if (r.status !== 'fulfilled') return log(`feed ${f.source}: skipped (${r.reason?.message || r.reason})`)
    let n = 0
    for (const it of parseFeed(r.value)) {
      if (n >= PER_FEED || !fresh(it.date) || !it.summary) continue
      if (NOT_NEWS.test(it.title)) continue
      const text = it.summary.replace(/\s*The post .* appeared first on .*$/i, '').trim()
      const category = categorize(it.title + ' ' + text, f.category)
      // General feeds also carry science and policy stories; keep only tech ones.
      if (category === 'Industry' && !f.category) continue
      const ok = add({
        title: clip(it.title, 160),
        summary: clip(text, 320),
        category,
        source: f.source,
        url: it.url,
      })
      if (ok) n++
    }
    log(`feed ${f.source}: ${n} item(s)`)
  })
  // Fill up with the most discussed Hacker News stories of the window.
  try {
    const since = Math.floor(start / 1000)
    const until = Math.floor(end / 1000)
    const hn = await get(
      `https://hn.algolia.com/api/v1/search?tags=story&numericFilters=created_at_i>${since},created_at_i<${until},points>100&hitsPerPage=50`,
    )
    const hits = (hn.hits || []).filter((h) => h.url).sort((a, b) => b.points - a.points)
    let n = 0
    for (const h of hits) {
      if (news.length >= NEWS_MAX) break
      if (NOT_NEWS.test(h.title)) continue
      const host = hostOf(h.url)
      const ok = add({
        title: clip(plain(h.title), 160),
        summary: `One of the most discussed stories on Hacker News today (${h.points} points, ${h.num_comments} comments). The full story is on ${host}.`,
        category: categorize(h.title),
        source: host,
        url: h.url,
      })
      if (ok) n++
    }
    log(`Hacker News: ${n} item(s)`)
  } catch (e) {
    log(`Hacker News: skipped (${e.message})`)
  }
  // Biggest themes first; the first story names the day's digest.
  const rank = (c) => (CATEGORY_ORDER.indexOf(c) + 1 || 99)
  return news.slice(0, NEWS_MAX).sort((a, b) => rank(a.category) - rank(b.category))
}

/* ------------------------------ 3. GitHub picks ------------------------------ */

const AREA_TOPICS = {
  AI: ['llm', 'machine-learning', 'deep-learning', 'generative-ai', 'computer-vision', 'nlp', 'pytorch', 'inference'],
  'Agentic AI': ['ai-agents', 'mcp', 'claude-code', 'agent-skills', 'model-context-protocol', 'agents', 'multi-agent', 'agentic-ai'],
  'Data science': ['data-science', 'data-analysis', 'data-visualization', 'dataframe', 'data-engineering', 'jupyter', 'statistics', 'etl'],
  CSE: ['algorithms', 'system-design', 'computer-science', 'distributed-systems', 'database', 'compilers', 'operating-systems', 'data-structures'],
}
const PICK_QUOTA = [
  ['Agentic AI', 2],
  ['AI', 2],
  ['Data science', 2],
  ['CSE', 1],
]
const TOOL_TOPICS = [
  ['cli', 'Terminal'],
  ['productivity', 'Productivity'],
  ['terminal', 'Terminal'],
  ['developer-tools', 'Developer tools'],
  ['tui', 'Terminal'],
  ['git', 'Git'],
  ['command-line', 'Terminal'],
  ['shell', 'Shell'],
]

// Everything already in the catalog, so nothing repeats.
const catalog = new Map() // url -> slug
const slugsTaken = new Set()
if (fs.existsSync(WORKFLOWS))
  for (const f of fs.readdirSync(WORKFLOWS).filter((x) => x.endsWith('.md'))) {
    const {data} = matter(fs.readFileSync(path.join(WORKFLOWS, f), 'utf8'))
    slugsTaken.add(f.slice(0, -3))
    if (data.url) catalog.set(String(data.url).toLowerCase().replace(/\/+$/, ''), f.slice(0, -3))
  }
const known = (url) => catalog.has(url.toLowerCase().replace(/\/+$/, ''))

async function search(q, per = 40) {
  const r = await gh(`/search/repositories?q=${encodeURIComponent(q)}&sort=stars&order=desc&per_page=${per}`)
  return (r.items || []).filter(
    (it) =>
      !it.archived &&
      !it.fork &&
      !it.disabled &&
      // Real use shows up as forks too; star-only repos are often promotion or spam.
      (it.forks_count || 0) >= 20 &&
      it.description &&
      it.description.trim().length > 15 &&
      !known(it.html_url),
  )
}

const areaOf = (topics, fallback) => {
  const t = new Set(topics || [])
  for (const [area, list] of Object.entries(AREA_TOPICS)) if (list.some((x) => t.has(x))) return area
  return fallback
}

// ---- README sections -> setup and usage markdown ----

function sections(md) {
  const lines = md.split('\n')
  const out = []
  let fence = false
  lines.forEach((line, i) => {
    if (/^\s*(```|~~~)/.test(line)) fence = !fence
    const m = !fence && line.match(/^(#{1,6})\s+(.*?)\s*#*\s*$/)
    if (m) out.push({level: m[1].length, title: plain(m[2]).replace(/[^\p{L}\p{N}\s/&+-]/gu, '').trim(), line: i})
  })
  return {lines, heads: out}
}

function sectionBody({lines, heads}, idx) {
  const h = heads[idx]
  const next = heads.slice(idx + 1).find((x) => x.level <= h.level)
  return lines.slice(h.line + 1, next ? next.line : lines.length).join('\n')
}

function cleanMarkdown(md, repoUrl, branch) {
  const base = `${repoUrl}/blob/${branch}/`
  let text = md
    .replace(/<!--[\s\S]*?-->/g, '')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, '') // images and badges
    .replace(/<img\b[^>]*>/gi, '')
    .replace(/<\/?(details|summary|div|p|br|picture|source|a|span|sup|sub|b|strong|em|i|h\d)\b[^>]*>/gi, '')
    .replace(/<[^>\n]+>/g, '')
    .replace(/\]\((?!https?:|#|mailto:)\.?\/?([^)\s]+)\)/g, (_, p) => `](${base}${p})`) // relative links
    .replace(/\]\(http:\/\//g, '](https://')
    .replace(/^(#{1,6})\s+(.*?)\s*#*\s*$/gm, (_, __, t) => `**${plain(t)}**`) // sub-headings become bold lines
  // Keep it short: at most ~40 lines, never cutting inside a code block.
  const lines = text.split('\n')
  const kept = []
  let fence = false
  for (const line of lines) {
    if (kept.length >= 40 && !fence) break
    if (/^\s*(```|~~~)/.test(line)) fence = !fence
    kept.push(line)
    if (kept.length > 80) break
  }
  if (fence) kept.push('```')
  text = kept.join('\n').replace(/\n{3,}/g, '\n\n').trim()
  return text
}

const SETUP_RE = /\b(install(ation|ing)?|getting started|get started|quick ?start|set ?up|setup)\b/i
const USAGE_RE = /\b(usage|how to use|examples?|quick ?start|getting started|basic use|tutorial|run(ning)?)\b/i

async function readmeParts(item) {
  let md = ''
  try {
    md = await gh(`/repos/${item.full_name}/readme`, {raw: true})
  } catch (e) {
    log(`${item.full_name}: no README (${e.message})`)
  }
  const doc = sections(md || '')
  const find = (re, not = -1) => doc.heads.findIndex((h, i) => i !== not && re.test(h.title))
  const si = find(SETUP_RE)
  const ui = find(USAGE_RE, si)
  const branch = item.default_branch || 'HEAD'
  let setup = si >= 0 ? cleanMarkdown(sectionBody(doc, si), item.html_url, branch) : ''
  let usage = ui >= 0 ? cleanMarkdown(sectionBody(doc, ui), item.html_url, branch) : ''
  const readme = `${item.html_url}#readme`
  if (setup.length < 20)
    setup = `\`\`\`bash\ngit clone ${item.html_url}\n\`\`\`\n\nThen follow the install steps in the [README](${readme}).`
  else setup += `\n\nFull and current steps are in the [README](${readme}).`
  if (usage.length < 20) usage = `The [README](${readme}) shows how to use it, with examples.`
  return {setup: setup + '\n', usage: usage + '\n'}
}

function slugFor(item) {
  const clean = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')
  let s = clean(item.name) || clean(item.full_name)
  if (slugsTaken.has(s)) s = clean(item.full_name.replace('/', '-'))
  let n = 2
  while (slugsTaken.has(s)) s = `${clean(item.full_name.replace('/', '-'))}-${n++}`
  slugsTaken.add(s)
  return s
}

const fmt = (n) => (n >= 1000 ? (n / 1000).toFixed(n >= 10000 ? 0 : 1).replace(/\.0$/, '') + 'k' : String(n))

async function toEntry(item, {kind, area, category, featured}) {
  const {setup, usage} = await readmeParts(item)
  const license = item.license && item.license.spdx_id && item.license.spdx_id !== 'NOASSERTION' ? item.license.spdx_id : ''
  const facts = [
    `**${fmt(item.stargazers_count)} stars** on GitHub`,
    item.language ? `written mostly in ${item.language}` : '',
    license ? `${license} license` : '',
    `last updated ${String(item.pushed_at || '').slice(0, 10)}`,
  ].filter(Boolean)
  const topics = (item.topics || []).slice(0, 8)
  const why = [
    `${facts.join(', ')}.`,
    topics.length ? `Topics: ${topics.map((t) => '`' + t + '`').join(', ')}.` : '',
    featured === 'repoOfTheDay'
      ? 'Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.'
      : `Picked from the most-starred, recently active ${kind === 'tool' ? 'tools' : 'repositories'} in **${area}** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.`,
  ]
    .filter(Boolean)
    .join('\n\n')
  const entry = {
    name: item.full_name,
    kind,
    url: item.html_url,
    area,
    addedOn: DATE,
    ...(kind === 'tool' ? {category, pricing: license ? `Free, open source (${license})` : 'Free'} : {}),
    description: clip(plain(item.description), 280),
    tags: topics.slice(0, 5),
    whyUseful: why + '\n',
    setup,
    usage,
  }
  catalog.set(item.html_url.toLowerCase(), 'pending')
  return {slug: slugFor(item), entry}
}

async function pickRepos() {
  const pushedSince = daysAgo(90)
  const picks = []
  for (const [area, quota] of PICK_QUOTA) {
    const topics = AREA_TOPICS[area]
    let got = 0
    for (let k = 0; k < topics.length && got < quota; k++) {
      const topic = topics[(DAY + k) % topics.length]
      let items = []
      try {
        items = await search(`topic:${topic} stars:>500 pushed:>${pushedSince}`)
      } catch (e) {
        log(`search topic:${topic}: ${e.message}`)
        continue
      }
      for (const it of items) {
        if (got >= quota) break
        if (known(it.html_url)) continue
        picks.push(await toEntry(it, {kind: 'repo', area}))
        got++
        // One pick per topic keeps the day's picks varied.
        break
      }
    }
    log(`${area}: ${got} pick(s)`)
  }
  return picks
}

async function pickRepoOfTheDay() {
  // A new, already popular repo in AI or agentic AI (topic-tagged, so star-farmed
  // spam with no topics is less likely). Falls back to established repos.
  const topics = [...AREA_TOPICS['Agentic AI'], ...AREA_TOPICS.AI]
  const queries = []
  for (let k = 0; k < 4; k++) queries.push(`topic:${topics[(DAY + k) % topics.length]} created:>${daysAgo(120)} stars:>1000`)
  queries.push(`topic:ai-agents stars:>3000`, `topic:llm stars:>3000`)
  for (const q of queries) {
    try {
      const items = await search(q, 30)
      const it = items.find((x) => !known(x.html_url))
      if (it) return toEntry(it, {kind: 'repo', area: areaOf(it.topics, 'AI'), featured: 'repoOfTheDay'})
    } catch (e) {
      log(`repo of the day search: ${e.message}`)
    }
  }
  return null
}

async function pickTools() {
  const tools = []
  for (let k = 0; k < TOOL_TOPICS.length && tools.length < 2; k++) {
    const [topic, category] = TOOL_TOPICS[(DAY + k) % TOOL_TOPICS.length]
    try {
      const items = await search(`topic:${topic} stars:>2000 pushed:>${daysAgo(120)}`)
      const it = items.find((x) => !known(x.html_url))
      if (it) tools.push(await toEntry(it, {kind: 'tool', area: areaOf(it.topics, 'CSE'), category}))
    } catch (e) {
      log(`tool search topic:${topic}: ${e.message}`)
    }
  }
  return tools
}

/* ------------------------------ 4. write ------------------------------ */

const news = await collectNews()
const NEWS_MIN = Number(process.env.NEWS_MIN ?? 5)
if (news.length < NEWS_MIN) fail(`only ${news.length} news item(s) found; need at least 5. Feeds or Hacker News may be down; rerun later.`)
const picks = await pickRepos()
if (picks.length < 5) fail(`only ${picks.length} GitHub pick(s) found; need at least 5.`)
const repo = await pickRepoOfTheDay()
if (!repo) fail('no repo of the day found')
const tools = await pickTools()
if (tools.length < 2) fail(`only ${tools.length} tool(s) found; need 2.`)

const [n1, n2, n3] = news
const title = n1 ? clip(n1.title, 110) + (news.length > 1 ? ', and more' : '') : `Daily digest for ${DATE}`
const digest = {
  date: DATE,
  title,
  summary: clip(
    `Today's updates include ${[n1, n2, n3].filter(Boolean).map((n) => n.title.replace(/\.$/, '')).join('; ')}. ` +
      `Plus ${picks.length} GitHub workflows and skills, a repo of the day and ${tools.length} tools to set up.`,
    600,
  ),
  news,
  githubPicks: picks.map((p) => p.slug),
  repoOfTheDay: repo.slug,
  tools: tools.map((t) => t.slug),
}
const body = course
  ? `Today's new course: **[${course.title}](/courses/${course.slug}/)**. ${course.tagline}\n`
  : ''
const dump = (o) => yaml.dump(o, {lineWidth: -1, noRefs: true})

const written = []
for (const {slug, entry} of [...picks, repo, ...tools]) {
  const file = path.join(WORKFLOWS, slug + '.md')
  if (!DRY) fs.writeFileSync(file, '---\n' + dump(entry) + '---\n')
  written.push(`- [${entry.area}] ${entry.name} -> workflows/${slug}.md`)
}
if (!DRY) {
  fs.mkdirSync(DIGEST, {recursive: true})
  fs.writeFileSync(digestFile, '---\n' + dump(digest) + '---\n' + (body ? '\n' + body : ''))
} else log('\n--- digest (dry run) ---\n' + dump(digest) + body)

summary.push(
  `**Digest:** ${title}`,
  '',
  `${news.length} news items from ${Array.from(new Set(news.map((n) => n.source))).length} sources.`,
  '',
  'Catalog entries added:',
  ...written,
)
output('course_slug', course?.slug || '')
output('course_title', course?.title || '')
output('digest_title', title)
output('queue_left', String(queueLeft))
finish('ready')
