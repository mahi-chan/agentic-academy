#!/usr/bin/env node
// Content validator: `npm run validate` (from academy-web/).
// Checks every course, digest and workflow catalog file against CONTENT_GUIDE.md and exits 1 on
// any error, so a broken nightly pull request never merges.
import fs from 'node:fs'
import path from 'node:path'
import matter from 'gray-matter'

const ROOT = path.join(path.dirname(new URL(import.meta.url).pathname), '..', 'content')
const COURSES = path.join(ROOT, 'courses')
// Courses written ahead of time; the nightly publish moves one a night into courses/.
const QUEUE = path.join(ROOT, 'queue')
const DIGEST = path.join(ROOT, 'digest')
const WORKFLOWS = path.join(ROOT, 'workflows')

// Courses published on/after this date must meet the full quality bar.
// Older ones (the original course) are checked for structure only.
const QUALITY_BAR_FROM = '2026-12-14'
const YOUTUBE_ID = /^[A-Za-z0-9_-]{11}$/

const LEVELS = ['beginner', 'intermediate', 'advanced']
const TRACKS = ['ai', 'data-science', 'ml-engineering', 'agents', 'mlops', 'other']
const LESSON_TYPES = ['concept', 'handsOn', 'assessment']
const RESOURCE_TYPES = ['video', 'documentation', 'article', 'course', 'repository', 'paper', 'tool', 'dataset']
const SLUG = /^[a-z0-9]+(?:-[a-z0-9]+)*$/
const DATE = /^\d{4}-\d{2}-\d{2}$/

const errors = []
const warnings = []
const err = (where, msg) => errors.push(`${where}: ${msg}`)
const warn = (where, msg) => warnings.push(`${where}: ${msg}`)

// "Today" in Asia/Dhaka (UTC+6, no DST).
const todayDhaka = new Date(Date.now() + 6 * 3600 * 1000).toISOString().slice(0, 10)

const str = (v) => typeof v === 'string' && v.trim().length > 0
const arr = (v) => Array.isArray(v)
const https = (v) => str(v) && /^https:\/\/[^\s]+$/.test(v)
const asDate = (v) => (v instanceof Date ? v.toISOString().slice(0, 10) : String(v ?? ''))
const words = (s) => (s || '').replace(/```[\s\S]*?```/g, ' ').split(/\s+/).filter(Boolean).length

function need(where, obj, fields) {
  for (const f of fields) if (!str(obj?.[f])) err(where, `missing or empty "${f}"`)
}

function checkResources(where, list) {
  if (list === undefined) return
  if (!arr(list)) return err(where, '"resources" must be a list')
  list.forEach((r, i) => {
    const w = `${where} resources[${i}]`
    need(w, r, ['title', 'type'])
    if (!https(r?.url)) err(w, '"url" must be an https link')
    if (r?.type && !RESOURCE_TYPES.includes(r.type)) err(w, `"type" must be one of ${RESOURCE_TYPES.join(', ')}`)
  })
}

function checkFences(where, md) {
  const n = (md.match(/^```/gm) || []).length
  if (n % 2) err(where, 'has an unclosed ``` code fence')
}

/* ---------------------------- courses ---------------------------- */

const listDirs = (p, label) =>
  fs.existsSync(p)
    ? fs
        .readdirSync(p, {withFileTypes: true})
        .filter((d) => d.isDirectory() && !d.name.startsWith('_'))
        .map((d) => ({name: d.name, root: p, label, queued: label === 'queue'}))
    : []
const courseDirs = listDirs(COURSES, 'courses')
const queueDirs = listDirs(QUEUE, 'queue')
if (courseDirs.length === 0) err('content/courses', 'no courses found')
const titles = new Map()
const queueDates = new Map()

for (const dir of [...courseDirs, ...queueDirs]) {
  const slug = dir.name
  const base = path.join(dir.root, slug)
  const where = `${dir.label}/${slug}/course.json`
  if (!SLUG.test(slug)) err(`${dir.label}/${slug}`, 'folder name must be lowercase-kebab-case')
  if (dir.queued && fs.existsSync(path.join(COURSES, slug))) err(`queue/${slug}`, 'a published course already uses this slug')
  let c
  try {
    c = JSON.parse(fs.readFileSync(path.join(base, 'course.json'), 'utf8'))
  } catch (e) {
    err(where, `cannot read or parse: ${e.message}`)
    continue
  }
  // Queued courses are checked against the full quality bar now, so the night they go live is safe.
  const strict = dir.queued || (c.publishedOn || '') >= QUALITY_BAR_FROM

  if (c.slug !== slug) err(where, `"slug" must equal the folder name "${slug}"`)
  need(where, c, ['title', 'tagline', 'description'])
  if (!LEVELS.includes(c.level)) err(where, `"level" must be one of ${LEVELS.join(', ')}`)
  if (!TRACKS.includes(c.track)) err(where, `"track" must be one of ${TRACKS.join(', ')}`)
  if (!DATE.test(c.publishedOn || '')) err(where, '"publishedOn" must be YYYY-MM-DD (Asia/Dhaka date)')
  else if (dir.queued) {
    if (queueDates.has(c.publishedOn)) err(where, `"publishedOn" ${c.publishedOn} is also planned for queue/${queueDates.get(c.publishedOn)}`)
    queueDates.set(c.publishedOn, slug)
  } else if (c.publishedOn > todayDhaka) err(where, `"publishedOn" ${c.publishedOn} is in the future (today in Dhaka is ${todayDhaka})`)
  if (!(typeof c.estimatedHours === 'number' && c.estimatedHours > 0)) err(where, '"estimatedHours" must be a positive number')
  if (!arr(c.learningObjectives) || c.learningObjectives.length < 3) err(where, 'needs at least 3 "learningObjectives"')
  if (titles.has((c.title || '').toLowerCase())) err(where, `duplicate course title also used by ${titles.get(c.title.toLowerCase())}`)
  titles.set((c.title || '').toLowerCase(), slug)
  ;(c.technologies || []).forEach((t, i) => {
    need(`${where} technologies[${i}]`, t, ['title'])
    if (t.url !== undefined && !https(t.url)) err(`${where} technologies[${i}]`, '"url" must be https')
  })
  checkResources(where, c.resources)

  // capstone
  if (!c.capstone) err(where, 'missing "capstone"')
  else {
    need(`${where} capstone`, c.capstone, ['title', 'problemStatement'])
    if (strict && (!arr(c.capstone.successCriteria) || c.capstone.successCriteria.length < 3))
      err(`${where} capstone`, 'needs at least 3 "successCriteria"')
  }

  // modules + lessons
  if (!arr(c.modules) || c.modules.length === 0) {
    err(where, 'needs at least one module')
    continue
  }
  if (strict && c.modules.length < 5) err(where, `a full course needs at least 5 modules (has ${c.modules.length})`)
  if (strict && (!arr(c.prerequisites) || c.prerequisites.length === 0)) err(where, 'needs "prerequisites"')
  if (strict && (!arr(c.resources) || c.resources.length < 3)) err(where, 'needs at least 3 course "resources"')

  // build-along project (all courses)
  if (!c.project) err(where, 'missing "project" (the build-along project)')
  else {
    need(`${where} project`, c.project, ['title', 'summary', 'setup', 'finalResult'])
    if (!arr(c.project.whatYouBuild) || c.project.whatYouBuild.length < 3)
      err(`${where} project`, 'needs at least 3 "whatYouBuild" items')
  }

  const courseVideoIds = new Map()
  const listed = new Set()
  const moduleSlugs = new Set()
  let lessonCount = 0
  c.modules.forEach((m, mi) => {
    const mw = `${where} modules[${mi}]`
    need(mw, m, ['slug', 'title', 'summary'])
    if (m.slug && !SLUG.test(m.slug)) err(mw, '"slug" must be lowercase-kebab-case')
    if (moduleSlugs.has(m.slug)) err(mw, `duplicate module slug "${m.slug}"`)
    moduleSlugs.add(m.slug)
    if (/^\d+\.\s/.test(m.title || '')) warn(mw, 'title starts with a number; the site numbers modules itself')
    if (!arr(m.lessons) || m.lessons.length === 0) return err(mw, 'needs at least one lesson')
    if (strict && m.lessons.length < 2) err(mw, 'a full course needs at least 2 lessons per module')
    if (strict && !m.milestone) err(mw, 'needs a build "milestone"')
    if (m.milestone) {
      need(`${mw} milestone`, m.milestone, ['title', 'goal'])
      if (strict && (!arr(m.milestone.acceptanceCriteria) || m.milestone.acceptanceCriteria.length < 2))
        err(`${mw} milestone`, 'needs at least 2 "acceptanceCriteria"')
    }
    // Every module adds a step to the build-along project (all courses).
    if (!m.milestone) err(mw, 'needs a build "milestone" (a step of the course project)')
    else {
      const mm = `${mw} milestone`
      need(mm, m.milestone, ['starterCode', 'expectedOutput', 'solution'])
      if (!arr(m.milestone.tasks) || m.milestone.tasks.length < 2) err(mm, 'needs at least 2 "tasks"')
      for (const f of ['starterCode', 'solution']) {
        if (str(m.milestone[f])) {
          if (!/```/.test(m.milestone[f])) err(mm, `"${f}" needs a fenced code block`)
          checkFences(`${mm} ${f}`, m.milestone[f])
        }
      }
    }

    let moduleQuiz = 0
    let moduleExercises = 0
    let moduleVideos = 0
    for (const ls of m.lessons) {
      lessonCount++
      const lw = `${dir.label}/${slug}/lessons/${ls}.md`
      if (!SLUG.test(ls)) err(mw, `lesson slug "${ls}" must be lowercase-kebab-case`)
      if (listed.has(ls)) err(mw, `lesson "${ls}" is listed twice`)
      listed.add(ls)
      const file = path.join(base, 'lessons', ls + '.md')
      if (!fs.existsSync(file)) {
        err(lw, 'file is missing (listed in course.json)')
        continue
      }
      let parsed
      try {
        parsed = matter(fs.readFileSync(file, 'utf8'))
      } catch (e) {
        err(lw, `frontmatter does not parse: ${e.message}`)
        continue
      }
      const {data: L, content} = parsed
      need(lw, L, ['title'])
      if (!LESSON_TYPES.includes(L.type)) err(lw, `"type" must be one of ${LESSON_TYPES.join(', ')}`)
      if (!(typeof L.estimatedMinutes === 'number' && L.estimatedMinutes > 0)) err(lw, '"estimatedMinutes" must be a positive number')
      if (!arr(L.objectives) || L.objectives.length < (strict ? 2 : 1)) err(lw, `needs at least ${strict ? 2 : 1} "objectives"`)
      if (!str(content)) err(lw, 'body is empty')
      checkFences(lw, content)
      if (/^#\s/m.test(content.replace(/```[\s\S]*?```/g, ''))) warn(lw, 'uses a top-level "# " heading; the page already shows the title, start sections at "## "')
      if (strict && words(content) < 600) err(lw, `body is too thin for a full course (${words(content)} words, need 600+)`)
      if (strict && L.type === 'handsOn' && !/```/.test(content)) err(lw, 'a hands-on lesson needs at least one code block')
      checkResources(lw, L.resources)
      if (L.videos === undefined || (arr(L.videos) && L.videos.length === 0))
        warn(lw, 'has no "videos"; add one if a checked, fitting tutorial exists')
      else if (!arr(L.videos)) err(lw, '"videos" must be a list')
      else {
        if (L.videos.length > 2) err(lw, 'at most 2 "videos" per lesson')
        L.videos.forEach((v, i) => {
          const vw = `${lw} videos[${i}]`
          need(vw, v, ['youtubeId', 'title', 'channel'])
          if (str(v.youtubeId) && !YOUTUBE_ID.test(v.youtubeId)) err(vw, '"youtubeId" must be the 11-character id from the watch URL')
          if (v.minutes !== undefined && !(typeof v.minutes === 'number' && v.minutes > 0)) err(vw, '"minutes" must be a positive number')
          if (str(v.youtubeId)) {
            if (courseVideoIds.has(v.youtubeId)) warn(vw, `video ${v.youtubeId} is also used in ${courseVideoIds.get(v.youtubeId)}`)
            else courseVideoIds.set(v.youtubeId, ls)
          }
          moduleVideos++
        })
      }
      if (L.exercises !== undefined) {
        if (!arr(L.exercises)) err(lw, '"exercises" must be a list')
        else
          L.exercises.forEach((e, i) => {
            need(`${lw} exercises[${i}]`, e, ['title', 'prompt'])
            moduleExercises++
          })
      }
      if (L.quiz !== undefined) {
        if (!arr(L.quiz)) err(lw, '"quiz" must be a list')
        else
          L.quiz.forEach((q, i) => {
            const qw = `${lw} quiz[${i}]`
            need(qw, q, ['question'])
            if (!arr(q.options) || q.options.length < 2) err(qw, 'needs at least 2 "options"')
            else if (!Number.isInteger(q.answer) || q.answer < 0 || q.answer >= q.options.length)
              err(qw, `"answer" must be the 0-based index of the right option (0..${q.options.length - 1})`)
            if (strict && !str(q.explanation)) err(qw, 'needs an "explanation"')
            moduleQuiz++
          })
      }
    }
    if (moduleVideos < 1) err(mw, 'needs at least one lesson with a tutorial video')
    if (strict && moduleQuiz < 3) err(mw, `needs at least 3 quiz questions across its lessons (has ${moduleQuiz})`)
    if (strict && moduleExercises < 1) err(mw, 'needs at least 1 exercise across its lessons')
  })

  const lessonDir = path.join(base, 'lessons')
  if (fs.existsSync(lessonDir))
    for (const f of fs.readdirSync(lessonDir))
      if (f.endsWith('.md') && !listed.has(f.slice(0, -3)))
        err(`${dir.label}/${slug}/lessons/${f}`, 'is not listed in any module of course.json')
  if (strict && lessonCount < 12) err(where, `a full course needs at least 12 lessons (has ${lessonCount})`)
}

/* ------------------------ workflow catalog ------------------------ */

const AREAS = ['AI', 'Agentic AI', 'Data science', 'CSE']
const KINDS = ['repo', 'tool']
const catalog = new Map() // slug -> entry
const catalogUrls = new Map()
const workflowFiles = fs.existsSync(WORKFLOWS)
  ? fs.readdirSync(WORKFLOWS).filter((f) => f.endsWith('.md') && !f.startsWith('_')).sort()
  : []
for (const f of workflowFiles) {
  const slug = f.slice(0, -3)
  const where = `workflows/${f}`
  if (!SLUG.test(slug)) err(where, 'file name must be a lowercase-hyphenated slug, e.g. github-mcp-server.md')
  let W, body
  try {
    ;({data: W, content: body} = matter(fs.readFileSync(path.join(WORKFLOWS, f), 'utf8')))
  } catch (e) {
    err(where, `frontmatter does not parse: ${e.message}`)
    continue
  }
  need(where, W, ['name', 'kind', 'area', 'description', 'whyUseful', 'setup', 'usage'])
  if (!KINDS.includes(W.kind)) err(where, `"kind" must be one of: ${KINDS.join(', ')}`)
  if (!AREAS.includes(W.area)) err(where, `"area" must be one of: ${AREAS.join(', ')}`)
  if (W.kind === 'repo' && !/^https:\/\/github\.com\/[^/\s]+\/[^/\s]+\/?$/.test(W.url || ''))
    err(where, '"url" of a repo must be https://github.com/owner/repo')
  if (W.kind === 'tool') {
    if (!https(W.url)) err(where, '"url" must be an https link to the official site or repo')
    if (!str(W.category)) err(where, 'a tool needs a "category" (e.g. Git, Terminal, Python, Data)')
  }
  const added = asDate(W.addedOn)
  if (!DATE.test(added)) err(where, '"addedOn" must be a YYYY-MM-DD date (Asia/Dhaka)')
  else if (added > todayDhaka) err(where, `"addedOn" ${added} is in the future (today in Dhaka is ${todayDhaka})`)
  if (W.tags !== undefined && !arr(W.tags)) err(where, '"tags" must be a list')
  if (str(W.description) && W.description.length > 300)
    warn(where, '"description" is long; keep it to one or two sentences, the card shows about three lines')
  for (const k of ['whyUseful', 'setup', 'usage']) if (str(W[k])) checkFences(`${where} ${k}`, W[k])
  if (body) checkFences(where, body)
  const key = (W.url || '').toLowerCase().replace(/\/+$/, '')
  if (key && catalogUrls.has(key)) err(where, `same url as workflows/${catalogUrls.get(key)}.md`)
  catalogUrls.set(key, slug)
  catalog.set(slug, {...W, addedOn: added, featured: []})
}

/* ---------------------------- digests ---------------------------- */

const digestFiles = fs.existsSync(DIGEST) ? fs.readdirSync(DIGEST).filter((f) => f.endsWith('.md')).sort() : []

// Digests refer to catalog entries by slug (the file name in content/workflows).
function refs(where, field, value, kind) {
  const list = arr(value) ? value : value === undefined ? [] : [value]
  list.forEach((s, i) => {
    const w = arr(value) ? `${where} ${field}[${i}]` : `${where} ${field}`
    if (typeof s !== 'string' || !SLUG.test(s)) return err(w, 'must be the slug of a file in content/workflows')
    const e = catalog.get(s)
    if (!e) return err(w, `no catalog entry content/workflows/${s}.md`)
    if (e.kind !== kind) err(w, `workflows/${s}.md has kind "${e.kind}", expected "${kind}"`)
    e.featured.push({where: w, date: where.slice(7, 17), kind})
  })
  return list
}

for (const f of digestFiles) {
  const where = `digest/${f}`
  if (!/^\d{4}-\d{2}-\d{2}\.md$/.test(f)) {
    err(where, 'file name must be YYYY-MM-DD.md (Asia/Dhaka date)')
    continue
  }
  let D
  try {
    D = matter(fs.readFileSync(path.join(DIGEST, f), 'utf8')).data
  } catch (e) {
    err(where, `frontmatter does not parse: ${e.message}`)
    continue
  }
  const date = asDate(D.date)
  if (date !== f.slice(0, 10)) err(where, `"date" (${date}) must match the file name`)
  if (date > todayDhaka) err(where, `date ${date} is in the future (today in Dhaka is ${todayDhaka})`)
  need(where, D, ['title', 'summary'])

  if (!arr(D.news) || D.news.length < 5) err(where, 'needs at least 5 "news" items')
  ;(D.news || []).forEach((n, i) => {
    need(`${where} news[${i}]`, n, ['title', 'summary', 'category', 'source'])
    if (!https(n?.url)) err(`${where} news[${i}]`, '"url" must be an https link to the source')
  })

  // GitHub workflows and skills: required from 2026-12-15 on, 5 to 8 catalog repos.
  const picks = D.githubPicks
  if (picks !== undefined && !arr(picks)) err(where, '"githubPicks" must be a list of catalog slugs')
  else if (date >= '2026-12-15' && (!arr(picks) || picks.length < 5 || picks.length > 8))
    err(where, 'needs 5 to 8 "githubPicks" (GitHub workflows and skills)')
  refs(where, 'githubPicks', arr(picks) ? picks : [], 'repo')

  if (!str(D.repoOfTheDay)) err(where, '"repoOfTheDay" must be the slug of a catalog repo')
  else refs(where, 'repoOfTheDay', D.repoOfTheDay, 'repo')

  if (!arr(D.tools) || D.tools.length < 2) err(where, 'needs at least 2 "tools" (catalog slugs)')
  else refs(where, 'tools', D.tools, 'tool')

  if (D.workflow) {
    need(`${where} workflow`, D.workflow, ['title', 'summary', 'steps'])
    ;(D.workflow.links || []).forEach((l, i) => {
      if (!https(l?.url)) err(`${where} workflow.links[${i}]`, '"url" must be an https link')
    })
  }
}

// Each catalog entry is featured once: a repo never twice, a tool again only with a warning.
for (const [slug, e] of catalog) {
  const [first, ...again] = e.featured
  for (const r of again) {
    if (e.kind === 'repo') err(r.where, `workflows/${slug}.md was already featured on ${first.date}`)
    else warn(r.where, `tool ${slug} was already featured on ${first.date}`)
  }
  if (first && DATE.test(first.date) && e.addedOn !== first.date)
    warn(`workflows/${slug}.md`, `"addedOn" (${e.addedOn}) should be the date of the digest that first features it (${first.date})`)
}

/* ---------------------------- report ---------------------------- */

for (const w of warnings) console.warn('warning  ' + w)
for (const e of errors) console.error('error    ' + e)
console.log(
  `\n${courseDirs.length} course(s), ${queueDirs.length} queued, ${digestFiles.length} digest(s), ${workflowFiles.length} workflow(s) checked · ` +
    `${errors.length} error(s), ${warnings.length} warning(s) · today in Dhaka: ${todayDhaka}`,
)
process.exit(errors.length ? 1 : 0)
