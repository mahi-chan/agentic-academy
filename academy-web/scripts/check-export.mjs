#!/usr/bin/env node
// After `npm run build`: checks that every course, lesson, digest and workflow
// catalog page was exported to out/. Exits 1 and lists what is missing.
import fs from 'node:fs'
import path from 'node:path'

const missing = []
const has = (p) => fs.existsSync(path.join('out', p, 'index.html')) || missing.push(p)
has('courses')
has('digest')
has('workflows')
for (const slug of fs.readdirSync('content/courses')) {
  if (slug.startsWith('_')) continue
  const c = JSON.parse(fs.readFileSync(`content/courses/${slug}/course.json`, 'utf8'))
  has(`courses/${slug}`)
  for (const m of c.modules) for (const l of m.lessons) has(`courses/${slug}/${l}`)
}
if (fs.existsSync('content/digest'))
  for (const f of fs.readdirSync('content/digest')) if (f.endsWith('.md')) has(`digest/${f.slice(0, -3)}`)
if (fs.existsSync('content/workflows'))
  for (const f of fs.readdirSync('content/workflows'))
    if (f.endsWith('.md') && !f.startsWith('_')) has(`workflows/${f.slice(0, -3)}`)
if (missing.length) {
  console.error('Missing pages:\n' + missing.join('\n'))
  process.exit(1)
}
console.log('All content pages exported.')
