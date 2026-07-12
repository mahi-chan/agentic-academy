/**
 * Content model for a self-paced course platform.
 *
 * Design rationale (see CONTENT_MODEL.md for the full write-up):
 *  - Content is DATA, not pages. Field names describe meaning, never layout.
 *  - Sequence lives in ARRAYS (course.modules, module.lessons), not in
 *    presentation "order" numbers — the array is the single source of truth.
 *  - Reusable things (resources, people, taxonomy) are their own documents
 *    and are REFERENCED, so they can be updated once and shared everywhere.
 *  - Document-specific things (SEO) are EMBEDDED objects.
 *  - Taxonomy is split three ways: hierarchical `topic`, flat `skill`,
 *    and faceted `technology` — each an independent dimension.
 *
 * In a larger studio these would be split into one file per type; they are
 * consolidated here so the whole model reads top-to-bottom in one place.
 */
import {defineType, defineField, defineArrayMember} from 'sanity'
import {
  RocketIcon,
  BlockElementIcon,
  DocumentTextIcon,
  PlayIcon,
  CheckmarkCircleIcon,
  TagIcon,
  BulbOutlineIcon,
  CodeIcon,
  UserIcon,
} from '@sanity/icons'

/* ------------------------------------------------------------------ */
/* Shared objects (embedded, not documents)                           */
/* ------------------------------------------------------------------ */

// A code sample inside rich text. Kept dependency-free (no code-input plugin)
// so the Studio installs and runs with zero extra setup.
const codeBlock = defineType({
  name: 'codeBlock',
  title: 'Code sample',
  type: 'object',
  icon: CodeIcon,
  fields: [
    defineField({
      name: 'language',
      type: 'string',
      options: {
        list: [
          {title: 'Python', value: 'python'},
          {title: 'Bash', value: 'bash'},
          {title: 'JSON', value: 'json'},
          {title: 'TypeScript', value: 'typescript'},
          {title: 'Text', value: 'text'},
        ],
        layout: 'radio',
      },
      initialValue: 'python',
    }),
    defineField({name: 'filename', type: 'string'}),
    defineField({
      name: 'code',
      type: 'text',
      rows: 8,
      validation: (rule) => rule.required(),
    }),
  ],
  preview: {
    select: {language: 'language', filename: 'filename'},
    prepare: ({language, filename}) => ({
      title: filename || 'Code sample',
      subtitle: language,
    }),
  },
})

// Portable Text: the teaching content. Rich text stays semantic — the
// frontend decides how it looks. Includes headings, lists, links and code.
const blockContent = defineType({
  name: 'blockContent',
  title: 'Body',
  type: 'array',
  of: [
    defineArrayMember({
      type: 'block',
      styles: [
        {title: 'Normal', value: 'normal'},
        {title: 'Heading', value: 'h3'},
        {title: 'Subheading', value: 'h4'},
        {title: 'Quote', value: 'blockquote'},
      ],
      lists: [
        {title: 'Bullet', value: 'bullet'},
        {title: 'Numbered', value: 'number'},
      ],
      marks: {
        decorators: [
          {title: 'Strong', value: 'strong'},
          {title: 'Emphasis', value: 'em'},
          {title: 'Code', value: 'code'},
        ],
        annotations: [
          defineArrayMember({
            name: 'link',
            type: 'object',
            title: 'Link',
            fields: [
              defineField({
                name: 'href',
                type: 'url',
                validation: (rule) =>
                  rule.uri({scheme: ['http', 'https']}).required(),
              }),
            ],
          }),
        ],
      },
    }),
    defineArrayMember({type: 'codeBlock'}),
  ],
})

// SEO is specific to the document it sits on, so it is embedded, not referenced.
const seo = defineType({
  name: 'seo',
  title: 'SEO',
  type: 'object',
  fields: [
    defineField({name: 'metaTitle', type: 'string', validation: (r) => r.max(60)}),
    defineField({name: 'metaDescription', type: 'text', rows: 2, validation: (r) => r.max(160)}),
    defineField({name: 'shareImage', type: 'image', options: {hotspot: true}}),
  ],
  options: {collapsible: true, collapsed: true},
})

/* ------------------------------------------------------------------ */
/* Taxonomy documents (reusable classification)                        */
/* ------------------------------------------------------------------ */

// Hierarchical taxonomy: a topic can have a parent topic.
const topic = defineType({
  name: 'topic',
  title: 'Topic',
  type: 'document',
  icon: TagIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({
      name: 'parent',
      type: 'reference',
      to: [{type: 'topic'}],
      description: 'Parent topic. Leave empty for a top-level topic.',
    }),
    defineField({name: 'description', type: 'text', rows: 2}),
  ],
  preview: {
    select: {title: 'title', parent: 'parent.title'},
    prepare: ({title, parent}) => ({title, subtitle: parent ? `↳ under ${parent}` : 'Top level'}),
  },
})

// Flat taxonomy: a competency the learner gains. No hierarchy needed.
const skill = defineType({
  name: 'skill',
  title: 'Skill',
  type: 'document',
  icon: BulbOutlineIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({name: 'description', type: 'text', rows: 2}),
  ],
})

// Faceted taxonomy dimension: a tool/framework/language used in the course.
const technology = defineType({
  name: 'technology',
  title: 'Technology',
  type: 'document',
  icon: CodeIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({
      name: 'category',
      type: 'string',
      options: {
        list: [
          {title: 'Language', value: 'language'},
          {title: 'Framework', value: 'framework'},
          {title: 'Library', value: 'library'},
          {title: 'Platform', value: 'platform'},
          {title: 'Tool', value: 'tool'},
        ],
        layout: 'radio',
      },
    }),
    defineField({name: 'url', type: 'url', validation: (r) => r.uri({scheme: ['http', 'https']})}),
    defineField({name: 'description', type: 'text', rows: 2}),
  ],
  preview: {
    select: {title: 'title', subtitle: 'category'},
  },
})

/* ------------------------------------------------------------------ */
/* People (reusable authors / instructors)                             */
/* ------------------------------------------------------------------ */

const person = defineType({
  name: 'person',
  title: 'Person',
  type: 'document',
  icon: UserIcon,
  fields: [
    defineField({name: 'name', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'name'}, validation: (r) => r.required()}),
    defineField({name: 'role', type: 'string', description: 'e.g. Instructor, Author, Reviewer'}),
    defineField({name: 'bio', type: 'text', rows: 3}),
    defineField({name: 'avatar', type: 'image', options: {hotspot: true}}),
    defineField({
      name: 'links',
      type: 'array',
      of: [defineArrayMember({type: 'url'})],
    }),
  ],
  preview: {select: {title: 'name', subtitle: 'role', media: 'avatar'}},
})

/* ------------------------------------------------------------------ */
/* Resource (reusable learning material — the reuse win)               */
/* ------------------------------------------------------------------ */

// One resource document = one source of truth. The same video or doc can be
// referenced by many lessons; update the URL once and every lesson follows.
const resource = defineType({
  name: 'resource',
  title: 'Resource',
  type: 'document',
  icon: PlayIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({
      name: 'resourceType',
      type: 'string',
      options: {
        list: [
          {title: 'Video', value: 'video'},
          {title: 'Documentation', value: 'documentation'},
          {title: 'Article', value: 'article'},
          {title: 'Course', value: 'course'},
          {title: 'Repository', value: 'repository'},
          {title: 'Paper', value: 'paper'},
          {title: 'Tool', value: 'tool'},
        ],
      },
      validation: (r) => r.required(),
    }),
    defineField({
      name: 'url',
      type: 'url',
      validation: (r) => r.uri({scheme: ['http', 'https']}).required(),
    }),
    defineField({name: 'source', type: 'string', description: 'Publisher, e.g. Anthropic, LangChain, YouTube'}),
    defineField({name: 'authorName', type: 'string'}),
    defineField({
      name: 'durationMinutes',
      type: 'number',
      description: 'For videos/courses. Approximate runtime in minutes.',
      hidden: ({parent}) => !['video', 'course'].includes(parent?.resourceType),
    }),
    defineField({name: 'note', type: 'text', rows: 2, description: 'Why this resource is worth the learner’s time.'}),
    defineField({
      name: 'topics',
      type: 'array',
      of: [defineArrayMember({type: 'reference', to: [{type: 'topic'}]})],
    }),
  ],
  preview: {
    select: {title: 'title', type: 'resourceType', source: 'source'},
    prepare: ({title, type, source}) => ({title, subtitle: [type, source].filter(Boolean).join(' · ')}),
  },
})

/* ------------------------------------------------------------------ */
/* Project milestone (a "buildup" step of the capstone)                */
/* ------------------------------------------------------------------ */

// Each milestone is one increment of the capstone project, paired with the
// module that teaches what you need for it. Finishing every milestone in
// order = a finished project.
const projectMilestone = defineType({
  name: 'projectMilestone',
  title: 'Project milestone',
  type: 'document',
  icon: CheckmarkCircleIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({
      name: 'goal',
      type: 'text',
      rows: 3,
      description: 'What you build in this step.',
      validation: (r) => r.required(),
    }),
    defineField({
      name: 'deliverable',
      type: 'text',
      rows: 2,
      description: 'The concrete artifact you end this step with.',
    }),
    defineField({
      name: 'acceptanceCriteria',
      title: 'Acceptance criteria',
      type: 'array',
      of: [defineArrayMember({type: 'string'})],
      description: 'How you know the milestone is genuinely done.',
    }),
    defineField({name: 'buildNotes', title: 'Build notes', type: 'blockContent'}),
    defineField({name: 'estimatedMinutes', type: 'number'}),
  ],
  preview: {
    select: {title: 'title', subtitle: 'goal'},
  },
})

/* ------------------------------------------------------------------ */
/* Lesson                                                              */
/* ------------------------------------------------------------------ */

const lesson = defineType({
  name: 'lesson',
  title: 'Lesson',
  type: 'document',
  icon: DocumentTextIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({
      name: 'lessonType',
      title: 'Lesson type',
      type: 'string',
      description: 'Semantic role of the lesson, not its layout.',
      options: {
        list: [
          {title: 'Concept', value: 'concept'},
          {title: 'Hands-on', value: 'handsOn'},
          {title: 'Assessment', value: 'assessment'},
        ],
        layout: 'radio',
      },
      initialValue: 'concept',
    }),
    defineField({
      name: 'objectives',
      type: 'array',
      of: [defineArrayMember({type: 'string'})],
    }),
    defineField({name: 'body', type: 'blockContent'}),
    defineField({
      name: 'resources',
      description: 'Reusable materials for this lesson (references, not copies).',
      type: 'array',
      of: [defineArrayMember({type: 'reference', to: [{type: 'resource'}]})],
    }),
    defineField({name: 'estimatedMinutes', type: 'number'}),
  ],
  preview: {
    select: {title: 'title', subtitle: 'lessonType'},
  },
})

/* ------------------------------------------------------------------ */
/* Module                                                              */
/* ------------------------------------------------------------------ */

const module = defineType({
  name: 'module',
  title: 'Module',
  type: 'document',
  icon: BlockElementIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({name: 'summary', type: 'text', rows: 3}),
    defineField({
      name: 'objectives',
      title: 'Learning objectives',
      type: 'array',
      of: [defineArrayMember({type: 'string'})],
    }),
    defineField({
      name: 'lessons',
      description: 'Ordered — array order IS the lesson sequence.',
      type: 'array',
      of: [defineArrayMember({type: 'reference', to: [{type: 'lesson'}]})],
    }),
    defineField({
      name: 'milestone',
      title: 'Build milestone',
      description: 'The capstone step you complete after this module.',
      type: 'reference',
      to: [{type: 'projectMilestone'}],
    }),
    defineField({name: 'estimatedMinutes', type: 'number'}),
  ],
  preview: {
    select: {title: 'title', lesson0: 'lessons.0.title'},
    prepare: ({title, lesson0}) => ({title, subtitle: lesson0 ? `Starts: ${lesson0}` : 'No lessons yet'}),
  },
})

/* ------------------------------------------------------------------ */
/* Project (the capstone)                                              */
/* ------------------------------------------------------------------ */

const project = defineType({
  name: 'project',
  title: 'Capstone project',
  type: 'document',
  icon: RocketIcon,
  fields: [
    defineField({name: 'title', type: 'string', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({name: 'tagline', type: 'string'}),
    defineField({name: 'overview', type: 'blockContent'}),
    defineField({name: 'problemStatement', type: 'text', rows: 3}),
    defineField({
      name: 'techStack',
      type: 'array',
      of: [defineArrayMember({type: 'reference', to: [{type: 'technology'}]})],
    }),
    defineField({
      name: 'milestones',
      description: 'Ordered buildup — each references a module’s build milestone.',
      type: 'array',
      of: [defineArrayMember({type: 'reference', to: [{type: 'projectMilestone'}]})],
    }),
    defineField({name: 'repositoryUrl', type: 'url', validation: (r) => r.uri({scheme: ['http', 'https']})}),
    defineField({
      name: 'successCriteria',
      type: 'array',
      of: [defineArrayMember({type: 'string'})],
    }),
    defineField({name: 'finalDeliverable', type: 'blockContent'}),
  ],
  preview: {select: {title: 'title', subtitle: 'tagline'}},
})

/* ------------------------------------------------------------------ */
/* Course (the top-level document)                                     */
/* ------------------------------------------------------------------ */

const course = defineType({
  name: 'course',
  title: 'Course',
  type: 'document',
  icon: RocketIcon,
  groups: [
    {name: 'content', title: 'Content', default: true},
    {name: 'curriculum', title: 'Curriculum'},
    {name: 'taxonomy', title: 'Taxonomy'},
    {name: 'seo', title: 'SEO'},
  ],
  fields: [
    defineField({name: 'title', type: 'string', group: 'content', validation: (r) => r.required()}),
    defineField({name: 'slug', type: 'slug', group: 'content', options: {source: 'title'}, validation: (r) => r.required()}),
    defineField({name: 'tagline', type: 'string', group: 'content'}),
    defineField({name: 'description', type: 'blockContent', group: 'content'}),
    defineField({
      name: 'level',
      type: 'string',
      group: 'content',
      options: {
        list: [
          {title: 'Beginner', value: 'beginner'},
          {title: 'Intermediate', value: 'intermediate'},
          {title: 'Advanced', value: 'advanced'},
        ],
        layout: 'radio',
      },
      initialValue: 'intermediate',
    }),
    defineField({name: 'language', type: 'string', group: 'content', initialValue: 'English'}),
    defineField({name: 'estimatedHours', type: 'number', group: 'content'}),
    defineField({
      name: 'learningObjectives',
      type: 'array',
      group: 'content',
      of: [defineArrayMember({type: 'string'})],
    }),
    defineField({
      name: 'prerequisites',
      type: 'array',
      group: 'content',
      of: [defineArrayMember({type: 'string'})],
    }),
    defineField({
      name: 'authors',
      type: 'array',
      group: 'content',
      of: [defineArrayMember({type: 'reference', to: [{type: 'person'}]})],
    }),
    defineField({
      name: 'heroVideo',
      title: 'Hero video',
      type: 'reference',
      group: 'content',
      to: [{type: 'resource'}],
      description: 'An intro/overview video (a reusable resource).',
    }),
    defineField({
      name: 'modules',
      description: 'Ordered — array order IS the module sequence.',
      type: 'array',
      group: 'curriculum',
      of: [defineArrayMember({type: 'reference', to: [{type: 'module'}]})],
      validation: (r) => r.required().min(1),
    }),
    defineField({
      name: 'capstone',
      title: 'Capstone project',
      type: 'reference',
      group: 'curriculum',
      to: [{type: 'project'}],
    }),
    defineField({
      name: 'primaryTopic',
      title: 'Primary topic',
      type: 'reference',
      group: 'taxonomy',
      to: [{type: 'topic'}],
    }),
    defineField({
      name: 'topics',
      type: 'array',
      group: 'taxonomy',
      of: [defineArrayMember({type: 'reference', to: [{type: 'topic'}]})],
    }),
    defineField({
      name: 'skillsGained',
      title: 'Skills gained',
      type: 'array',
      group: 'taxonomy',
      of: [defineArrayMember({type: 'reference', to: [{type: 'skill'}]})],
    }),
    defineField({
      name: 'technologies',
      type: 'array',
      group: 'taxonomy',
      of: [defineArrayMember({type: 'reference', to: [{type: 'technology'}]})],
    }),
    defineField({name: 'seo', type: 'seo', group: 'seo'}),
  ],
  preview: {
    select: {title: 'title', subtitle: 'tagline', media: 'seo.shareImage'},
  },
})

/* ------------------------------------------------------------------ */
/* Export                                                              */
/* ------------------------------------------------------------------ */

export const schemaTypes = [
  // documents
  course,
  module,
  lesson,
  resource,
  project,
  projectMilestone,
  topic,
  skill,
  technology,
  person,
  // objects
  blockContent,
  codeBlock,
  seo,
]
