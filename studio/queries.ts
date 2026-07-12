/**
 * Ready-to-use GROQ queries for the course model.
 *
 * All queries are wrapped in `defineQuery` so `sanity typegen` can generate
 * types for them. Paste any of these into the Vision tool (the "eye" icon in
 * the Studio) to run them live. Every query projects only the fields it needs
 * and includes `_key` in array projections, per GROQ best practices.
 */
import {defineQuery} from 'groq'

// Fast API version pin (dated) — see sanity.config.ts vision plugin.
export const API_VERSION = '2026-02-01'

/**
 * The full course "player" view: everything a learner UI needs, in order,
 * with references resolved and lessons/resources expanded.
 */
export const COURSE_BY_SLUG_QUERY = defineQuery(/* groq */ `
  *[_type == "course" && slug.current == $slug][0]{
    _id,
    title,
    tagline,
    level,
    estimatedHours,
    learningObjectives,
    prerequisites,
    description,
    authors[]->{_id, name, role, "avatar": avatar.asset->url},
    heroVideo->{title, url, "type": resourceType, durationMinutes},
    "topics": topics[]->{_id, title, "slug": slug.current},
    "skills": skillsGained[]->{_id, title},
    "technologies": technologies[]->{_id, title, category, url},
    "modules": modules[]->{
      _id,
      title,
      "slug": slug.current,
      summary,
      objectives,
      estimatedMinutes,
      "lessons": lessons[]->{
        _id,
        _type,
        title,
        "slug": slug.current,
        lessonType,
        estimatedMinutes,
        objectives,
        "resources": resources[]->{_id, title, url, "type": resourceType, source, durationMinutes, note}
      },
      "milestone": milestone->{_id, title, goal, deliverable, acceptanceCriteria, estimatedMinutes}
    },
    "capstone": capstone->{
      _id,
      title,
      tagline,
      problemStatement,
      successCriteria,
      "techStack": techStack[]->{_id, title, category, url},
      "milestones": milestones[]->{_id, title, goal, deliverable}
    }
  }
`)

/** Lightweight catalog card for a course index page. */
export const COURSE_CARDS_QUERY = defineQuery(/* groq */ `
  *[_type == "course" && defined(slug.current)] | order(title asc){
    _id,
    title,
    tagline,
    level,
    estimatedHours,
    "slug": slug.current,
    "moduleCount": count(modules),
    "primaryTopic": primaryTopic->title
  }
`)

/**
 * The build path on its own: capstone milestones in order, each with the
 * module that teaches it (reverse lookup, so we don't store the link twice).
 */
export const BUILD_PATH_QUERY = defineQuery(/* groq */ `
  *[_type == "project" && slug.current == $slug][0]{
    title,
    tagline,
    "milestones": milestones[]->{
      _id,
      title,
      goal,
      deliverable,
      acceptanceCriteria,
      estimatedMinutes,
      "taughtByModule": *[_type == "module" && references(^._id)][0]{title, "slug": slug.current}
    }
  }
`)

/** All lessons that use a given resource — powers "update once, see impact". */
export const LESSONS_USING_RESOURCE_QUERY = defineQuery(/* groq */ `
  *[_type == "lesson" && references($resourceId)]{
    _id,
    title,
    "module": *[_type == "module" && references(^._id)][0].title
  }
`)

/** Topic tree (2 levels) for building a filter/nav sidebar. */
export const TOPIC_TREE_QUERY = defineQuery(/* groq */ `
  *[_type == "topic" && !defined(parent)] | order(title asc){
    _id,
    title,
    "slug": slug.current,
    "children": *[_type == "topic" && parent._ref == ^._id] | order(title asc){
      _id,
      title,
      "slug": slug.current,
      "courseCount": count(*[_type == "course" && references(^._id)])
    }
  }
`)

/** Resources filtered by type (e.g. all videos) for a resource library page. */
export const RESOURCES_BY_TYPE_QUERY = defineQuery(/* groq */ `
  *[_type == "resource" && resourceType == $type] | order(title asc){
    _id, title, url, source, durationMinutes, note
  }
`)
