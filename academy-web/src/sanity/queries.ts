// Plain GROQ query strings. (We dropped next-sanity's `defineQuery` wrapper —
// it only added TypeGen typing we don't use, and its Next peer version clashed.)

// Catalog cards.
export const COURSES_QUERY =
  '*[_type == "course" && defined(slug.current)] | order(title asc){ _id, title, tagline, level, estimatedHours, "slug": slug.current, "moduleCount": count(modules), "primaryTopic": primaryTopic->title }'

// For generateStaticParams (course pages).
export const COURSE_SLUGS_QUERY =
  '*[_type == "course" && defined(slug.current)]{ "slug": slug.current }'

// For generateStaticParams (lesson pages) — every course + its ordered lessons.
export const ALL_LESSON_PATHS_QUERY =
  '*[_type == "course" && defined(slug.current)]{ "course": slug.current, "modules": modules[]->{ "lessons": lessons[]->{ "slug": slug.current } } }'

// Full course view: modules -> lessons + build milestone, plus capstone.
export const COURSE_QUERY =
  '*[_type == "course" && slug.current == $slug][0]{ _id, title, tagline, level, estimatedHours, learningObjectives, prerequisites, description, "technologies": technologies[]->{ _id, title }, "modules": modules[]->{ _id, title, "slug": slug.current, summary, "lessons": lessons[]->{ _id, title, "slug": slug.current, lessonType, estimatedMinutes }, "milestone": milestone->{ title, goal, deliverable, acceptanceCriteria } }, "capstone": capstone->{ title, tagline, problemStatement, successCriteria } }'

// Ordered lesson list for a course — used to compute prev/next and position.
export const COURSE_NAV_QUERY =
  '*[_type == "course" && slug.current == $slug][0]{ title, "modules": modules[]->{ "moduleTitle": title, "lessons": lessons[]->{ "slug": slug.current, title, lessonType, estimatedMinutes } } }'

// Single lesson, with a breadcrumb back to its module and course via reverse refs.
export const LESSON_QUERY =
  '*[_type == "lesson" && slug.current == $slug][0]{ _id, title, lessonType, estimatedMinutes, objectives, body, "resources": resources[]->{ _id, title, url, "type": resourceType, source, note, durationMinutes }, "parent": *[_type == "module" && references(^._id)][0]{ title, "course": *[_type == "course" && references(^._id)][0]{ title, "slug": slug.current } } }'
