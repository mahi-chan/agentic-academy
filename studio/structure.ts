import type {StructureResolver} from 'sanity/structure'
import {
  RocketIcon,
  BlockElementIcon,
  DocumentTextIcon,
  CheckmarkCircleIcon,
  PlayIcon,
  TagIcon,
  BulbOutlineIcon,
  CodeIcon,
  UserIcon,
} from '@sanity/icons'

// Groups content by the job it does: the curriculum you learn from, the
// capstone you build, the taxonomy that classifies everything, and people.
export const structure: StructureResolver = (S) =>
  S.list()
    .title('Content')
    .items([
      S.listItem().title('Courses').icon(RocketIcon).child(S.documentTypeList('course').title('Courses')),
      S.listItem().title('Modules').icon(BlockElementIcon).child(S.documentTypeList('module').title('Modules')),
      S.listItem().title('Lessons').icon(DocumentTextIcon).child(S.documentTypeList('lesson').title('Lessons')),
      S.divider(),
      S.listItem().title('Capstone projects').icon(RocketIcon).child(S.documentTypeList('project').title('Capstone projects')),
      S.listItem().title('Build milestones').icon(CheckmarkCircleIcon).child(S.documentTypeList('projectMilestone').title('Build milestones')),
      S.listItem().title('Resources').icon(PlayIcon).child(S.documentTypeList('resource').title('Resources')),
      S.divider(),
      S.listItem()
        .title('Taxonomy')
        .icon(TagIcon)
        .child(
          S.list()
            .title('Taxonomy')
            .items([
              S.listItem().title('Topics').icon(TagIcon).child(S.documentTypeList('topic').title('Topics')),
              S.listItem().title('Skills').icon(BulbOutlineIcon).child(S.documentTypeList('skill').title('Skills')),
              S.listItem().title('Technologies').icon(CodeIcon).child(S.documentTypeList('technology').title('Technologies')),
            ]),
        ),
      S.listItem().title('People').icon(UserIcon).child(S.documentTypeList('person').title('People')),
    ])
