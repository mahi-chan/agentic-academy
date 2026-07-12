import {defineConfig} from 'sanity'
import {structureTool} from 'sanity/structure'
import {visionTool} from '@sanity/vision'
import {schemaTypes} from './schemaTypes'
import {structure} from './structure'

// Studio configuration.
// projectId + dataset come from environment variables so the same code
// runs against any Sanity project. Copy .env.example to .env and fill in
// your projectId (create one for free at https://www.sanity.io/manage).
export default defineConfig({
  name: 'default',
  title: 'Agentic Academy Studio',

  projectId: process.env.SANITY_STUDIO_PROJECT_ID || 'REPLACE_WITH_PROJECT_ID',
  dataset: process.env.SANITY_STUDIO_DATASET || 'production',

  plugins: [
    // Custom desk structure groups content by role (curriculum vs taxonomy).
    structureTool({structure}),
    // Vision lets you run the GROQ queries in queries.ts right inside the Studio.
    visionTool({defaultApiVersion: '2026-02-01'}),
  ],

  schema: {
    types: schemaTypes,
  },
})
