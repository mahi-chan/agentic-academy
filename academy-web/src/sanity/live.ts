import { client } from './client'

const token = process.env.SANITY_API_READ_TOKEN

// Authenticated client for server-side fetches
const authClient = token ? client.withConfig({ token, useCdn: false }) : client

// Simplified fetch wrapper that matches the defineLive API shape ({ data }).
export async function sanityFetch<T = unknown>({
  query,
  params = {},
}: {
  query: string
  params?: Record<string, unknown>
  stega?: boolean
}): Promise<{ data: T }> {
  const data = await authClient.fetch<T>(query, params)
  return { data }
}

// No-op placeholder — live previews need React 19 useEffectEvent.
export function SanityLive() {
  return null
}
