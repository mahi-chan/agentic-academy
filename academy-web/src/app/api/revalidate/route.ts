// Static export can't run server webhooks, so this is a no-op static endpoint.
// The site is rebuilt to pick up content changes (push to your host, or trigger
// a rebuild). If you later move to an SSR host, restore a POST handler here.
export const dynamic = 'force-static'

export async function GET() {
  return Response.json({ok: true, note: 'Static site — rebuild to publish content changes.'})
}
