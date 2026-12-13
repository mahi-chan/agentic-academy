# Deploying Agentic Academy

`academy-web` is a **static site** (`output: 'export'` in `next.config.ts`).
`npm run build` writes plain HTML/CSS/JS to `academy-web/out`. Content lives in the repo,
so **no Sanity project, token or environment variable is needed** any more.

Every merge into `master` (one per night from the daily content run) should trigger a
rebuild on your host. Connect the host to the GitHub repo so pushes to `master` redeploy.

## Cloudflare Workers (the config in this repo)

`academy-web/wrangler.jsonc` points static assets at `./out`. In the Workers build
settings:

- Root directory: `academy-web`
- Build command: `npm ci && npm run build`
- Deploy command: `npx wrangler deploy`
- Production branch: `master`

You can delete the old `NEXT_PUBLIC_SANITY_*` variables; they are no longer read.

## Cloudflare Pages

Workers & Pages → Create → Pages → Connect to Git, then:

- Framework preset: Next.js (Static HTML Export)
- Root directory: `academy-web`
- Build command: `npm run build`
- Build output directory: `out`

## Vercel

New Project → import the repo → Root Directory `academy-web`. Vercel detects Next.js and
redeploys on every push to `master`.

## Netlify

New site from Git → base directory `academy-web`, build command `npm run build`, publish
directory `academy-web/out`.

## Quick previews (nothing to deploy)

```bash
cd academy-web
npm run dev -- -H 0.0.0.0           # open http://<your-LAN-IP>:3000 on a phone
npx cloudflared tunnel --url http://localhost:3000   # temporary public link
```
