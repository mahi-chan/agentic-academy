# Deploying Agentic Academy

Your platform is two apps that deploy to two places:

- `academy-web` (the site people visit) → deploy to **Vercel** (best host for Next.js).
- `studio` (where you edit courses) → deploy to **Sanity's** free hosting with one command.

Both are already responsive — they resize cleanly for phone, tablet, and desktop.

---

## No install required — pick a route (start here)

You do **not** need the Vercel CLI or any global install. Three ways, easiest first.

### 1. See it on your phone in ~60 seconds (nothing installed)

From `academy-web`, run the dev server on your network:
```
npm run dev -- -H 0.0.0.0
```
Find your PC's IPv4 address (`ipconfig` on Windows, e.g. `192.168.1.24`) and open
`http://192.168.1.24:3000` on any phone/tablet on the same Wi-Fi.

### 2. A public link, still nothing installed (npx tunnel)

With the dev server running, open a second terminal:
```
npx localtunnel --port 3000
```
or
```
npx cloudflared tunnel --url http://localhost:3000
```
`npx` downloads-and-runs once — no permanent install — and prints a public `https://…`
URL you can open on any device or send to someone. Your PC must stay on while it's shared.

### 3. A permanent site with NO local install (GitHub → cloud dashboard)

The build runs in the host's cloud, so nothing is installed on your machine.

1. Put the project on GitHub. Don't want the git command line? Use **GitHub Desktop**
   (a GUI app) to publish the folder.
2. On a host's website, choose "Import from GitHub" — pick whichever you like, they're
   all free for this and none need a CLI:
   - Vercel: https://vercel.com/new
   - Netlify: https://app.netlify.com/start
   - Cloudflare Pages: https://dash.cloudflare.com → Pages
   If you pushed the whole `academy` folder, set the project's **root/base directory** to
   `academy-web`.
3. In the dashboard, add the env vars listed below, then click Deploy.

The "Vercel CLI" option further down is optional — only if you ever want it.

---

## This project is now a static site

`academy-web` is configured for **static export** (`output: 'export'` in `next.config.ts`).
`npm run build` writes a folder of plain HTML/CSS/JS to `academy-web/out` — no server
needed, so it deploys anywhere. Trade-off: content changes show up after a rebuild (push,
or click "Retry deployment"), not instantly. For a course, that's ideal.

## Fixing the failed Cloudflare build

The build failed because Cloudflare ran `npx wrangler deploy` before anything was built,
so there were no static files. Pick one fix:

### Easiest — use Cloudflare Pages (not Workers)

Dashboard → Workers & Pages → Create → **Pages** → Connect to Git → pick your repo, then set:
- Framework preset: **Next.js (Static HTML Export)**
- Build command: `npx next build`
- Build output directory: `out`
- Root directory: `academy-web` (only if you pushed the whole `academy` folder)
- Environment variables: `NEXT_PUBLIC_SANITY_PROJECT_ID`, `NEXT_PUBLIC_SANITY_DATASET` = `production`,
  `NEXT_PUBLIC_SANITY_API_VERSION` = `2026-02-01`

Save → Deploy.

### Or keep your current Workers project

I added `academy-web/wrangler.jsonc` that points static assets at `./out`. In your Workers
build settings:
- Build command: `npm install && npm run build`
- Deploy command: `npx wrangler deploy`
- Add the same three env vars.

Now the build produces `./out` and `wrangler deploy` uploads it.

### Or switch to Netlify

New site from Git → base directory `academy-web`, build command `npm run build`, publish
directory `academy-web/out`, add the three env vars, deploy.

**Required either way:** the build reads your course content from Sanity, so the dataset
must be readable. From `studio/` run `npx sanity dataset visibility set production public`
first (or set a `SANITY_API_READ_TOKEN` env var in the host).

---

## Before you deploy (one-time)

Your course content must be in Sanity, and the site must be allowed to read it.

1. Make sure the content is imported (from `studio/`):
   ```
   npx sanity dataset import course-seed.ndjson production --replace
   ```
2. Make the dataset publicly readable (so the live site can read published content
   without a secret). From `studio/`:
   ```
   npx sanity dataset visibility set production public
   ```
   (Prefer to keep it private? Instead create a read token at
   https://www.sanity.io/manage → API → Tokens, and set it as `SANITY_API_READ_TOKEN`
   in Vercel below.)

---

## Deploy the site to Vercel

### Option A — Vercel CLI (fastest)

From `D:\academy\academy-web`:
```
npm install -g vercel
vercel login
vercel            # answer the prompts; creates the project
```
Then add your environment variables (either in the dashboard or via CLI):
```
vercel env add NEXT_PUBLIC_SANITY_PROJECT_ID       # paste your project id
vercel env add NEXT_PUBLIC_SANITY_DATASET          # production
vercel env add NEXT_PUBLIC_SANITY_API_VERSION      # 2026-02-01
```
Find your project id at https://www.sanity.io/manage (or in `studio/.env`).
Then ship a production build:
```
vercel --prod
```
Vercel prints a public URL like `https://academy-web-xxxx.vercel.app`. Open it on any device.

### Option B — GitHub + Vercel dashboard (nice for updates)

1. Put `academy-web` in a GitHub repo (or the whole `academy` folder).
2. Go to https://vercel.com → New Project → import the repo.
3. Set **Root Directory** to `academy-web` if you pushed the whole `academy` folder.
4. Add the three `NEXT_PUBLIC_SANITY_*` env vars above.
5. Deploy. Every future `git push` redeploys automatically.

### After it's live

Allow the browser to reach Sanity from your new domain (from `studio/`):
```
npx sanity cors add https://your-app.vercel.app --credentials
```

---

## Deploy the Studio (so you can edit courses from anywhere)

From `D:\academy\studio`:
```
npx sanity deploy
```
Pick a hostname; you'll get `https://your-name.sanity.studio`. Log in there from any
device to add or edit courses, and the live site updates.

---

## See it on other devices RIGHT NOW (no deploy)

**Same Wi-Fi (phone/tablet):** run the dev server bound to your network, from `academy-web`:
```
npm run dev -- -H 0.0.0.0
```
Find your computer's local IP (Windows: `ipconfig` → IPv4, e.g. `192.168.1.24`), then on
your phone open `http://192.168.1.24:3000`.

**A temporary public link (any network):** with the dev server running, in another terminal:
```
npx localtunnel --port 3000
```
It prints a shareable `https://…loca.lt` URL. (For a permanent URL, use Vercel above.)

---

## Let Antigravity deploy it for you

Open `D:\academy` in Antigravity and paste:

> Deploy this project. The site is in `academy-web` (Next.js 15) and the CMS is in
> `studio` (Sanity). Do: 1) confirm content is imported into the `production` dataset
> and make the dataset public. 2) In `academy-web`, install the Vercel CLI, run
> `vercel`, set env vars `NEXT_PUBLIC_SANITY_PROJECT_ID`, `NEXT_PUBLIC_SANITY_DATASET=production`,
> `NEXT_PUBLIC_SANITY_API_VERSION=2026-02-01`, then `vercel --prod`. 3) Add the resulting
> URL to Sanity CORS. 4) In `studio`, run `npx sanity deploy`. Pause and ask me to log in
> to Vercel and Sanity when prompted, and give me both final URLs at the end.

It will run the commands and open the browser; you just approve steps and log in when asked.

---

## Notes

- The only things no tool can do for you are the logins: your Vercel account and your
  Sanity account. Everything else is automatable.
- The site renders published content, so remember to publish (not just draft) documents
  in the Studio, or import with the seed as above.
