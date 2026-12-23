---
name: firecrawl/firecrawl
kind: repo
url: 'https://github.com/firecrawl/firecrawl'
area: Agentic AI
addedOn: '2026-12-21'
description: 'Firecrawl is the knowledge infrastructure to make your agents smarter. It connects your agents to the web, and to Alexandria, our library of everything else.'
tags:
  - ai
  - ai-agents
  - ai-crawler
  - ai-scraping
  - ai-search
whyUseful: |
  **223k stars** on GitHub, written mostly in TypeScript, AGPL-3.0 license, last updated 2026-12-23.

  Topics: `ai`, `ai-agents`, `ai-crawler`, `ai-scraping`, `ai-search`, `crawler`, `data-extraction`, `html-to-markdown`.

  Picked from the most-starred, recently active repositories in **Agentic AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  git clone https://github.com/firecrawl/firecrawl
  ```

  Then follow the install steps in the [README](https://github.com/firecrawl/firecrawl#readme).
usage: |
  `serve` answers the Firecrawl v2 API on port 3002, so code written for Firecrawl runs against it unchanged and local routes need no API key.

  ```bash
  firecrawl-local serve
  ```

  Point any Firecrawl SDK at it by setting the API URL.

  ```python
  from firecrawl import Firecrawl

  app = Firecrawl(api_url="http://localhost:3002")
  print(app.scrape("https://firecrawl.dev").markdown)
  ```

  The [Firecrawl Local README](https://github.com/firecrawl/firecrawl/blob/main/apps/local) covers every command and option, the security defaults for `serve` and running it in Docker. Move to [Firecrawl Cloud](#firecrawl-cloud) when you need structured JSON, Interact, the Agent or scale beyond one machine.

  ---
---
