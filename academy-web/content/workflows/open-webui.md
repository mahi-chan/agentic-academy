---
name: open-webui/open-webui
kind: repo
url: 'https://github.com/open-webui/open-webui'
area: AI
addedOn: '2026-12-28'
description: 'User-friendly AI Interface (Supports Ollama, OpenAI API, ...)'
tags:
  - ai
  - llm
  - llm-ui
  - llm-webui
  - llms
whyUseful: |
  **162k stars** on GitHub, written mostly in Svelte, last updated 2026-12-28.

  Topics: `ai`, `llm`, `llm-ui`, `llm-webui`, `llms`, `mcp`, `ollama`, `ollama-webui`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Python**
  ```bash
  **With uv installed (macOS/Linux)**
  DATA_DIR=~/.open-webui uvx --python 3.12 open-webui@latest serve

  **Or install and run with pip (Python 3.12)**
  pip install open-webui
  open-webui serve
  ```

  Then open [http://localhost:8080](https://localhost:8080).

  **Docker**
  ```bash
  docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway -v open-webui:/app/backend/data --name open-webui --restart always ghcr.io/open-webui/open-webui:main
  ```

  Then open [http://localhost:3000](https://localhost:3000).

  | Image tag | Includes                                                                                 |
  | --------- | ---------------------------------------------------------------------------------------- |
  | `:main`   | Standard image with local AI dependencies                                                |
  | `:slim`   | Lightweight image using external services for embeddings, document extraction, and voice |
  | `:cuda`   | Open WebUI with CUDA acceleration                                                        |
  | `:ollama` | Open WebUI bundled with Ollama                                                           |
  | `:dev`    | Latest development build                                                                 |

  Add these options to `docker run` before the image name as needed:

  | Option                                               | Purpose                                                                                  |
  | ---------------------------------------------------- | ---------------------------------------------------------------------------------------- |
  | `-e OLLAMA_BASE_URL=http://your-ollama-server:11434` | Connect to Ollama on another server                                                      |
  | `-e OPENAI_API_KEY=your_secret_key`                  | Set your OpenAI API key                                                                  |
  | `-e HF_HUB_OFFLINE=1`                                | Disable Hugging Face model downloads for offline use                                     |
  | `--gpus all`                                         | Enable Nvidia GPU access for `:cuda` or `:ollama`; requires the Nvidia Container Toolkit |

  See the [Docker installation guide](https://docs.openwebui.com/getting-started/quick-start/) for setup instructions and configuration options.

  **Desktop App**

  Full and current steps are in the [README](https://github.com/open-webui/open-webui#readme).
usage: |
  The [README](https://github.com/open-webui/open-webui#readme) shows how to use it, with examples.
---
