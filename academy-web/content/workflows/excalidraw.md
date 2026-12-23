---
name: excalidraw/excalidraw
kind: tool
url: 'https://github.com/excalidraw/excalidraw'
area: CSE
addedOn: '2026-12-21'
category: Productivity
pricing: 'Free, open source (MIT)'
description: Virtual whiteboard for sketching hand-drawn like diagrams
tags:
  - canvas
  - collaboration
  - diagrams
  - drawing
  - hacktoberfest
whyUseful: |
  **138k stars** on GitHub, written mostly in TypeScript, MIT license, last updated 2026-12-23.

  Topics: `canvas`, `collaboration`, `diagrams`, `drawing`, `hacktoberfest`, `productivity`, `whiteboard`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Note:** the following instructions are for installing the Excalidraw [npm package](https://www.npmjs.com/package/@excalidraw/excalidraw) when integrating Excalidraw into your own app. To run the repository locally for development, please refer to our [Development Guide](https://plus.excalidraw.com/docs/sdk/development).

  Use `npm`, `yarn` or `pnpm` to install the package.

  ```bash
  npm install react react-dom @excalidraw/excalidraw
  **or**
  yarn add react react-dom @excalidraw/excalidraw
  **or**
  pnpm add react react-dom @excalidraw/excalidraw
  ```

  To try unreleased changes, use `@excalidraw/excalidraw@next`.

  ```tsx
  import { Excalidraw } from "@excalidraw/excalidraw";
  import "@excalidraw/excalidraw/index.css";

  export default function App() {
    return (
      
        
      
    );
  }
  ```

  Excalidraw fills its parent, so the parent needs a height. See [installation](https://plus.excalidraw.com/docs/sdk/excalidraw/installation) and [integration](https://plus.excalidraw.com/docs/sdk/excalidraw/integration) for Next.js and other setups.

  Full and current steps are in the [README](https://github.com/excalidraw/excalidraw#readme).
usage: |
  The [README](https://github.com/excalidraw/excalidraw#readme) shows how to use it, with examples.
---
