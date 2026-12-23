---
name: vercel-labs/ui
kind: repo
url: 'https://github.com/vercel-labs/ui'
area: Agentic AI
addedOn: '2026-12-18'
description: A library of behaviors for agents to build and drive the next generation of user interfaces.
tags:
  - accessibility
  - agent
  - agents
  - ai
  - angular
whyUseful: |
  **9.2k stars** on GitHub, written mostly in TypeScript, Apache-2.0 license, last updated 2026-12-23.

  Topics: `accessibility`, `agent`, `agents`, `ai`, `angular`, `aria`, `behaviors`, `component`.

  Picked as repo of the day: it is one of the most-starred new repositories on GitHub this month. Read its README before you install it, and check what it needs access to.
setup: |
  UI SDK is in beta. Install core and the adapter for your framework:

  ```bash
  npm install @ui-sdk/react @ui-sdk/core
  ```

  For other frameworks, swap `@ui-sdk/react` for `@ui-sdk/vue`, `@ui-sdk/svelte`, `@ui-sdk/solid`, `@ui-sdk/web` or `@ui-sdk/angular`.

  Then give your agent the UI SDK skill:

  ```bash
  npx skills@latest add vercel-labs/ui --skill ui-sdk
  ```

  Full and current steps are in the [README](https://github.com/vercel-labs/ui#readme).
usage: |
  Every component in UI SDK is built from behaviors. You start by creating the primitive with behaviors.

  Don't worry, you don't need to learn how to write this. Your agents will. And we made them really good at it.

  ```ts
  import { createFocusRecovery, definePrimitive } from "@ui-sdk/core"

  const searchField = definePrimitive({
    name: "search-field",
    state: () => ({ value: "" }),
    api: (context) => ({
      set: (value: string) => context.store.set({ value }),
      recovery: createFocusRecovery({ fallback: () => context.element("input") }),
    }),
    slots: (slot) => ({
      input: slot({
        attrs: (state) => ({ value: state.value }),
        on: {
          input: (event, { api }) =>
            api.set((event.target as HTMLInputElement).value),
        },
      }),
      clear: slot({
        present: (state) => state.value !== "",
        attrs: () => ({ type: "button" }),
        press: ({ api }) => api.set(""),
        bind: (el, part) => part.api.recovery.bind(el, part),
      }),
    }),
  })

  export { searchField }
  ```

  Then render it in your framework with `createParts`. The parts are the same in every one.

  **React**
  ```tsx
  import { createParts } from "@ui-sdk/react/primitive"
  import { searchField } from "./search-field"

  const parts = createParts(searchField, { input: "input", clear: "button" })

  const SearchField = parts.Root
  const SearchFieldInput = parts.Input
  const SearchFieldClear = parts.Clear

  function Search() {
    return (
      
        
        Clear
      
    )
  }

  export { Search }
  ```
---
