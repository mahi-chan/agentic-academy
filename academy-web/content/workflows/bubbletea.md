---
name: charmbracelet/bubbletea
kind: tool
url: 'https://github.com/charmbracelet/bubbletea'
area: CSE
addedOn: '2027-01-01'
category: Terminal
pricing: 'Free, open source (MIT)'
description: "A powerful little TUI framework \U0001F3D7"
tags:
  - cli
  - elm-architecture
  - framework
  - functional
  - go
whyUseful: |
  **46k stars** on GitHub, written mostly in Go, MIT license, last updated 2027-01-01.

  Topics: `cli`, `elm-architecture`, `framework`, `functional`, `go`, `golang`, `hacktoberfest`, `tui`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash
  git clone https://github.com/charmbracelet/bubbletea
  ```

  Then follow the install steps in the [README](https://github.com/charmbracelet/bubbletea#readme).
usage: |
  Bubble Tea is based on the functional design paradigms of [The Elm
  Architecture][elm], which happens to work nicely with Go. It's a delightful way
  to build applications.

  This tutorial assumes you have a working knowledge of Go.

  By the way, the non-annotated source code for this program is available
  [on GitHub][tut-source].

  [elm]: https://guide.elm-lang.org/architecture/
  [tut-source]: https://github.com/charmbracelet/bubbletea/tree/main/tutorials/basics

  **Enough! Let's get to it.**
  For this tutorial, we're making a shopping list.

  To start we'll define our package and import some libraries. Our only external
  import will be the Bubble Tea library, which we'll call `tea` for short.

  ```go
  package main

  // These imports will be used later in the tutorial. If you save the file
  // now, Go might complain they are unused, but that's fine.
  // You may also need to run `go mod tidy` to download bubbletea and its
  // dependencies.
  import (
      "fmt"
      "os"

      tea "charm.land/bubbletea/v2"
  )
  ```

  Bubble Tea programs are comprised of a **model** that describes the application
  state and three simple methods on that model:

  - **Init**, a function that returns an initial command for the application to run.
  - **Update**, a function that handles incoming events and updates the model accordingly.
  - **View**, a function that renders the UI based on the data in the model.
---
