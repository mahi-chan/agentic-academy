---
name: foundry-rs/foundry
kind: repo
url: 'https://github.com/foundry-rs/foundry'
area: CSE
addedOn: '2026-12-18'
description: 'Foundry is a blazing fast, portable and modular toolkit for Ethereum application development written in Rust.'
tags:
  - alloy
  - blockchain
  - bytecode
  - compiler
  - compilers
whyUseful: |
  **11k stars** on GitHub, written mostly in Rust, Apache-2.0 license, last updated 2026-12-23.

  Topics: `alloy`, `blockchain`, `bytecode`, `compiler`, `compilers`, `dapp`, `eth`, `ethereum`.

  Picked from the most-starred, recently active repositories in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```sh
  curl -L https://foundry.paradigm.xyz | bash
  foundryup
  ```

  See the [installation guide](https://getfoundry.sh/getting-started/installation) for more details.

  Full and current steps are in the [README](https://github.com/foundry-rs/foundry#readme).
usage: |
  Initialize a new project, build and test:

  ```sh
  forge init counter && cd counter
  forge build
  forge test
  ```

  Interact with a live network:

  ```sh
  cast block-number --rpc-url https://eth.merkle.io
  cast balance vitalik.eth --ether --rpc-url https://eth.merkle.io
  ```

  Fork mainnet locally:

  ```sh
  anvil --fork-url https://eth.merkle.io
  ```

  Read the [Foundry Docs][foundry-docs] to learn more.

  **Solidity editor integration**
  With VS Code installed, run `forge lsp` from your Solidity project's terminal.
  Forge opens that project in a VS Code Extension Development Host with its bundled
  Solidity extension. No Foundry checkout, extension build, or separate Solar
  installation is needed. See the [editor guide](https://github.com/foundry-rs/foundry/blob/master/editors/README.md) for setup and
  client development.

  For other editors, configure the Solidity language server command as
  `forge lsp --stdio`. Bare `forge lsp` also retains server mode when standard input
  is redirected; `forge lsp --vscode` explicitly opens VS Code. Solar uses
  `foundry.toml`, workspace folders, remappings, and `evm_version` from the project
  automatically.

  Solar's default flycheck runs `forge lint --json` with the same Forge executable
  that started the server. Solar's existing `initializationOptions.forgePath`
  option overrides that executable.
---
