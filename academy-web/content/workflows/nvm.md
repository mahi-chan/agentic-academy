---
name: nvm-sh/nvm
kind: tool
url: 'https://github.com/nvm-sh/nvm'
area: CSE
addedOn: '2026-12-20'
category: Shell
pricing: 'Free, open source (MIT)'
description: Node Version Manager - POSIX-compliant bash script to manage multiple active node.js versions.
tags:
  - bash
  - install
  - lts
  - node
  - node-js
whyUseful: |
  **97k stars** on GitHub, written mostly in Shell, MIT license, last updated 2026-12-23.

  Topics: `bash`, `install`, `lts`, `node`, `node-js`, `nodejs`, `nvm`, `nvmrc`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Install & Update Script**
  To **install** or **update** nvm, you should run the [install script][2]. To do that, you may either download and run the script manually, or use the following [cURL](https://curl.se) or [Wget](https://www.gnu.org/software/wget/) command:
  ```sh
  curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.42.0/install.sh | bash
  ```
  ```sh
  wget -qO- https://raw.githubusercontent.com/nvm-sh/nvm/v0.42.0/install.sh | bash
  ```

  Running either of the above commands downloads a script and runs it. The script clones the nvm repository to `~/.nvm`, and attempts to add the source lines from the snippet below to the correct profile file (`~/.bashrc`, `~/.bash_profile`, `~/.bash_login`, `~/.zshrc`, or `~/.profile`). If you find the install script is updating the wrong profile file, set the `$PROFILE` env var to the profile file’s path, and then rerun the installation script.

  ```sh
  export NVM_DIR="$([ -z "${XDG_CONFIG_HOME-}" ] && printf %s "${HOME}/.nvm" || printf %s "${XDG_CONFIG_HOME}/nvm")"
  [ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh" # This loads nvm
  ```

  **Additional Notes**
  - If the environment variable `$XDG_CONFIG_HOME` is present, it will place the `nvm` files there.

  - You can add `--no-use` to the end of the above script to postpone using `nvm` until you manually [`use`](#usage) it:

  ```sh
  export NVM_DIR="$([ -z "${XDG_CONFIG_HOME-}" ] && printf %s "${HOME}/.nvm" || printf %s "${XDG_CONFIG_HOME}/nvm")"
  [ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh" --no-use # This loads nvm, without auto-using the default version
  ```

  - You can customize the install source, directory, profile, and version using the `NVM_SOURCE`, `NVM_DIR`, `PROFILE`, and `NODE_VERSION` variables.
  Eg: `curl ... | NVM_DIR="path/to/nvm"`. Ensure that the `NVM_DIR` does not contain a trailing slash.

  - The installer can use [`git`](https://git-scm.com/), `curl`, or `wget` to download `nvm`, whichever is available.

  - You can instruct the installer to not edit your shell config (for example if you already get completions via a [zsh nvm plugin](https://github.com/ohmyzsh/ohmyzsh/tree/master/plugins/nvm)) by setting `PROFILE=/dev/null` before running the `install.sh` script. Here's an example one-line command to do that: `PROFILE=/dev/null bash -c 'curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.42.0/install.sh | bash'`

  **Installing in Docker**
  When invoking bash as a non-interactive shell, like in a [Docker](https://www.docker.com) container, none of the regular profile files are sourced. In order to use `nvm`, `node`, and [`npm`](https://www.npmjs.com) like normal, you can instead specify the special `BASH_ENV` variable, which bash sources when invoked non-interactively.

  ```Dockerfile
  **Use bash for the shell**
  SHELL ["/bin/bash", "-o", "pipefail", "-c"]

  **Create a script file sourced by both interactive and non-interactive bash shells**
  ENV BASH_ENV="${HOME:-/root}/.bash_env"
  RUN touch "${BASH_ENV}"
  RUN echo '. "${BASH_ENV}"' >> ~/.bashrc

  **Download and install nvm**
  RUN curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.42.0/install.sh | PROFILE="${BASH_ENV}" bash
  RUN echo node > .nvmrc
  RUN nvm install
  ```

  Full and current steps are in the [README](https://github.com/nvm-sh/nvm#readme).
usage: |
  To download, compile, and install the latest release of node, do this:

  ```sh
  nvm install node # "node" is an alias for the latest version
  ```

  To install a specific version of node:

  ```sh
  nvm install 22.11.0 # or 24.0.0, etc
  ```

  To set an alias:

  ```sh
  nvm alias my_alias v22.11.0
  ```
  Make sure that your alias does not contain any spaces or slashes.

  The first version installed becomes the default. New shells will start with the default version of node (e.g., `nvm alias default`).

  You can list available versions using `ls-remote`:

  ```sh
  nvm ls-remote
  ```

  To hide versions below a given version, use `--min=`, or set `NVM_MIN` to the same kind of version, for example in your shell profile; `--min=` overrides it. `nvm install` and `nvm version-remote` accept it too, and fail rather than select a version below it:

  ```sh
  nvm ls-remote --min=20
  nvm ls-remote --only=lts --min=v18.2
  ```

  When no version or `--lts` filter is given, the list also marks the version the `node` alias would install, and every version that one of your own aliases would resolve to. Each kind of annotation always starts in the same column, so the output can be sliced with `cut -c` or similar tools:

  ```
          v20.9.0   (Latest LTS: Iron)                        (Aliases: work)
          v21.0.0
          v21.1.0
          v21.2.0                            (Latest: node)   (Aliases: default)
  ```
---
