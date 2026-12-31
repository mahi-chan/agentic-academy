---
name: puppeteer/puppeteer
kind: tool
url: 'https://github.com/puppeteer/puppeteer'
area: CSE
addedOn: '2026-12-31'
category: Developer tools
pricing: 'Free, open source (Apache-2.0)'
description: JavaScript API for Chrome and Firefox
tags:
  - automation
  - chrome
  - chromium
  - developer-tools
  - firefox
whyUseful: |
  **96k stars** on GitHub, written mostly in TypeScript, Apache-2.0 license, last updated 2026-12-31.

  Topics: `automation`, `chrome`, `chromium`, `developer-tools`, `firefox`, `headless-chrome`, `node-module`, `testing`.

  Picked from the most-starred, recently active tools in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  ```bash npm2yarn
  npm i puppeteer # Downloads compatible Chrome during installation.
  npm i puppeteer-core # Alternatively, install as a library, without downloading Chrome.
  ```

  :::note

  Modern package managers (including npm (see the [RFC](https://github.com/npm/rfcs/pull/868)), pnpm, Yarn, Bun, and Deno) block dependency install scripts by default. If the install script is blocked, Puppeteer will not download the browser during installation, leading to runtime errors.

  You can manually download the required browsers after installation by running:

  ```bash npm2yarn
  npx puppeteer browsers install
  ```

  Alternatively, you can configure your package manager to allow the install script to run (for example, with npm, by adding `"puppeteer"` to `"allowScripts"` in your `package.json`).

  :::

  Full and current steps are in the [README](https://github.com/puppeteer/puppeteer#readme).
usage: |
  ```ts
  import puppeteer from 'puppeteer';
  // Or import puppeteer from 'puppeteer-core';

  // Launch the browser and open a new blank page.
  const browser = await puppeteer.launch();
  const page = await browser.newPage();

  // Navigate the page to a URL.
  await page.goto('https://developer.chrome.com/');

  // Set the screen size.
  await page.setViewport({width: 1080, height: 1024});

  // Open the search menu using the keyboard.
  await page.keyboard.press('/');

  // Type into search box using accessible input name.
  await page.locator('::-p-aria(Search)').fill('automate beyond recorder');

  // Wait and click on first result.
  await page.locator('.devsite-result-item-link').click();

  // Locate the full title with a unique string.
  const textSelector = await page
    .locator('::-p-text(Customize and automate)')
    .waitHandle();
  const fullTitle = await textSelector?.evaluate(el => el.textContent);

  // Print the full title.
  console.log('The title of this blog post is "%s".', fullTitle);

  await browser.close();
  ```
---
