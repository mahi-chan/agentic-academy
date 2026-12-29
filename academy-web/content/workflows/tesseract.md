---
name: tesseract-ocr/tesseract
kind: repo
url: 'https://github.com/tesseract-ocr/tesseract'
area: AI
addedOn: '2026-12-29'
description: Tesseract Open Source OCR Engine (main repository)
tags:
  - hacktoberfest
  - lstm
  - machine-learning
  - ocr
  - ocr-engine
whyUseful: |
  **78k stars** on GitHub, written mostly in C++, Apache-2.0 license, last updated 2026-12-29.

  Topics: `hacktoberfest`, `lstm`, `machine-learning`, `ocr`, `ocr-engine`, `tesseract`, `tesseract-ocr`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  You can either [Install Tesseract via pre-built binary package](https://tesseract-ocr.github.io/tessdoc/Installation.html)
  or [build it from source](https://tesseract-ocr.github.io/tessdoc/Compiling.html).

  Before building Tesseract from source, please check that your system has a compiler which is one of the [supported compilers](https://tesseract-ocr.github.io/tessdoc/supported-compilers.html).

  Full and current steps are in the [README](https://github.com/tesseract-ocr/tesseract#readme).
usage: |
  Basic **[command line usage](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html)**:

      tesseract imagename outputbase [-l lang] [--oem ocrenginemode] [--psm pagesegmode] [configfiles...]

  For more information about the various command line options use `tesseract --help` or `man tesseract`.

  Examples can be found in the [documentation](https://tesseract-ocr.github.io/tessdoc/Command-Line-Usage.html#simplest-invocation-to-ocr-an-image).
---
