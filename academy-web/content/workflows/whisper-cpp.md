---
name: ggml-org/whisper.cpp
kind: repo
url: 'https://github.com/ggml-org/whisper.cpp'
area: AI
addedOn: '2026-12-27'
description: Port of OpenAI's Whisper model in C/C++
tags:
  - inference
  - openai
  - speech-recognition
  - speech-to-text
  - transformer
whyUseful: |
  **57k stars** on GitHub, written mostly in C++, MIT license, last updated 2026-12-11.

  Topics: `inference`, `openai`, `speech-recognition`, `speech-to-text`, `transformer`, `whisper`.

  Picked from the most-starred, recently active repositories in **AI** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  First clone the repository:

  ```bash
  git clone https://github.com/ggml-org/whisper.cpp.git
  ```

  Navigate into the directory:

  ```
  cd whisper.cpp
  ```

  Then, download one of the Whisper [models](https://github.com/ggml-org/whisper.cpp/blob/master/models/README.md) converted in [`ggml` format](#ggml-format). For example:

  ```bash
  sh ./models/download-ggml-model.sh base.en
  ```

  Now build the [whisper-cli](https://github.com/ggml-org/whisper.cpp/blob/master/examples/cli) example and transcribe an audio file like this:

  ```bash
  **build the project**
  cmake -B build
  cmake --build build -j --config Release

  **transcribe an audio file**
  ./build/bin/whisper-cli -f samples/jfk.wav
  ```

  ---

  For a quick demo, simply run `make base.en`.

  The command downloads the `base.en` model converted to custom `ggml` format and runs the inference on all `.wav` samples in the folder `samples`.

  For detailed usage instructions, run: `./build/bin/whisper-cli -h`

  Note that the [whisper-cli](https://github.com/ggml-org/whisper.cpp/blob/master/examples/cli) example currently runs only with 16-bit WAV files, so make sure to convert your input before running the tool.
  For example, you can use `ffmpeg` like this:

  Full and current steps are in the [README](https://github.com/ggml-org/whisper.cpp#readme).
usage: |
  | Model  | Disk    | Mem     |
  | ------ | ------- | ------- |
  | tiny   | 75 MiB  | ~273 MB |
  | base   | 142 MiB | ~388 MB |
  | small  | 466 MiB | ~852 MB |
  | medium | 1.5 GiB | ~2.1 GB |
  | large  | 2.9 GiB | ~3.9 GB |
---
