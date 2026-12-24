---
name: redis/redis
kind: repo
url: 'https://github.com/redis/redis'
area: CSE
addedOn: '2026-12-24'
description: 'For developers, who are building real-time data-driven applications, Redis is the preferred, fastest, and most feature-rich cache, data structure server, and document and vector query engine.'
tags:
  - cache
  - caching
  - database
  - distributed-systems
  - in-memory
whyUseful: |
  **78k stars** on GitHub, written mostly in C, last updated 2026-12-24.

  Topics: `cache`, `caching`, `database`, `distributed-systems`, `in-memory`, `in-memory-database`, `json`, `key-value`.

  Picked from the most-starred, recently active repositories in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  If you want to get up and running with Redis quickly without needing to build from source, use one of the following methods:

  - [**Redis Cloud**](https://cloud.redis.io/)
  - [**Official Redis Docker images (Alpine/Debian)**](https://hub.docker.com/_/redis)
    ```sh
    docker run -d -p 6379:6379 redis:latest
    ```
  - **Redis binary distributions**
    - [**Snap**](https://github.com/redis/redis-snap)
    - [**Homebrew**](https://github.com/redis/homebrew-redis)
    - [**RPM**](https://github.com/redis/redis-rpm)
    - [**Debian**](https://github.com/redis/redis-debian)
  - [**Redis quick start guides**](https://redis.io/docs/latest/develop/get-started/)

  If you prefer to [build Redis from source](#build-redis-from-source) - see instructions below.

  **Redis starter projects**
  To get started as quickly as possible in your language of choice, use one of the following starter projects:

  - [**Python (redis-py)**](https://github.com/redis-developer/redis-starter-python)
  - [**C#/.NET (NRedisStack/StackExchange.Redis)**](https://github.com/redis-developer/redis-starter-csharp)
  - [**Go (go-redis)**](https://github.com/redis-developer/redis-starter-go)
  - [**JavaScript (node-redis)**](https://github.com/redis-developer/redis-starter-js)
  - [**Java/Spring (Jedis)**](https://github.com/redis-developer/redis-starter-java)

  **Using Redis with client libraries**
  To connect your application to Redis, you will need a client library. Redis has documented client libraries in most popular languages, with community-supported client libraries in additional languages.

  - [**Python (redis-py)**](https://redis.io/docs/latest/develop/clients/redis-py/)
  - [**Python (RedisVL)**](https://redis.io/docs/latest/integrate/redisvl/)
  - [**C#/.NET (NRedisStack/StackExchange.Redis)**](https://redis.io/docs/latest/develop/clients/dotnet/)
  - [**JavaScript (node-redis)**](https://redis.io/docs/latest/develop/clients/nodejs/)
  - [**Java (Jedis)**](https://redis.io/docs/latest/develop/clients/jedis/)
  - [**Java (Lettuce)**](https://redis.io/docs/latest/develop/clients/lettuce/)
  - [**Go (go-redis)**](https://redis.io/docs/latest/develop/clients/go/)
  - [**PHP (Predis)**](https://redis.io/docs/latest/develop/clients/php/)
  - [**C (hiredis)**](https://redis.io/docs/latest/develop/clients/hiredis/)
  - [**Full list of client libraries**](https://redis.io/docs/latest/develop/clients/)

  Full and current steps are in the [README](https://github.com/redis/redis#readme).
usage: |
  ```sh
  export BUILD_TLS=yes            # optional — TLS support (needs OpenSSL dev libs)
  make -j "$(nproc)"

  **Release tarball (module config is baked into redis.conf):**
  ./src/redis-server redis.conf
  **From a git checkout, use the auto-generated module config instead:**
  ./src/redis-server redis-full.conf
  ```

  `make` (same as `make build` / `make all`) builds whatever is cloned under `modules/*/src` alongside Redis core. To build just the core data structures — even with modules cloned — use `make build redis`.

  > **`redis-server` won't start: "Error loading the extension" / can't open a
  > `.so`.** The config still lists modules that weren't built successfully — a
  > release tarball's `redis.conf` carries `loadmodule` lines for every bundled
  > module, and a module whose build failed leaves no `.so` behind. Either build
  > them (`make bootstrap && make`, or `make build ` for the one that failed), or
  > comment out everything that isn't Redis core in the config you pass: the
  > `loadmodule ` lines *and* that module's own settings below them (e.g.
  > `search-*`, `ts-*`, `bf-*`, `json-*`). Core-only alternative: `./src/redis-server`
  > with no config file, or `make build redis && ./src/redis-server redis.conf`
  > from a git checkout, where `redis.conf` has no module block at all.
---
