---
name: etcd-io/etcd
kind: repo
url: 'https://github.com/etcd-io/etcd'
area: CSE
addedOn: '2027-01-01'
description: Distributed reliable key-value store for the most critical data of a distributed system
tags:
  - cncf
  - consensus
  - database
  - distributed-database
  - distributed-systems
whyUseful: |
  **53k stars** on GitHub, written mostly in Go, Apache-2.0 license, last updated 2026-12-28.

  Topics: `cncf`, `consensus`, `database`, `distributed-database`, `distributed-systems`, `etcd`, `go`, `key-value`.

  Picked from the most-starred, recently active repositories in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Getting etcd**
  The easiest way to get etcd is to use one of the pre-built release binaries which are available for OSX, Linux, Windows, and Docker on the [release page][github-release].

  For more installation guides, please check out [operating etcd](https://etcd.io/docs/latest/op-guide).

  [github-release]: https://github.com/etcd-io/etcd/releases

  **Running etcd**
  First start a single-member cluster of etcd.

  If etcd is installed using the [pre-built release binaries][github-release], run it from the installation location as below:

  ```bash
  /tmp/etcd-download-test/etcd
  ```

  The etcd command can be simply run as such if it is moved to the system path as below:

  ```bash
  mv /tmp/etcd-download-test/etcd /usr/local/bin/
  etcd
  ```

  This will bring up etcd listening on port 2379 for client communication and on port 2380 for server-to-server communication.

  Next, let's set a single key, and then retrieve it:

  ```bash
  etcdctl put mykey "this is awesome"
  etcdctl get mykey
  ```

  etcd is now running and serving client requests. For more, please check out:

  * [Animated quick demo](https://etcd.io/docs/latest/demo)

  **etcd TCP ports**
  The [official etcd ports][iana-ports] are 2379 for client requests, and 2380 for peer communication.

  Full and current steps are in the [README](https://github.com/etcd-io/etcd#readme).
usage: |
  First start a single-member cluster of etcd.

  If etcd is installed using the [pre-built release binaries][github-release], run it from the installation location as below:

  ```bash
  /tmp/etcd-download-test/etcd
  ```

  The etcd command can be simply run as such if it is moved to the system path as below:

  ```bash
  mv /tmp/etcd-download-test/etcd /usr/local/bin/
  etcd
  ```

  This will bring up etcd listening on port 2379 for client communication and on port 2380 for server-to-server communication.

  Next, let's set a single key, and then retrieve it:

  ```bash
  etcdctl put mykey "this is awesome"
  etcdctl get mykey
  ```

  etcd is now running and serving client requests. For more, please check out:

  * [Animated quick demo](https://etcd.io/docs/latest/demo)
---
