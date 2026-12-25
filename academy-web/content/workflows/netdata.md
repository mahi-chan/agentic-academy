---
name: netdata/netdata
kind: repo
url: 'https://github.com/netdata/netdata'
area: CSE
addedOn: '2026-12-25'
description: Full-stack observability · Metrics · Logs · Traces · Flows · Topology · Infrastructure · APM · NPM · DBM · RUM · Synthetics · Cloud · AI SRE · OpenTelemetry · SNMP · NetFlow/IPFIX/sFlow · IPMI · Redfish · 2000+ integrations
tags:
  - ai
  - anomaly-detection
  - dashboard
  - data-visualization
  - database
whyUseful: |
  **82k stars** on GitHub, written mostly in Go, GPL-3.0 license, last updated 2026-12-25.

  Topics: `ai`, `anomaly-detection`, `dashboard`, `data-visualization`, `database`, `devops`, `docker`, `grafana`.

  Picked from the most-starred, recently active repositories in **CSE** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  You can install Netdata on all major operating systems. To begin:

  **1. Install Netdata**
  Choose your platform and follow the installation guide:

  * [Linux Installation](https://learn.netdata.cloud/docs/installing/one-line-installer-for-all-linux-systems)
  * [macOS](https://learn.netdata.cloud/docs/installing/macos)
  * [FreeBSD](https://learn.netdata.cloud/docs/installing/freebsd)
  * [Windows](https://learn.netdata.cloud/docs/netdata-agent/installation/windows)
  * [Docker Guide](https://github.com/netdata/netdata/blob/master/packaging/docker/README.md)
  * [Kubernetes Setup](https://learn.netdata.cloud/docs/installation/install-on-specific-environments/kubernetes)

  > [!NOTE]
  > You can access the Netdata UI at `http://localhost:19999` (or `http://NODE:19999` if remote).

  **2. Configure Collectors**
  Netdata auto-discovers most metrics, but you can manually configure some collectors:

  * [All collectors](https://learn.netdata.cloud/docs/data-collection/)
  * [SNMP monitoring](https://learn.netdata.cloud/docs/data-collection/monitor-anything/networking/snmp)

  **3. Configure Alerts**
  You can use 1,100+ stock alerts, add your own, and send notifications to:

  `email`, `Slack`, `Telegram`, `PagerDuty`, `Discord`, `Microsoft Teams`, and more.

  > [!NOTE]  
  > Email alerts work by default if there's a configured MTA.

  **4. Configure Parents**
  You can centralize dashboards, alerts, and storage with Netdata Parents:

  * [Streaming Reference](https://learn.netdata.cloud/docs/streaming/streaming-configuration-reference)

  > [!NOTE]  
  > You can use Netdata Parents for central dashboards, longer retention, and alert configuration.

  **5. Connect to Netdata Cloud**
  [Sign in to Netdata Cloud](https://app.netdata.cloud/sign-in) and connect your nodes for:

  Full and current steps are in the [README](https://github.com/netdata/netdata#readme).
usage: |
  The [README](https://github.com/netdata/netdata#readme) shows how to use it, with examples.
---
