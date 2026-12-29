---
name: airbytehq/airbyte
kind: repo
url: 'https://github.com/airbytehq/airbyte'
area: Data science
addedOn: '2026-12-28'
description: 'Open-source data movement for ELT pipelines and AI agents — from APIs, databases & files to warehouses, lakes, and AI applications. Both self-hosted and Cloud.'
tags:
  - bigquery
  - change-data-capture
  - data
  - data-analysis
  - data-collection
whyUseful: |
  **23k stars** on GitHub, written mostly in Python, last updated 2026-12-28.

  Topics: `bigquery`, `change-data-capture`, `data`, `data-analysis`, `data-collection`, `data-engineering`, `data-integration`, `data-pipeline`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  - **Move and sync data.** Deploy [Airbyte Core](https://docs.airbyte.com/quickstart/deploy-airbyte) or [sign up for Airbyte Cloud](https://cloud.airbyte.com/signup) and follow the [Cloud getting started guide](https://docs.airbyte.com/cloud/getting-started-with-airbyte-cloud). Choose from [700+ connectors](https://docs.airbyte.com/integrations/) for APIs, databases, warehouses, lakes, and other data systems.

  - **Work with Airbyte from your AI agent through the Airbyte MCP.** Your AI agent (Claude, ChatGPT, Cursor, VS Code Copilot, and many others) can build and manage data pipelines, troubleshoot syncs, read logs, and answer questions about Airbyte. Start with the [overview](https://docs.airbyte.com/platform/airbyte-mcp); for Airbyte Cloud, connect to the hosted server at `https://mcp.airbyte.com/mcp` and sign in with OAuth using the [Cloud setup guide](https://docs.airbyte.com/platform/airbyte-mcp/install). For Airbyte Core deployments, the [self-managed setup](https://docs.airbyte.com/platform/airbyte-mcp/self-managed) runs locally against your deployment's API. See the available [tools](https://docs.airbyte.com/platform/airbyte-mcp/tools).

  - **Call APIs and search data directly (Airbyte Cloud only).** Through the [context layer](https://docs.airbyte.com/platform/context-layer), AI agents can read live data from supported sources and query supported destinations such as BigQuery and Snowflake without waiting for a sync, and search your data. This is available only in Airbyte Cloud; direct reads are read-only.

  - **Build connectors and orchestrate pipelines.** Create connectors with the [no-code Connector Builder](https://docs.airbyte.com/connector-development/connector-builder-ui/overview) or [low-code CDK](https://docs.airbyte.com/connector-development/config-based/low-code-cdk-overview), and explore popular use cases in our [tutorials](https://airbyte.com/tutorials). Orchestrate Airbyte syncs with [Airflow](https://docs.airbyte.com/operator-guides/using-the-airflow-airbyte-operator), [Dagster](https://docs.airbyte.com/operator-guides/using-dagster-integration), [Kestra](https://docs.airbyte.com/operator-guides/using-kestra-plugin), or the [Airbyte API](https://reference.airbyte.com/). You can also do this through the Airbyte MCP: your AI agent can publish and update custom connector manifests, run and cancel syncs, and change connection schedules.

  Try it out yourself with our [demo app](https://demo.airbyte.io/), visit our [full documentation](https://docs.airbyte.com/), and learn more about [recent announcements](https://airbyte.com/blog-categories/company-updates). See our [registry](https://connectors.airbyte.com/files/generated_reports/connector_registry_report.html) for a full list of connectors already available in Airbyte or Airbyte Cloud.

  Full and current steps are in the [README](https://github.com/airbytehq/airbyte#readme).
usage: |
  The [README](https://github.com/airbytehq/airbyte#readme) shows how to use it, with examples.
---
