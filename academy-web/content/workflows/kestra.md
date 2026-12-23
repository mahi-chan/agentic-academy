---
name: kestra-io/kestra
kind: repo
url: 'https://github.com/kestra-io/kestra'
area: Data science
addedOn: '2026-12-20'
description: 'Orchestrate everything, everywhere. The open-source control plane for workflows across data, infrastructure, business processes and AI agents. Declarative YAML, event-driven, any language, Git-versioned, scalable to millions of executions.'
tags:
  - ai-agents
  - automation
  - control-plane
  - data-engineering
  - data-orchestration
whyUseful: |
  **31k stars** on GitHub, written mostly in Java, Apache-2.0 license, last updated 2026-12-23.

  Topics: `ai-agents`, `automation`, `control-plane`, `data-engineering`, `data-orchestration`, `data-orchestrator`, `devops`, `etl`.

  Picked from the most-starred, recently active repositories in **Data science** that the catalog did not have yet. Read its README before you install it, and check what it needs access to.
setup: |
  **Launch on AWS (CloudFormation)**
  Deploy Kestra on AWS using our CloudFormation template:

  [](https://console.aws.amazon.com/cloudformation/home#/stacks/create/review?templateURL=https://kestra-deployment-templates.s3.eu-west-3.amazonaws.com/aws/cloudformation/ec2-rds-s3/kestra-oss.yaml&stackName=kestra-oss)

  **Launch on Azure (Terraform deployment)**
  Deploy Kestra on an Azure Virtual Machine with Azure Database for PostgreSQL and Azure Blob Storage using [our Terraform module](https://github.com/kestra-io/deployment-templates/tree/main/azure/terraform/kestra-oss). See the [Azure VM installation guide](https://kestra.io/docs/installation/azure-vm) for architecture and configuration details.

  **Launch on Google Cloud (Terraform deployment)**
  Deploy Kestra on Google Cloud Infrastructure Manager using [our Terraform module](https://github.com/kestra-io/deployment-templates/tree/main/gcp/terraform/infrastructure-manager/vm-sql-gcs).

  **Get Started Locally in 5 Minutes**
  **Launch Kestra in Docker**
  Make sure that Docker is running. Then, start Kestra in a single command:

  ```bash
  docker run --pull=always --rm -it -p 8080:8080 --user=root \
    --name kestra \
    -v kestra_data:/app/storage \
    -v kestra_db:/app/data \
    -v /var/run/docker.sock:/var/run/docker.sock \
    -v /tmp:/tmp \
    -e KESTRA_PLUGINS_AUTO_INSTALL_ENABLED=true \
    kestra/kestra:latest-slim server local
  ```

  If you're on Windows and use PowerShell:
  ```powershell
  docker run --pull=always --rm -it -p 8080:8080 --user=root `
    --name kestra `
    -v "kestra_data:/app/storage" `
    -v "kestra_db:/app/data" `
    -v "/var/run/docker.sock:/var/run/docker.sock" `
    -v "C:/Temp:/tmp" `
    -e KESTRA_PLUGINS_AUTO_INSTALL_ENABLED=true `
    kestra/kestra:latest-slim server local
  ```

  If you're on Windows and use Command Prompt (CMD):

  Full and current steps are in the [README](https://github.com/kestra-io/kestra#readme).
usage: |
  The [README](https://github.com/kestra-io/kestra#readme) shows how to use it, with examples.
---
