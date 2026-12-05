<div align="center">

# End-to-End MLOps Pipeline & Observability System

**Course Project Lab Evaluation • National University of Computer & Emerging Sciences (FAST-NUCES)**  
**Student:** Imaad Fazal &nbsp;|&nbsp; **Roll No:** `23I-0656` &nbsp;|&nbsp; **Section:** `A`

[![CI/CD Pipeline](https://github.com/Fastian-afk/MLOPs-Project---23I-0656-B/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Fastian-afk/MLOPs-Project---23I-0656-B/actions)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-Data_Versioning-945DD6?style=flat-square&logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=flat-square&logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Kind_Cluster-326CE5?style=flat-square&logo=kubernetes&logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-Metrics-E6522C?style=flat-square&logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-Dashboards-F46800?style=flat-square&logo=grafana&logoColor=white)
![Slack](https://img.shields.io/badge/Slack-Real--Time_Alerts-4A154B?style=flat-square&logo=slack&logoColor=white)

</div>

---

> [!NOTE]
> **Project Scope (`[LAB_UPDATE: Problem Title]`):** `[LAB_UPDATE: 2–3 sentence summary of the exact lab problem statement, dataset, target prediction task, and alert trigger condition.]`

## System Architecture

```mermaid
flowchart LR
    subgraph Data_ML["1. Data & Model Lifecycle"]
        DVC[("DVC Pipeline<br/>Data & Artifacts")] --> TRAIN["Model Training<br/>& Evaluation"]
        TRAIN --> MLFLOW["MLflow Server<br/>Params, Metrics & Registry"]
    end

    subgraph CICD_K8s["2. CI/CD & Kubernetes Deployment"]
        GH["GitHub Actions<br/>Test, Build & Push"] --> IMG["Docker Image<br/>python:3.11-slim"]
        IMG --> KIND["Kind K8s Cluster<br/>mlops-project"]
        KIND --> API["FastAPI Service<br/>/predict & /metrics"]
    end

    subgraph Observability["3. Monitoring & Alerting"]
        API -->|5s Scrape| PROM["Prometheus<br/>Time-Series DB"]
        PROM --> GRAF["Grafana<br/>Live Dashboards"]
        PROM -->|Rule Firing| AM["Alertmanager"]
        AM -->|Webhook| SLACK["Slack Channel<br/>Incident Alert"]
    end

    MLFLOW -.->|Best Model Artifact| IMG

    style DVC fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#1e1b4b
    style TRAIN fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style MLFLOW fill:#e0f2fe,stroke:#0284c7,stroke-width:2px,color:#0c4a6e
    style GH fill:#f1f5f9,stroke:#475569,stroke-width:2px,color:#0f172a
    style IMG fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    style KIND fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a8a
    style API fill:#ccfbf1,stroke:#0d9488,stroke-width:2px,color:#134e4a
    style PROM fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#7c2d12
    style GRAF fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#78350f
    style AM fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d
    style SLACK fill:#fae8ff,stroke:#a21caf,stroke-width:2px,color:#4a044e
