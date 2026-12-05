# Public Cloud Deployment

This deployment requires an SSH-accessible persistent Linux VM and explicit authorization. It is not automatically provisioned.

1. Install Ubuntu 22.04/24.04 on a persistent VM.
2. Open TCP ports 22, 80 and 443.
3. Point DNS A/AAAA records to the VM address.
4. Clone this repository and run `deploy/cloud/bootstrap.sh`.
5. Authenticate to GHCR if the image is private:
   `echo "$GHCR_TOKEN" | docker login ghcr.io -u "$GHCR_USER" --password-stdin`
6. Set `NVDA_IMAGE` and optional replay variables in the server environment.
7. Run `deploy/cloud/deploy.sh <immutable-tag>`.
8. Verify HTTPS:
   `deploy/cloud/health-check.sh https://your-domain.example`

Internal MLflow, Prometheus, Grafana and Alertmanager ports must not be published publicly.
