import httpx


class ReplayClient:
    def __init__(self, base_url: str, token: str, timeout: float = 5.0):
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3].rstrip("/")
        self.token = token
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    def get_session(self) -> dict:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.get(f"{self.base_url}/v1/session", headers=self.headers)
            response.raise_for_status()
            return response.json()

    def get_bars(self, limit: int = 750) -> dict:
        with httpx.Client(timeout=self.timeout) as client:
            response = client.get(
                f"{self.base_url}/v1/bars",
                params={"limit": limit},
                headers=self.headers,
            )
            response.raise_for_status()
            return response.json()

    def post_prediction(self, payload: dict):
        with httpx.Client(timeout=self.timeout) as client:
            return client.post(
                f"{self.base_url}/v1/predictions",
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            )

    def post_event(self, payload: dict):
        with httpx.Client(timeout=self.timeout) as client:
            return client.post(
                f"{self.base_url}/v1/agent-events",
                headers=self.headers,
                json=payload,
                timeout=self.timeout,
            )
