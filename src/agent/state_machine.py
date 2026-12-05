class ReplayStateMachine:
    def __init__(self):
        self.state = "STARTING"
        self.last_event_id: str | None = None
        self.last_action = "INITIALIZED"
        self.drift_detected = False
        self.last_receipt_id: str | None = None

    def transition(self, state: str, action: str) -> None:
        self.state = state
        self.last_action = action
