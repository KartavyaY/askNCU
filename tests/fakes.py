"""Test doubles for other services' clients."""


class FakeFeedbackClient:
    """Stands in for the feedback service client (override `get_feedback_client`)."""

    def __init__(self, error=None):
        self.error = error
        self.saved = []
        self.rows = []
        self.recent_calls = []

    def save(self, item):
        if self.error:
            raise self.error
        self.saved.append(item)
        return len(self.saved)

    def recent(self, rating="down", limit=50):
        self.recent_calls.append((rating, limit))
        if self.error:
            raise self.error
        return [r for r in self.rows if rating == "all" or r["rating"] == rating][:limit]
