"""Webhook client for the Make customer-request routing example."""

import logging
import os
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)


class MakeRoutingClient:
    def __init__(
        self,
        webhook_url: Optional[str] = None,
        mock_mode: Optional[bool] = None,
        timeout_seconds: float = 10.0,
    ):
        self.webhook_url = (
            webhook_url if webhook_url is not None else os.getenv("MAKE_ROUTING_WEBHOOK_URL", "")
        )
        self.mock_mode = (
            mock_mode if mock_mode is not None
            else os.getenv("MAKE_MOCK_MODE", "false").lower() == "true"
        )
        self.timeout_seconds = timeout_seconds

    async def route_request(
        self,
        caller_name: str,
        caller_phone: str,
        category: str,
        request_summary: str,
        contact_email: str = "",
    ) -> Dict[str, Any]:
        """Route a sales or support request and report only verified outcomes."""
        category = category.strip().lower()
        if category not in {"sales", "support"}:
            return {"status": "error", "message": "Category must be sales or support."}
        if not caller_name.strip() or not request_summary.strip():
            return {"status": "error", "message": "Caller name and request are required."}
        if not caller_phone.strip() and not contact_email.strip():
            return {"status": "error", "message": "A phone number or email is required."}

        payload = {
            "caller_name": caller_name.strip(),
            "caller_phone": caller_phone.strip(),
            "contact_email": contact_email.strip(),
            "category": category,
            "request_summary": request_summary.strip(),
        }
        if self.mock_mode:
            return {
                "status": "simulated",
                "department": category,
                "notification_sent": False,
                "mock": True,
            }
        if not self.webhook_url:
            return {"status": "error", "message": "MAKE_ROUTING_WEBHOOK_URL is not configured."}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(self.webhook_url, json=payload)
                response.raise_for_status()
                data = response.json()
            if (
                not isinstance(data, dict)
                or data.get("status") != "routed"
                or data.get("department") != category
                or data.get("notification_sent") is not True
            ):
                return {"status": "error", "message": "Make returned an invalid routing confirmation."}
            return data
        except (httpx.HTTPError, ValueError) as exc:
            logger.error("Make routing webhook failed: %s", exc)
            return {"status": "error", "message": f"Make webhook failed: {exc}"}
