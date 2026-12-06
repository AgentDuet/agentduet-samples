"""Webhook client for the n8n lost-item reporting example."""

import logging
import os
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)


class N8nLostItemClient:
    def __init__(self, webhook_url: Optional[str] = None, timeout_seconds: float = 10.0):
        self.webhook_url = (
            webhook_url if webhook_url is not None else os.getenv("N8N_LOST_ITEM_WEBHOOK_URL", "")
        )
        self.timeout_seconds = timeout_seconds

    async def report_item(
        self,
        contact_name: str,
        contact_phone: str,
        item_description: str,
        last_seen_location: str,
        last_seen_at: str,
    ) -> Dict[str, Any]:
        """Submit a report; a case ID is confirmed only after n8n saves it."""
        payload = {
            "contact_name": contact_name.strip(),
            "contact_phone": contact_phone.strip(),
            "item_description": item_description.strip(),
            "last_seen_location": last_seen_location.strip(),
            "last_seen_at": last_seen_at.strip(),
        }
        if not all(payload.values()):
            return {"status": "error", "message": "All report fields are required."}
        if not self.webhook_url:
            return {"status": "error", "message": "N8N_LOST_ITEM_WEBHOOK_URL is not configured."}

        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(self.webhook_url, json=payload)
                response.raise_for_status()
                data = response.json()
            if not isinstance(data, dict) or data.get("status") != "recorded" or not data.get("case_id"):
                return {"status": "error", "message": "n8n did not confirm a saved report."}
            return data
        except (httpx.HTTPError, ValueError) as exc:
            logger.error("n8n lost-item webhook failed: %s", exc)
            return {"status": "error", "message": f"n8n webhook failed: {exc}"}
