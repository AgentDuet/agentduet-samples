import json
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from lost_item_agent import LostItemVoiceAgent, build_gemini_config, get_lost_item_tool_declarations
from n8n_client import N8nLostItemClient


SAMPLE = {
    "contact_name": "Sam Test",
    "contact_phone": "+15551234567",
    "item_description": "Blue backpack",
    "last_seen_location": "Main lobby",
    "last_seen_at": "Yesterday evening",
}


class TestLostItem(unittest.IsolatedAsyncioTestCase):
    def test_tool_contract(self):
        tool = get_lost_item_tool_declarations()[0]
        self.assertEqual(tool.name, "report_lost_item")
        self.assertEqual(set(tool.parameters_json_schema["required"]), set(SAMPLE))
        self.assertIn("Never claim the item has been found", build_gemini_config().system_instruction)

    def test_workflow_saves_before_responding(self):
        workflow = json.loads(Path(__file__).with_name("n8n_workflow.json").read_text())
        self.assertEqual(
            [node["name"] for node in workflow["nodes"]],
            ["Lost Item Webhook", "Prepare Report", "Save Report", "Respond With Case ID"],
        )
        self.assertEqual(workflow["nodes"][2]["parameters"]["dataTableId"]["value"], "Lost_Item_Reports")

    async def test_missing_config_or_field_is_error(self):
        client = N8nLostItemClient(webhook_url="")
        self.assertEqual((await client.report_item(**SAMPLE))["status"], "error")
        self.assertEqual(
            (await client.report_item(**{**SAMPLE, "item_description": ""}))["status"],
            "error",
        )

    async def test_webhook_payload_and_confirmation(self):
        requests = []

        def respond(request):
            requests.append(request)
            return httpx.Response(200, json={"status": "recorded", "case_id": "LI-TEST-123"})

        transport = httpx.MockTransport(respond)
        original_client = httpx.AsyncClient
        with patch("n8n_client.httpx.AsyncClient", side_effect=lambda **kw: original_client(transport=transport, **kw)):
            result = await N8nLostItemClient(webhook_url="https://example.test/lost-item").report_item(**SAMPLE)

        self.assertEqual(result["case_id"], "LI-TEST-123")
        self.assertEqual(requests[0].method, "POST")
        self.assertEqual(json.loads(requests[0].content), SAMPLE)

    async def test_unverified_response_is_error(self):
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"status": "recorded"}))
        original_client = httpx.AsyncClient
        with patch("n8n_client.httpx.AsyncClient", side_effect=lambda **kw: original_client(transport=transport, **kw)):
            result = await N8nLostItemClient(webhook_url="https://example.test/lost-item").report_item(**SAMPLE)
        self.assertEqual(result["status"], "error")

    async def test_voice_dispatch_passes_report(self):
        n8n_client = MagicMock(report_item=AsyncMock(return_value={"status": "recorded"}))
        agent = LostItemVoiceAgent(MagicMock(id="call-1"), AsyncMock(), n8n_client)
        await agent.dispatch_tool("report_lost_item", SAMPLE)
        n8n_client.report_item.assert_awaited_once_with(**SAMPLE)


if __name__ == "__main__":
    unittest.main()
