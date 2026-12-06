import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from make_client import MakeRoutingClient
from request_routing_agent import (
    RequestRoutingVoiceAgent,
    build_gemini_config,
    get_routing_tool_declarations,
)


class TestMakeRouting(unittest.IsolatedAsyncioTestCase):
    def test_tool_contract(self):
        tool = get_routing_tool_declarations()[0]
        self.assertEqual(tool.name, "route_customer_request")
        self.assertEqual(tool.parameters_json_schema["properties"]["category"]["enum"], ["sales", "support"])
        self.assertIn("notification_sent", build_gemini_config().system_instruction)

    async def test_mock_never_claims_delivery(self):
        client = MakeRoutingClient(webhook_url="", mock_mode=True)
        result = await client.route_request("Alex", "+15551234567", "sales", "New product inquiry")
        self.assertEqual(result["status"], "simulated")
        self.assertFalse(result["notification_sent"])

    async def test_missing_config_and_invalid_input(self):
        client = MakeRoutingClient(webhook_url="", mock_mode=False)
        self.assertEqual(
            (await client.route_request("Alex", "+15551234567", "sales", "Inquiry"))["status"],
            "error",
        )
        self.assertEqual(
            (await client.route_request("Alex", "+15551234567", "billing", "Inquiry"))["status"],
            "error",
        )

    async def test_webhook_routes_both_categories(self):
        requests = []

        def respond(request):
            requests.append(request)
            category = json.loads(request.content)["category"]
            return httpx.Response(200, json={
                "status": "routed", "department": category, "notification_sent": True,
            })

        transport = httpx.MockTransport(respond)
        original_client = httpx.AsyncClient
        with patch("make_client.httpx.AsyncClient", side_effect=lambda **kw: original_client(transport=transport, **kw)):
            client = MakeRoutingClient(webhook_url="https://example.test/route", mock_mode=False)
            sales = await client.route_request("Alex", "+15551234567", "sales", "Need a demo")
            support = await client.route_request("Sam", "", "support", "App error", "sam@example.com")

        self.assertEqual(sales["department"], "sales")
        self.assertEqual(support["department"], "support")
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[1].method, "POST")
        self.assertIn(b'"contact_email":"sam@example.com"', requests[1].content)

    async def test_unverified_response_is_error(self):
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"status": "routed"}))
        original_client = httpx.AsyncClient
        with patch("make_client.httpx.AsyncClient", side_effect=lambda **kw: original_client(transport=transport, **kw)):
            result = await MakeRoutingClient(webhook_url="https://example.test/route", mock_mode=False).route_request(
                "Alex", "+15551234567", "sales", "Need a demo"
            )
        self.assertEqual(result["status"], "error")

    async def test_voice_dispatch_passes_caller_id(self):
        make_client = MagicMock(route_request=AsyncMock(return_value={"status": "routed"}))
        call = MagicMock(id="call-1")
        agent = RequestRoutingVoiceAgent(call, AsyncMock(), make_client, caller_phone="+15550001111")
        await agent.dispatch_tool("route_customer_request", {
            "caller_name": "Alex", "category": "sales", "request_summary": "Need a demo",
        })
        self.assertEqual(make_client.route_request.await_args.kwargs["caller_phone"], "+15550001111")


if __name__ == "__main__":
    unittest.main()
