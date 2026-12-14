"""Send one sales or support request to the configured Make scenario."""

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

from make_client import MakeRoutingClient


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Acknowledge this sends a real email")
    parser.add_argument("--category", choices=("sales", "support"), required=True)
    args = parser.parse_args()
    if not args.live:
        parser.error("Add --live to send one test email through Make")

    load_dotenv()
    client = MakeRoutingClient(mock_mode=False)
    result = await client.route_request(
        caller_name="AgentDuet Smoke Test",
        caller_phone="+15550000000",
        category=args.category,
        request_summary=f"Test {args.category} routing; no reply needed.",
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "routed" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
