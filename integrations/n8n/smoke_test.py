"""Save one clearly labeled test lost-item report through n8n."""

import argparse
import asyncio
import json
import sys

from dotenv import load_dotenv

from n8n_client import N8nLostItemClient


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Acknowledge this saves a real report")
    args = parser.parse_args()
    if not args.live:
        parser.error("Add --live to save one test report in n8n")

    load_dotenv()
    result = await N8nLostItemClient().report_item(
        contact_name="AgentDuet Smoke Test",
        contact_phone="+15550000000",
        item_description="TEST REPORT - blue backpack",
        last_seen_location="Test lobby",
        last_seen_at="Test only; no actual item was lost",
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "recorded" else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
