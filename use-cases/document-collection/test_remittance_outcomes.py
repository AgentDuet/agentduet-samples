"""Offline outcome checks for the standalone remittance example."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import prompts
import tools


class RemittanceTests(unittest.TestCase):
    def test_system_instruction_uses_passed_remittance_details(self):
        instruction = prompts.build_system_instruction(
            remittance_id="REM-CUSTOM-42",
            amount_display="$999.00 USD",
            sender_name="Custom Sender LLC",
        )
        self.assertIn("REM-CUSTOM-42", instruction)
        self.assertIn("$999.00 USD", instruction)
        self.assertIn("Custom Sender LLC", instruction)
        self.assertNotIn(prompts.REMITTANCE_REF, instruction)
        self.assertNotIn(prompts.REMITTANCE_AMOUNT, instruction)
        self.assertNotIn(prompts.SENDER_NAME, instruction)

    def test_acknowledgment_requires_boolean(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record.jsonl"
            for args in ({}, {"acknowledged": "false"}):
                result, record = tools.handle_confirm_notification_tool("rem", "offline", "demo", "demo", args, log_path=path)
                self.assertEqual(result["status"], "error")
                self.assertIsNone(record)
            result, record = tools.handle_confirm_notification_tool("rem", "offline", "demo", "demo", {"acknowledged": False}, log_path=path)
            self.assertEqual(record.call_status, "INCOMPLETE")
            self.assertFalse(record.acknowledged)

    def test_write_failure_never_reports_success(self):
        with patch.object(tools, "save_remittance_record", side_effect=OSError("simulated disk failure")):
            result, record = tools.handle_confirm_notification_tool("rem", "offline", "demo", "demo", {"acknowledged": True})
        self.assertEqual(result["status"], "error")
        self.assertIsNone(record)


if __name__ == "__main__":
    unittest.main()
