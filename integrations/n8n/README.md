# Lost-item reports with n8n

An AgentDuet voice agent collects a lost item's description, last-seen place and time, and the caller's contact details. n8n saves the report in its own Data Table and returns a case ID. The agent reads that ID back only after n8n confirms the save. It does not claim the item has been found.

## Test in stages

1. **Offline Python tests** (no accounts or saved reports):

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python test_lost_item.py
   ```

2. **n8n setup**: create a Data Table named `Lost_Item_Reports` with these string columns: `case_id`, `contact_name`, `contact_phone`, `item_description`, `last_seen_location`, `last_seen_at`, and `status`. Import [n8n_workflow.json](n8n_workflow.json), open **Save Report**, select that table, then save and activate the workflow. Copy the webhook's **production URL** to `N8N_LOST_ITEM_WEBHOOK_URL` in `.env` (copied from `.env.example`).

3. **Webhook and saved row**: run `python smoke_test.py --live`. This creates **one real test report**. Check that the returned `case_id` appears in the `Lost_Item_Reports` table with the test item details. If the workflow fails, inspect its n8n execution before trying a phone call.

4. **Phone call**: add the AgentDuet connector and Gemini API credentials to `.env`, run `python main.py`, and call the connector's number. Report a sample item and verify the spoken case ID matches the new Data Table row.

The local tests simulate HTTP and cannot verify an imported n8n workflow. The webhook test verifies the saved-report response; checking the Data Table row verifies persistence. No Google Sheets connection is needed.

## Webhook contract

The request contains `contact_name`, `contact_phone`, `item_description`, `last_seen_location`, and `last_seen_at` (free text). The response is `{"status":"recorded","case_id":"LI-..."}` after the Data Table insert succeeds.

Files: [lost_item_agent.py](lost_item_agent.py) handles the voice conversation; [n8n_client.py](n8n_client.py) sends the webhook; [main.py](main.py) starts the AgentDuet bridge.
