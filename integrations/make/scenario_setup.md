# Make scenario: route caller requests

Create one scenario with a custom webhook, a router, two email routes, and webhook responses. This recipe is written for the Make scenario builder; it is not a Make blueprint export.

## 1. Capture the incoming fields

1. Add **Webhooks > Custom webhook** and create a webhook. Copy its URL to `MAKE_ROUTING_WEBHOOK_URL` in `.env`.
2. Select **Run once** and send this sample request so Make discovers the fields:

   ```bash
   curl -X POST 'YOUR_WEBHOOK_URL' \
     -H 'Content-Type: application/json' \
     -d '{"caller_name":"Test Caller","caller_phone":"+15551234567","contact_email":"","category":"sales","request_summary":"Please call me about the product."}'
   ```

## 2. Route and notify

Add a **Router** with two routes. Filter the first route where `category` equals `sales`, and the second where `category` equals `support`. Make's router sends each request down the matching path.

On each route, add an email sending module using an account you control. Set the sales recipient on the sales route and the support recipient on the support route. Include `caller_name`, `caller_phone`, `contact_email`, `category`, and `request_summary` in the email body. Use test inboxes initially so the first live checks cannot contact a real team.

After each email module, add **Webhooks > Webhook response**. Set HTTP status to `200` and the `Content-Type` header to `application/json`. Use the matching body **only after** the email module succeeds:

Sales route:

```json
{"status":"routed","department":"sales","notification_sent":true}
```

Support route:

```json
{"status":"routed","department":"support","notification_sent":true}
```

Add a fallback route for an unknown category. Its webhook response should use HTTP `400` and a JSON error body. Save and activate the scenario.

## 3. Verify both routes

From this folder, run `python smoke_test.py --live --category sales` and then `python smoke_test.py --live --category support`. Each command sends one test email. Check the matching inbox and the Make execution history before placing a phone call.
