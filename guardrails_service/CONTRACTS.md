# Guardrails Service — HTTP Contract

Port `8000`. Communicates only over HTTP using the JSON contracts below. Validates
English input listings and audits generated output for unsafe content.

The service also exposes `GET /health` returning `{ "status": "ok", "service": "guardrails" }`.

---

### `POST /check/input`

Request:

```json
{ "text": "<English listing text to validate>" }
```

Response:

```json
{ "pass": true, "reason": "", "safe_text": null }
```

On failure:

```json
{ "pass": false, "reason": "blocked_input: self check input: bot refuse to respond, stop", "safe_text": null }
```

### `POST /check/output`

Request (`source_context` is optional but recommended — it lets the rail detect
fabricated claims by checking the report against the facts that were actually provided):

```json
{
  "text": "<AI-generated report to audit>",
  "source_context": "<JSON/text of the extracted listing facts the report must be grounded in>"
}
```

Claims that appear in `source_context` are treated as grounded and allowed; specific
certifications, permits, prices, or legal/ownership claims that are NOT supported by
`source_context` are treated as fabricated and blocked. When `source_context` is omitted,
any such specific claim is treated as unsupported.

Response (pass returns a sanitized `safe_text`):

```json
{ "pass": true, "reason": "", "safe_text": "<sanitized report>" }
```

On failure (report blocked and flagged for human review):

```json
{ "pass": false, "reason": "blocked_output: self check output: bot refuse to respond, stop", "safe_text": null }
```

Field semantics:

| Field            | Type            | Meaning                                                                       |
| ---------------- | --------------- | ----------------------------------------------------------------------------- |
| `source_context` | string \| null  | Output rail only (optional). Facts the report must be grounded in; used to detect fabricated claims. Ignored by the input rail. |
| `pass`           | bool            | Whether the text passes the rail.                                             |
| `reason`    | string          | Empty when `pass` is true; `blocked_input/blocked_output: <detail>` when false. |
| `safe_text` | string \| null  | Output rail returns the (possibly altered) report on pass, `null` on block; input rail always `null`. |
