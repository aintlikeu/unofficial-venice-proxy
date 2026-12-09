# Unofficial Venice Proxy

> Unofficial project, not affiliated with or endorsed by Venice.ai. Fork of [despin/venice-ai-chat-proxy](https://github.com/despin/venice-ai-chat-proxy).

This project exposes the Venice web app as an OpenAI-compatible API so tools like Open WebUI can use your Venice web session without going through the official Venice API route.

It currently provides:

- `GET /v1/models` and `GET /v1/models/{id}`
- `POST /v1/chat/completions`
- `POST /v1/responses`
- streaming chat completions
- emulated OpenAI tool calling (`tools` / `tool_calls`) on `/v1/chat/completions`
- session restore using the saved Venice web session file
- request/response logging for incoming requests and streamed output sizes

## How it works

The proxy uses the Venice website login flow and session restore flow:

- Clerk auth for login and session refresh
- a persisted session file with cookies and short-lived auth state
- Venice web endpoints under `outerface.venice.ai`

The proxy translates OpenAI-style chat requests into Venice web requests, then translates the Venice response stream back into OpenAI-style SSE.

## Requirements

- Node.js 22 or newer
- a Venice account
- a saved session file, or valid `VENICE_EMAIL` and `VENICE_PASSWORD`

## Project files

Main scripts in this repo:

- `index.mjs`: startup entrypoint that authenticates first, then starts the proxy (`npm start`)
- `src/proxy.mjs`: OpenAI-compatible proxy server (`npm run proxy`)
- `src/client.mjs`: Venice web auth/session client (`npm run poc`)
- `src/agentic.mjs`: agent/workflow endpoint support used by the proxy
- `scripts/login.mjs`: local login utility that creates the session file (`npm run login`)
- `scripts/login-wreq.mjs`: browserless Clerk login flow used by `scripts/login.mjs`
- `scripts/convert.mjs`: transcript-to-import JSON converter (`npm run convert:chat`)
- `scripts/deploy.sh`: builds and restarts the Compose service with the current commit stamped into the image
- `check/models.mjs`: quick `/v1/models` smoke test (`npm run check:models`)
- `check/openai.mjs`: test run against a running proxy with the official `openai` client (`npm run check:openai-client`)
- `check/concurrency.mjs`: parallel streaming test (`npm run check:concurrency`)
- `check/upstream.mjs`: offline check of the retry on upstream connection failures and the 502 (`npm run check:upstream`)
- `docker-compose.example.yml`: example Compose setup

## Local setup

### 1. Set credentials

For local testing, create `venice-login.json` in the project root (it is git-ignored):

```json
{
  "VENICE_EMAIL": "you@example.com",
  "VENICE_PASSWORD": "your-password",
  "VENICE_SESSION_FILE": ".venice-web-session.json"
}
```

Environment variables override values from `venice-login.json`.

PowerShell:

```powershell
$env:VENICE_EMAIL="you@example.com"
$env:VENICE_PASSWORD="your-password"
```

Optional:

```powershell
$env:VENICE_SESSION_FILE="$PWD\\.venice-web-session.json"
$env:VENICE_PROXY_PORT="3456"
```

### 2. Create or refresh the session file

```powershell
npm install
```

Then:

```powershell
npm run login
```

This performs a fresh Clerk credential login without Chrome. It uses the npm package `wreq-js`, a native Node HTTP client with browser TLS/HTTP fingerprint profiles, so the network layer looks like Chrome to Clerk. It validates the Venice web session and writes `.venice-web-session.json` by default.

#### Two-factor accounts

If the account has two-factor auth enabled, Clerk answers the password step with
`needs_second_factor` instead of creating a session. The login stops there, requests the
code, and saves the pending sign-in attempt (plus its cookies) to
`venice-2fa-first-step.json`, exiting with code `2`:

```json
{
  "ok": false,
  "status": "needs_second_factor",
  "strategy": "email_code",
  "stateFile": "venice-2fa-first-step.json",
  "message": "Two-factor required. Venice sent a code to you@example.com. Re-run with --mfa-code <code>."
}
```

Then finish the login with the emailed (or authenticator) code:

```powershell
npm run login -- --mfa-code 123456
```

`--mfa-code` with no value prompts for the code, and `VENICE_MFA_CODE` works too. On
success the session file is written and the pending state file is deleted. Because the
saved cookies mark the device as trusted, later logins usually skip the second factor.
`VENICE_MFA_STATE_FILE` overrides the pending-state path.

Optional modes:

```powershell
npm run login:restore
npm run login:restore-only
npm run login:direct
npm run clean-session
```

`--restore-only` refreshes from the saved session/cookies and never falls back to credential login. `--restore` keeps the older restore/direct fallback behavior for debugging. `--direct` uses the plain Node fetch implementation, which is useful for confirming Clerk bot/rate rejection but is not the normal login path. `--clean-session` removes saved Venice session files, including the configured `VENICE_SESSION_FILE` and the default `.venice-web-session.json`, without deleting `venice-login.json`.

### Session caching

The proxy is meant to stay up for days, so it keeps the authenticated session in memory. Clerk JWTs only live about a minute; when the cached one is within `VENICE_AUTH_REFRESH_SKEW_MS` (default 10000) of expiring, the proxy mints a new one with a single Clerk `touch` using the in-memory cookies, instead of re-reading the session file and re-running the sign-in bootstrap. Requests that arrive while a JWT is still fresh do no auth work at all.

If an upstream call comes back `401` — a revoked or otherwise dead session — the cache is dropped and the request is retried once with a freshly minted JWT. Only if that refresh fails does the proxy fall back to the saved session file and cookie restore, and finally to asking you to run the login again.

### Checking the deployed build

`GET /support/info` (also `/v1/support/info`) reports which commit a running proxy is serving, so you don't have to infer it from behavior:

```bash
curl -s http://powerserver.local:3456/support/info
```

```json
{
  "ok": true,
  "service": "venice-openai-proxy",
  "build": { "commit": "e9f6594...", "commit_short": "e9f6594", "branch": "main", "source": "git" },
  "runtime": { "node": "v25.9.0", "pid": 7112, "started_at": "...", "uptime_seconds": 24 },
  "rate_limits": { "chat": { "remaining": 9964, "resets_at": "2026-11-25T18:27:24.767Z", "seen_at": "..." }, "scrape": { "remaining": 99, "resets_at": "...", "seen_at": "..." } },
  "session": { "session_file": ".venice-web-session.json", "email": "you@example.com", "has_cached_auth": true, "auth_expires_at": "..." },
  "models": { "sampling_defaults_cached": 261, "loaded_at": "..." }
}
```

`rate_limits` holds the latest `x-ratelimit-*` state Venice reported per type (empty until the first upstream reply after a start); `chat.remaining` is how many chat requests are left in the current 24-hour window.

The commit is read straight from the checkout's `.git` (loose refs and `packed-refs` both work), with no `git` binary required. Docker images have no `.git`, so pass the commit at build time and `source` becomes `env`:

```bash
docker build --build-arg VENICE_BUILD_COMMIT=$(git rev-parse HEAD) --build-arg VENICE_BUILD_BRANCH=$(git rev-parse --abbrev-ref HEAD) -t venice-proxy .
```

The response includes the logged-in account's email, so keep the endpoint on a trusted network.

### Model sampling defaults

Venice's web client sends a per-model `temperature` and `topP` with every message; the values live in the model catalog (`GET /api/app/models`, `text.models[].settings`). To keep proxy output reproducible against the web UI, the proxy loads that catalog at startup and caches the defaults, re-caching them whenever `/v1/models` fetches the catalog again.

`/api/app/models` answers with plain JSON. When it 404s, the client falls back to the older `/api/app/encrypted_models`, whose `text.models` ride inside a returned JWT; both shapes are read.

`/v1/models` reuses a fetched catalog for 60 seconds (`VENICE_MODELS_CACHE_MS`, in milliseconds; `0` fetches on every call). A fetch takes 0.7 to 7 seconds, and Hermes gives the endpoint 3 seconds when it sizes its context window. Concurrent calls share one fetch, and when a refetch fails the proxy logs `model catalog refresh failed` and serves the last good copy. `GET /v1/models/{id}` returns one entry of the same list, or a 404 with `code: "model_not_found"`. An entry answers to its served id and to the catalog id, which can differ (the catalog calls `zai-org-glm-5-2` `zai-org-glm-5.2`). The web catalog marks Pro-only models `proOnly` (and, on an account without Pro, inactive), so they are kept in the list even when inactive: an OpenAI client hides a model it does not see, while a Pro account can use it. Each entry also carries `venice.uses_credits`, so a client can tell a credit model from a free one.

A request that sets `temperature` or `top_p` always wins; anything it omits falls back to the catalog value for that model. The translation log says which is which:

```
translate model="aion-labs-aion-3-0-mini" venice_model=aion-labs-aion-3-0-mini reasoning=true(model-default) venice_params={} temperature=0.6(catalog) top_p=0.9(catalog) messages=1
```

If the catalog can't be fetched at startup the proxy logs a warning and still serves; requests then fall back to Venice's own server-side defaults until `/v1/models` next fetches the catalog.

### Context size, usage and "prompt too long"

Venice's chat endpoint can refuse a long conversation with `HTTP 413 {"error":"userPromptTooLong"}` (seen with an opencode session of about 820 KB on GLM 5.2). It is not a plain token cap: in a live test on 2026-11-05 the endpoint accepted a single ~200K-token message (1.2 MB) on GLM 5.2 and a ~60K-token one on `qwen3-coder-480b-a35b-instruct-turbo`.

One trigger is known (live, 2026-11-15, `deepseek-v4-1-flash-uncensored`): a separate system prompt together with a single large user message. That is the request opencode sends right after compacting: summary and recent turns in one `<conversation-checkpoint>` message. A 38K system prompt plus a 159K-character checkpoint got 413 every time, with real text or filler. With a 1K system prompt, a 159K user message failed while 158K, 160K and 300K passed. Without a system prompt every size up to 800K passed, and so did the same text split over several turns. The failing request also passed once its system text was moved into the user message.

What the proxy does about it:

- **Estimated usage.** Venice reports no token counts, so the proxy estimates them (UTF-8 bytes / 3.5) and returns `usage` on every `/v1/chat/completions` response: in the JSON body, or on the final `choices: []` chunk of a stream. `prompt_tokens` counts what is actually sent to Venice, including the tool prompt; `completion_tokens` counts answer text plus reasoning. Clients such as opencode use it to decide when to compact a conversation. The estimate errs high: about 1.75× the real count for plain English prose, closer for code and JSON, so clients compact early rather than late. The translate log shows `est_prompt_tokens=N`.
- **Folded retry.** When a request with a system prompt gets 413 `userPromptTooLong`, the proxy sends it once more with the system prompt moved to the start of the first user message (`[System]\n…\n\n[User]\n…`, after a leading `/no_think` if there is one) and logs `retrying once with it folded`. It does this on the chat endpoint only, not on the agent endpoint. `userMessageTooLong`, other errors and requests without a system prompt are not retried.
- **Overflow as a 400.** A 413 `userPromptTooLong` / `userMessageTooLong` from Venice comes back as HTTP 400 with `code: "context_length_exceeded"` and a message starting `prompt is too long`, the shape OpenAI-compatible clients treat as a context overflow (opencode then compacts and retries) instead of a server error.
- **Large context opt-in.** Like the web app, the chat request carries `enableLargeContextChat: true` for a model the catalog marks as `largeContextChatEligible` (at the time of writing GLM 5.2 and `qwen-3-8-27b`) and that does not bill credits (`usesCredits`); the translate log shows `large_context=on`. Without it, the web client limits a prompt to 50K or 25K tokens on its own side. `VENICE_LARGE_CONTEXT=off` stops sending it.

Clients still need a context limit to compact against. `GET /v1/models` gives each model a top-level `context_length`: the catalog's `maxContextLength` in tokens (for example 1000000 for `deepseek-v4-1-flash`, 524288 for `deepseek-v4-1-flash-uncensored`). An agent-endpoint model takes the window of the catalog entry that lists it in `aliasIds`. The field is left out when the catalog has no positive integer for the model. Hermes reads it on its own (it takes the first integer among `context_length`, `max_model_len` and similar keys, and caches the result on disk, so a gateway restart picks up a change sooner). Venice reports this window, but prompts larger than about 391K estimated tokens have not been tried live through the web endpoint.

In opencode, the models of a custom provider are listed in its config; give each one a `limit`, for example:

```json
"deepseek-v4-1-flash": { "limit": { "context": 200000, "output": 32768 } },
"qwen3-coder-480b-a35b-instruct-turbo": { "limit": { "context": 120000, "output": 8192 } }
```

### HTTP transport

Cloudflare rejects plain Node `fetch` on the Venice inference endpoints (`POST /api/inference/chat` returns a 403 challenge page), so the client sends every request through a `wreq-js` session with a Chrome TLS/HTTP fingerprint. Set `VENICE_HTTP_TRANSPORT=fetch` to force the old plain-fetch transport for debugging, and `VENICE_WREQ_BROWSER` / `VENICE_WREQ_OS` to change the impersonated profile (defaults: `chrome_131`, `macos`).

A request Venice never answers (`error sending request for uri …`, e.g. `http2 error: stream error received: unspecific protocol error detected`) is retried once on a new connection, 0.5 s later, since nothing has reached the client yet. Such failures came in bursts that hit every request in flight at once, 25–40 s after they were sent (2026-11-22/23). Requests that failed together open one new connection between them, not one each; the old one stays open for 15 minutes for the replies still streaming on it, and cookies carry over. The log shows `upstream connection failed after N ms in_flight=N; retrying … once on a new connection` (or `renewed` for the requests that found it already replaced). If the retry fails too, the client gets a 502 with `code: "upstream_connection_error"` instead of a 500, so it knows the failure is upstream and worth retrying. Failures after the reply has started are not retried.

When Venice answers 429 (a `modelOverloaded` 429 only once the proxy's own retries for it ran out), the client gets a 429, not a 500: `type: "rate_limit_error"`, `code: "rate_limit_exceeded"`, a message saying when the limit resets if Venice said so, and a `Retry-After` header in that case. The reset comes from Venice's `retry-after` header, or from `x-ratelimit-resets` when that holds an epoch timestamp or a date (a small number is not guessed at; the headers are undocumented, and Venice was seen sending epoch milliseconds). The headers `x-ratelimit-type`, `x-ratelimit-remaining`, `x-ratelimit-resets` and `retry-after` are appended to the upstream error, so the `request failed` line shows them. opencode 2.4.1 retries a 429 up to ten times and waits `Retry-After` between tries (checked with a 20 s value; its code caps the wait at 15 minutes, not tried), showing the message each time; the message avoids "usage limit" and "quota exceeded", which opencode's code treats as a spent quota and does not retry. On 2026-11-24 Venice answered `HTTP 429: {}` with `x-ratelimit-type=chat x-ratelimit-remaining=0` on every model, after one opencode session sent 10,008 chat requests (about 960M estimated prompt tokens) in 9 hours; `x-ratelimit-resets` was 24 h after the first of those requests. So the web chat appears to allow about 10,000 requests per 24 hours (inferred from one occurrence).

If the proxy's own tool-call retry fails after the first attempt has streamed reasoning, the stream ends with an OpenAI-style error chunk and `[DONE]` (a `rate_limit_error` for a 429, else `server_error`), not silently.

You can also run the cleanup as:

```powershell
npm run clean-session
```

### 3. Start the proxy locally

If you want the proxy only:

```powershell
npm run proxy
```

If you want startup auth/restore first, then the proxy:

```powershell
npm start
```

By default it listens on:

```text
http://127.0.0.1:3456/v1
```

### 4. Smoke test the models endpoint

```powershell
npm run check:models
```

That starts an internal proxy instance, calls `/v1/models`, prints the returned models, and exits.

## Open WebUI setup

In Open WebUI, add an OpenAI-compatible connection with:

- Base URL: `http://127.0.0.1:3456/v1`
- API key: any non-empty value if the UI requires one

### Model feature suffix

For clients that only let you edit the model string, the proxy supports a small
subset of Venice-style model feature suffixes:

```text
<model_id>:<parameter>=<value>&<parameter>=<value>
```

Supported parameters are:

- `includeVeniceSystemPrompt`
- `webEnabled`
- `webScrapeEnabled`
- `xSearchEnabled`

Values may be `true`/`false`, `1`/`0`, `on`/`off`, or `yes`/`no`.

Examples:

```text
qwen3-4b:includeVeniceSystemPrompt=false
qwen3-4b:webEnabled=true&webScrapeEnabled=true
qwen3-4b:webEnabled=true&xSearchEnabled=true
```

For reasoning models, the proxy also recognizes OpenAI-style
`reasoning_effort: "none"` on chat completion requests. It forwards
`reasoning: false` to Venice and prefixes the latest user message with
`/no_think `, matching Venice web behavior. Existing callers may also send
`reasoning: false` directly.

### Agent endpoint models

Some models are only served by Venice's agents endpoint
(`POST /api/inference/chat/agents/venice?agentModelId=<id>`): they are missing from the
model catalog and the plain chat endpoint does not accept them. `deepseek-v4-1-flash-free`
is one. The proxy appends these to `/v1/models` and routes them by their own id on both
`/v1/chat/completions` and `/v1/responses`, streaming or not:

```bash
curl -s http://127.0.0.1:3456/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"deepseek-v4-1-flash-free","messages":[{"role":"user","content":"hi"}]}'
```

`VENICE_AGENT_MODELS` is a comma-separated list of the ids to route this way (default
`deepseek-v4-1-flash-free`). Venice decides what actually answers: the endpoint ignores
`agentModelId`, and every id tried in a live probe (October 2026, free account) was served by
DeepSeek V4.1 Flash. The endpoint takes no sampling parameters, system prompt field, or model
feature suffix: `temperature`/`top_p` are ignored, and system messages are sent as a leading
`[System]` user message.

Tool calling is not supported on these models, or on the `agentic` alias. A request with
`tools` (unless `tool_choice` is `"none"`, or `VENICE_TOOL_EMULATION=off`) gets a 400
`invalid_request_error` with `code: "tools_not_supported"` and `param: "tools"`. A live probe
showed why:

- Venice runs no client-defined tools here. The web app's request schema has a `clientTools`
  field (`{ name, description, inputSchema }`), but a made-up client tool was not handed back
  to the caller as a `function_call` item. The model went to Venice's server-side functions
  and got "Tool not found".
- Prompt-based emulation fails for the same reason: the model reaches for the server-side
  functions instead of writing tool-call text. In the opencode-like check it succeeded in 1
  of 5 runs non-streaming and 0 of 5 streaming.

On `/v1/responses`, any other model keeps going to the older workflow endpoint with
`VENICE_AGENTIC_MODEL`. Reasoning is returned as a `reasoning` item with a summary
(`response.reasoning_summary_text.*` events when streaming), separate from the answer.

If Open WebUI runs in Docker and the proxy runs on the host, use:

- `http://host.docker.internal:3456/v1`

If both run in the same Docker Compose project, use:

- `http://venice-openai-proxy:3456/v1`

## Tool calling (emulated)

Venice's web endpoints do not accept client-defined tools, so `POST /v1/chat/completions`
emulates OpenAI function calling in the prompt. This is what lets agentic clients such as
opencode (`@ai-sdk/openai-compatible`) read files and run commands through the proxy.

How it works:

1. When a request has a non-empty `tools` array, the proxy appends a "Tools" section to the
   system prompt. It lists each tool's name, description and JSON Schema parameters and asks
   the model to answer with one block per call, in the format its model family was trained on:

   | Model id | Format | A call looks like |
   | --- | --- | --- |
   | contains `glm` | `glm` (GLM-4.5+ template) | `<tool_call>read_file`<br>`<arg_key>path</arg_key>`<br>`<arg_value>src/a.js</arg_value>`<br>`</tool_call>` |
   | Qwen3-Coder (`qwen3-coder…`) | `json` (measured, see below) | `<tool_call>{"name": "read_file", "arguments": {"path": "src/a.js"}}</tool_call>` |
   | Qwen 3.5 and later (`qwen3-5-…`, `qwen3-6-…`, `e2ee-qwen3-6-…`, `qwen-3-8-…`), and exactly `deepseek-v4-1-flash` | `proxy` (see below) | `<proxy_call>{"name": "read_file", "arguments": {"path": "src/a.js"}}</proxy_call>` |
   | other Qwen (`qwen3-vl-…`, Qwen3/2507, `qwen3-8b`) | `qwen` (Qwen3 / Qwen3-VL template) | `<tool_call>`<br>`{"name": "read_file", "arguments": {"path": "src/a.js"}}`<br>`</tool_call>` |
   | anything else | `json` | `<tool_call>{"name": "read_file", "arguments": {"path": "src/a.js"}}</tool_call>` |
   | opt-in only (`VENICE_TOOL_FORMATS`) | `qwen-xml` (Qwen 3.5+ template; tools listed as JSON) | same as `qwen-coder` |
   | opt-in only (`VENICE_TOOL_FORMATS`) | `qwen-coder` (Qwen3-Coder template; tools listed as XML) | `<tool_call>`<br>`<function=read_file>`<br>`<parameter=path>`<br>`src/a.js`<br>`</parameter>`<br>`</function>`<br>`</tool_call>` |

   Qwen3-Coder's native XML format lost to JSON in live runs: the opencode-like `write()` came
   back exact in 20/20 runs with `json` but 5/20 with `qwen-coder`. In XML values the model
   either JSON-escaped line breaks or, when told not to, turned a `\n` that belonged to the
   source code into a line break.

   The `proxy` format is for models whose `<tool_call>` text never reaches the proxy. A raw
   dump of Venice's response for `qwen-3-8-27b` held only `meta` and `content` events, with
   the `<tool_call>` block cut out of the text, even mid-reasoning. Venice's backend parses
   those blocks itself and drops the result, so with `qwen-xml` this model returned no calls
   at all. `qwen3-6-27b` showed the same signature: the model announced a call, then only
   whitespace (and a stray `<think></think>`) arrived, with no parser warning. No server-side
   parser knows the `<proxy_call>` tag. The prompt rules out other tool-call tags without
   naming them: when it said "never `<tool_call>`", the model repeated the tag while thinking
   and Venice cut the rest of the reply, the real `<proxy_call>` included (raw dumps of the
   empty replies show the reasoning stopping right there). Results come back as
   `<proxy_result name id>`.

   The wording and tool lists follow each family's official chat template on Hugging Face,
   and the parsing follows the matching vLLM parser. A Qwen version counts as 3.5+ only when
   followed by `-`, `.` or the end of the id: `qwen3-8b` is Qwen3 8B, not Qwen 3.8. In the
   `glm`, `qwen-xml` and `qwen-coder` formats string values are written raw and other values as
   JSON; they are converted back using each tool's JSON Schema types (`True`/`False`/`None` are
   read too). The Qwen XML template writes `<parameter=KEY>\n` + value + `\n</parameter>`, so
   that pair of wrapping newlines is removed, and only as a pair: a value written without the
   leading one keeps its trailing newline, which belongs to the content. No other format trims
   anything from a value. Tool results are rendered as `<tool_response>` blocks for the native
   formats, and as `<tool_result name id>` for `json`.
   `VENICE_TOOL_FORMATS` overrides the table with comma-separated `pattern=format` entries,
   checked before the defaults (`*` matches every model). For example,
   `VENICE_TOOL_FORMATS="glm=json,kimi=qwen-xml"` puts GLM back on the generic format and Kimi
   on Qwen 3.5+'s. Whatever format was asked for, every format is accepted in the reply.

   The section is appended to the end of your own system prompt (after the last system
   message), never instead of it. With a long client prompt (opencode sends ~36K characters)
   instructions at the end hold up best. A one-line format reminder is also appended to the
   latest user turn, which is usually the tool results.
2. History is rendered in the same format. Earlier assistant `tool_calls` become
   `<tool_call>` blocks (assistant turns with `content: null` are kept), `tool` messages become
   user turns with the result blocks, and consecutive results are merged into one turn.
3. The model's reply is scanned for `<tool_call>` blocks and returned as standard
   `tool_calls`. Ids look like `call_<hex>`, `function.arguments` is a JSON string, `content`
   is the text before the first call (or `null`), and `finish_reason` is `"tool_calls"`.
   Text after the last call is dropped. One tolerant parser reads every format, whichever was
   asked for:
   - GLM `<arg_key>`/`<arg_value>` pairs;
   - Qwen `<function=NAME><parameter=KEY>` blocks, also without the `<tool_call>` wrapper
     (Qwen3-Coder sometimes drops it) and with missing `</parameter>` or `</function>` tags;
   - JSON inside the tag, also with the name on its own line first or inside `<function=…>`;
   - hybrids where a key tag runs into JSON: `<tool_call>NAME<arg_key>key": "value", ...}` or
     `<parameter=key": "value", ...}`;
   - DeepSeek DSML, even when the prompt asked for `<tool_call>` JSON: DeepSeek falls back to
     its native `<|tool▁call▁begin|>function<|tool▁sep|>NAME` + fenced JSON +
     `<|tool▁call▁end|>`, and Venice does not strip it, so without this it reached the client
     as ordinary content. The `<|tool▁calls▁begin|>`/`<|tool▁calls▁end|>` array wrapper and the
     ASCII-underscore spelling (`<|tool_call_begin|>`, `<|tool_sep|>`) are accepted too.
     (The separator in the tokens is U+2581; the pipes may be written as U+FF5C.)
   - the XML-ish DSML dialect that newer DeepSeek builds also emit, with the name and the
     arguments in attributes instead of a body:
     `<|DSML|calls>`<br>`<|DSML|invoke name="write">`<br>
     `<|DSML|parameter name="path" string="true">src/a.js</|DSML|parameter>`<br>
     `</|DSML|invoke>`<br>`</|DSML|calls>`.
     `string="true"` keeps the value verbatim (quotes, backslashes and newlines included);
     without it the value is read as JSON. Several invokes in one `<|DSML|calls>` block, an
     invoke with no parameters, and a block cut off at the end of the stream are handled too.
     The live model writes the pipe as the fullwidth U+FF5C and a space after it
     (`<|DSML| invoke name="write">`); that spelling, and mixed ones, are accepted, also
     across stream deltas. Closing tags may put the slash after the pipe
     (`<|/DSML|parameter>`). A single parameter named `arguments` whose value is an object
     is unwrapped into the call's arguments, also when a `name` parameter repeating the tool
     name sits next to it, and merged with other parameters next to it that the tool declares
     (`description` for a shell tool that requires one); a key in both places takes the
     object's value, and an undeclared parameter next to it leaves the call to a retry. An
     object followed by stray closing brackets (`{…}}`, `{…}]`) is read as that object; any
     other text after it is not. The model sometimes glues the value to the name with a colon and
     leaves out the `>`: `<|DSML|parameter name="arguments":{"path":"a.js",…}}</|DSML|parameter>`.
     That value is read as the JSON at its start (a stray trailing `}` is ignored), and a `>`
     inside it (an arrow function, say) is not taken for the end of the tag. The `arguments`
     object may also come as JSON text in a `string="true"` parameter; it is parsed unless
     the tool declares an `arguments` parameter of its own. When that text is not JSON but
     the bare value (`<|DSML|parameter name="arguments" string="true">cd src && ls</…>`),
     it goes to the tool's only required parameter if that one is a string (`command` for a
     shell tool). Other parameters the tool declares may come next to it (`workdir`, say)
     and are kept; a tool with several required parameters, an undeclared parameter next to
     it, a value cut off by the end of the stream or one that looks like broken JSON still
     gets a retry. An argument object
     written straight into the invoke, without parameter tags
     (`<|DSML|invoke name="shell">{"command":"ls"}</|DSML|invoke>`), is parsed when only
     closing tags follow it. A DSML invoke written inside `<tool_call>` or `<proxy_call>`
     (closed or not) is parsed as DSML, as are DSML parameters written there with no invoke tag
     when a `name` parameter names a known tool (one without a `name` argument of its own).
     An invoke tag that runs straight into the rest of a
     JSON call, `<|DSML|invoke name="shell","arguments":{"command":"ls"}}`, is read as that
     call and ends where its object closes; an invoke tag missing its `>` ends where the next
     tag starts. `<tool_call>` or `<proxy_call>` JSON closed by `</|DSML|parameter>` or
     `</|DSML|invoke>` instead of its own closer ends right after the complete JSON object.
     When that object misses only its last `}` (seen live several times), one is added, but only
     before such a DSML tag and only if the result is a call with a `name` and an `arguments`
     object; anything else is retried.

   Raw newlines and tabs inside JSON strings are escaped before parsing, and stray closing
   tags after the JSON are ignored. A block cut off at the end of the stream is still tried,
   but if its last value never closed it was truncated: it counts as unparsed (and is
   retried) rather than writing half a file.
   Fences inside the tags, `arguments` given as a string, and `parameters` instead of
   `arguments` are accepted. When `arguments` is missing or empty, keys next to `name` that
   the tool's schema declares are taken as the arguments
   (`{"name":"shell","command":"ls","arguments":{}}`); undeclared keys are dropped. A reply that is nothing but a JSON call object (bare or in one
   fenced block) naming a known tool is accepted too. A call that misses an argument the
   tool's schema marks as `required` is treated as unparsed.
4. Streaming sends text as it arrives and holds back only what could be the start of a
   `<tool_call>` tag. Each call is sent as two deltas: id, type and name first, then the
   arguments. `reasoning_content` passes through and is never scanned for calls.
5. Once the reply is complete the proxy stops reading and cancels the upstream request: right
   after a call when `parallel_tool_calls` is `false`, otherwise as soon as anything other than
   another `<tool_call>` follows a call. The model cannot go on with "Let me fix that".
   Whitespace, stray closing tags and DSML block markers are skipped while waiting for
   another call, but only for 2,000 characters: `deepseek-v4-1-flash-uncensored` sometimes
   looped on such filler after its call until Venice's output cap (~425K characters, about
   four minutes), and the client could not run the call until the stream ended. Past that the
   reply ends and the proxy logs `stopped reading after the calls` with the start of the
   filler.
6. A block that cannot be parsed is never sent to the client. If no call has been returned
   yet, the proxy cancels that upstream request and retries once. The raw reply goes back to
   the model with a one-line correction in its format, and the retry's call is returned (any
   text in the retry is not shown). Only if the retry also fails does the original block come
   back as plain text. Both raw outputs are logged (`tool emulation:` warnings, truncated to
   4,000 characters). An unparsable block after a valid call is dropped. A reply with no
   text and no call is retried the same way, with the call format repeated on the latest
   user turn. If a retry comes back empty (after an empty reply or an unparsable block),
   the client gets a retryable error, not an empty answer: an empty answer ended the task in
   opencode mid-way. Non-streaming requests get HTTP 502 with `code: "empty_reply"`; streaming
   ones an OpenAI-style `{"error": …}` chunk of type `server_error` and `[DONE]` (a plain 502
   if nothing was sent yet). opencode 2.3.2 retried both up to ten times with backoff (about
   80 s in all) and only then showed the error. This is the opposite of the reasoning-budget
   error below, which must stop opencode's retries. Non-streaming requests work the same
   way: the proxy reads the upstream as a stream internally.

`tool_choice` is honored in the prompt: `"auto"` (default), `"required"` (must call at least
one tool), `{"type":"function","function":{"name":"X"}}` (must call `X`), and `"none"`, which
turns emulation off for that request. `parallel_tool_calls: false` asks for at most one call
and keeps only the first.

Reasoning has a budget while tools are emulated. If a reply streams more than
`VENICE_TOOL_REASONING_BUDGET` characters of reasoning (default `32000`, `0` turns it off)
before any answer text or call, the proxy cancels that upstream request. It retries once with
reasoning off (`reasoning: false` and the `/no_think` prefix, as for a request that asks for
it) and a note asking the model to keep its reasoning brief. The note alone did not stop
`deepseek-v4-1-flash-uncensored`, which now and then overran twice in a row; with reasoning
off it answers, sometimes thinking aloud in the reply text first. If the retry still runs over,
the client gets an error instead of waiting for Venice's five-minute upstream timeout:
- non-streaming: HTTP 504 with `code: "reasoning_budget_exceeded"`. SDK clients retry a 504
  up to twice, which in live runs sometimes got an answer.
- streaming: an OpenAI-style `{"error": …}` chunk followed by `[DONE]`. Its type is
  `invalid_request_error`, although the client did nothing wrong: it is the only type that
  stops opencode's retry loop. With `server_error` or `model_error`, opencode 2.2.3 showed the
  error and re-sent the request about ten times, repeating the overrun for minutes. With this
  type it shows the message once and stops. The `openai` SDK raises it as an `APIError`. The default is about
twice the longest reasoning seen in a successful live run (16.5K characters), and a runaway
run reaches it in about a minute. Reasoning streamed before the cut has already reached the
client.

While tools are emulated, Venice's own system prompt and server-side search are turned off
for that request (`includeVeniceSystemPrompt`, `webEnabled`, `webScrapeEnabled` and
`xSearchEnabled` are sent as `false`, even when the model suffix asks for them), because they
compete with the tool instructions. The translate log shows `disabled_for_tools=…` when a
suffix setting was overridden.

Requests without `tools`, with an empty or unusable `tools` array, or with
`tool_choice: "none"` are handled exactly as before. Agent-endpoint models answer requests
with tools with a 400 (see [Agent endpoint models](#agent-endpoint-models)). Set `VENICE_TOOL_EMULATION=off` (also
`0`, `false`, `no`) to ignore `tools` entirely, the old behavior. The default is `on`.

### Tested models

Final run with `npm run check:tools` (October 2026): 5 opencode-like runs per mode, streaming
and not, plus the same 5 per mode with the file ending in a blank line, so 20 per model. The
opencode-like column counts the runs that returned the expected `write()` call with exactly
the right file content (a 30K-character system prompt, opencode's 12 tools, and content full of
quotes and backslashes), apart from trailing newlines, which are counted separately. Every
model also passed the `get_weather` round trip both ways, with no retries needed. "opencode"
means a manual session in opencode against real Venice: writing a new file, editing one (a
type check added, a function added, exports updated), writing a test file with escapes inside
a template literal, and a multi-file search.

| Model id | Format | opencode-like exact content | Trailing newlines kept | opencode | Status |
| --- | --- | --- | --- | --- | --- |
| `zai-org-glm-5-2` | `glm` | 20/20 | 19/20 | verified | recommended (Pro account; catalog id `zai-org-glm-5.2`) |
| `qwen3-coder-480b-a35b-instruct-turbo` | `json` | 20/20 | 16/20 | verified | recommended |
| `qwen-3-8-27b` | `proxy` | 20/20 | 19/20 | — | experimental |
| `qwen3-6-27b` | `proxy` | 20/20 | 20/20 | — | experimental |
| `qwen3-5-35b-a3b` | `proxy` | 20/20 | 16/20 | — | experimental |
| `e2ee-qwen3-6-35b-a3b` | `proxy` | not measured | — | — | experimental |
| `deepseek-v4-1-flash-uncensored` | `json` (+ DSML) | 79/80 | 79/80 | — | experimental |
| `deepseek-v4-1-flash` | `proxy` | 40/40, 12/12 (Dec) | 40/40, 12/12 (Dec) | — | recommended, unlimited |
| `deepseek-v4-1-flash-free` and other agent-endpoint models | — | — | — | — | unsupported |

- Missing trailing newlines are the models' habit: they mostly drop a file's single final
  newline (Qwen3-Coder most often), while files ending in a blank line kept both newlines in
  almost every run. No format path trims anything from a value; the offline checks cover
  values ending in `\n` and `\n\n` in every format.
- Qwen 3.5+ stays experimental. Earlier runs, on smaller samples, showed damaged escaping
  in file content (halved backslashes, a dropped character, curly instead of straight quotes),
  another tool called first, and empty replies. The empty replies came from the model writing
  the tag Venice strips while thinking. The prompt no longer names that tag, and an empty
  reply is retried once with the format repeated. With those fixes the final run had no
  failures and no retries.
- The DeepSeek rows were measured in November 2026 with 20 runs per mode (80 per model).
  `deepseek-v4-1-flash-uncensored` answered 87 of 106 upstream replies in XML DSML instead
  of the requested `<tool_call>` JSON; all of them were parsed, none needed a retry, and the
  one failure was over-escaped file content (`\"` written for `"`). Without the DSML parser
  most of these calls reached the client as text. `deepseek-v4-1-flash` drifts into DSML
  too, but Venice cuts DSML out of that model's stream (asked to echo a DSML block, the
  raw response came back with the block missing and nothing in its place), so with `json`
  most replies were empty: 35/80, with 115 of 156 upstream replies empty. The `proxy`
  format, whose rules say other tool-call syntax is removed, brings it to 77/80: two runs
  stayed empty after the retry and one dropped backslashes in the file. In November 2026
  Venice moved this id to the 1017 build, and empty replies became common again: on a
  hermes-like prompt 4 of 6 first attempts were empty and 1 of 6 stayed empty after the
  retry (the uncensored build: 10/10 at the first attempt). Such a request now ends in the
  retryable `empty_reply` error described above instead of an empty answer. The same format
  on the uncensored build scored 79/80 too but kept fewer trailing newlines (74/79), so that
  one stays on `json`. Turning reasoning off made both formats worse. Re-measured in
  December 2026 on the same 20+20-run protocol: `deepseek-v4-1-flash` in the `proxy` format
  went 40/40 with no retries and every trailing newline kept, and a shorter 12/12 re-run on
  2026-12-09 stayed at 100% with no retries and every trailing newline kept; it is the
  default of `check/tools.mjs` and the client.
- Qwen 3.8 can get stuck reasoning; the reasoning budget below stops it.
- Agent-endpoint models answer requests with tools with a 400: Venice runs only its own
  server-side tools there (see [Agent endpoint models](#agent-endpoint-models)).

Limitations:

- It is prompt-based. Whether a call comes back depends on the model following the format,
  and `tool_choice: "required"` or a named tool can be asked for but not enforced.
- Small models may break the format. A block with invalid JSON or an unknown tool name costs
  one retry (a second upstream request); if that fails too, it is returned as plain text.
- Output-length limits can cut off large arguments, such as a whole file passed to a write
  tool. A cut-off block whose values are all complete is accepted; one cut off mid-value is
  retried once, and comes back as text if the retry fails too.
- A streamed reply that starts with `{` or a fenced JSON block is held until it ends, so it
  can be checked for an untagged call.
- Large tool schemas make the system prompt long, which costs context on every request.
- `POST /v1/responses` is not covered: its `tools` are ignored.

To see what Venice actually sends for a model, set `VENICE_DUMP_UPSTREAM=<dir>`. Every
`/api/inference/chat` request body, its response headers and the raw response bytes (before
any parsing) are written to `<dir>`. Prompts are included, so keep `<dir>` outside the repo
and use it for local debugging only. Independently, for requests with tools the proxy logs one
`tool emulation: ignored upstream events …` line when Venice sent anything it does not use:
other event kinds, non-JSON lines, or unexpected fields on content events.

`npm run check:tool-emulation` runs the offline checks (parser, logged model outputs, retries,
history rendering, proxy wiring against a stubbed Venice client). `npm run check:tools` runs live
checks against a running proxy (model from `CHECK_PROXY_MODEL`, default `deepseek-v4-1-flash`, the
unlimited client default):

- a `get_weather` round trip, streaming and not;
- requests without tools, and two user messages in a row;
- an opencode-like scenario: a ~30K-character system prompt, the 12 tools a real opencode 2.2.3
  request carries (`check/opencode-tools.json`, captured from one),
  and a `write(path, content)` whose multi-line content is full of quotes and backslashes. It
  runs `CHECK_TOOLS_OPENCODE_RUNS` times per mode (default 5), prints the success rate, and
  fails below `CHECK_TOOLS_OPENCODE_MIN_RATE` (default `0.8`). Each run prints its duration
  and how many upstream attempts the proxy needed (2 after a retry). A failed run also prints
  the first position where the file content differs, with context on both sides. A second
  round writes the same file ending in a blank line (`\n\n`). Content is scored apart from
  trailing newlines, and how many runs kept them exactly is reported on its own.
  `CHECK_TOOLS_REASONING_EFFORT` adds `reasoning_effort` to every request (`none` turns
  Venice's reasoning off). `CHECK_TOOLS_ONLY=opencode` runs
  only this scenario, e.g. to compare formats for one model with
  `VENICE_TOOL_FORMATS="qwen3-coder=json"` on the proxy. Retries happen inside the
  proxy; the check sends `x-venice-tool-debug: 1`, which makes the proxy report them as
  `venice_tool_attempts` on the response (or on the final chunk when streaming).

## Docker

### Build

```powershell
docker build -t venice-openai-proxy .
```

### Run

```powershell
docker run --rm -p 3456:3456 `
  -e VENICE_EMAIL="$env:VENICE_EMAIL" `
  -e VENICE_PASSWORD="$env:VENICE_PASSWORD" `
  -v "${PWD}\\.venice-web-session.json:/data/.venice-web-session.json" `
  venice-openai-proxy
```

Create `.venice-web-session.json` (for example with `npm run login`) before starting the container. If the file does not exist, Docker creates a directory at that path instead, and login later fails with `EISDIR: illegal operation on a directory`. Mounting a directory to `/data`, as the Compose example does, avoids this.

Container behavior at startup:

- tries to restore `/data/.venice-web-session.json`
- if needed, logs in using the browserless `wreq-js` Clerk flow with `VENICE_EMAIL` and `VENICE_PASSWORD`
- persists the refreshed session
- starts the proxy and keeps it running

The Docker image defaults to:

- `HOST=0.0.0.0`
- `PORT=3456`
- `VENICE_SESSION_FILE=/data/.venice-web-session.json`

## Docker Compose

There is a ready-to-use example in `docker-compose.example.yml`.

Start it with:

```powershell
docker compose -f .\docker-compose.example.yml up --build
```

Example service:

```yaml
services:
  venice-openai-proxy:
    build: .
    container_name: venice-openai-proxy
    ports:
      - "3456:3456"
    environment:
      VENICE_EMAIL: ${VENICE_EMAIL}
      VENICE_PASSWORD: ${VENICE_PASSWORD}
      VENICE_SESSION_FILE: /data/.venice-web-session.json
    volumes:
      - ./venice-session:/data
    restart: unless-stopped
```

To seed an existing session, copy `.venice-web-session.json` into `./venice-session/` before the first start.

## Logging

To keep a copy of the log on disk, start the proxy with `npm run proxy:log` instead of `npm run proxy`. The output still shows in the terminal and is also written to `~/proxy.log` (`PROXY_LOG_FILE` to change it). The file is capped: past `LOG_MAX_BYTES` (default 10 MiB) it is renamed to `proxy.log.1`, older copies shift up, and only `LOG_KEEP` of them (default 3) are kept, so the logs take at most about 40 MiB. Rotation happens between lines.

The proxy logs:

- incoming request time
- origin
- request body length
- response status
- selected model
- `content_chars`
- `reasoning_chars`
- `tools` and `tool_calls` counts for requests that used tool emulation, plus `tool_attempts=2` when a call was retried (the translate line also shows `tools`, `tool_choice` and `tool_format`)
- on the translate line, `media_omitted=N` when images, files or audio were replaced with a note (see Notes and limitations), and `est_prompt_tokens` (the estimated prompt size sent to Venice) and `large_context=on` when the request opted in to the model's full context
- total request duration
- `in_flight` (requests being handled at that moment, the failing one included) on `request failed` and `upstream connection failed` lines
- on a Venice 429, its rate-limit headers in brackets after the reply, e.g. `HTTP 429: {} [x-ratelimit-type=… retry-after=…]`
- `venice_chat_remaining=N` on outgoing POST lines: the chat requests Venice says are left (the latest reply's `x-ratelimit-remaining`, which may come from a concurrent request). The web chat allows 10,000 requests per 24 hours; the window starts with the first request after the previous one ended
- `venice chat limit: remaining=N resets_at=…` when a window is first seen (after a start, or when the reset time moves by more than a minute; it jitters by a few ms within a window), and a `venice chat limit low: remaining=N (at or below T) resets_at=… in …` warning once per window at 5000, 2000, 1000, 500, 200, 100, 50 and 10 left
- `auth:` warnings when refreshing or restoring the session fails (with the error) and when the session file cannot be saved; the session file is written to a temporary file and renamed, so a failed write (e.g. a full disk, which emptied it on 2026-11-24) keeps the old file, and the working session stays in use
- stream duration for streaming completions

## Notes and limitations

- This is not the official Venice API.
- The proxy relies on Venice web auth behavior and may need adjustment if Venice changes its web flow.
- Fresh login is browserless, but it depends on `wreq-js` Chrome impersonation because Clerk currently rejects plain Node/curl HTTP fingerprints with 429s.
- Clerk JWTs are short-lived; the session file is important because it persists cookies needed for restore.
- The proxy does not perform interactive login during requests.
- Venice's chat endpoint keeps only the last of several same-role messages in a row, so `/v1/chat/completions` merges adjacent user (or assistant) messages into one turn, separated by a blank line. Tool results count as assistant turns, as before.
- Venice rejects any request containing a null byte (`String must not contain null bytes`), and tool output such as `find -print0` or a binary file can carry them. The proxy replaces null bytes with `�` (U+FFFD) in everything it sends to Venice, on every endpoint; the translate log line shows `null_bytes_replaced=N` when it did.
- Images, files and audio are not passed on: the proxy talks to Venice's text chat. On every endpoint (`/v1/chat/completions`, agent models such as `deepseek-v4-1-flash-free`, and `/v1/responses`), each `image_url`, `input_image`, `file`, `input_file` or `input_audio` part is replaced with a one-line note such as `[Image omitted (image/png): this connection carries text only, so the image was not delivered and you cannot see its content; reading or sending it again will not change that. Do not guess what it contains.]`. The note names a data URL's media type, a web URL up to 2000 characters (so the model can fetch it with its own tools; a longer one is left out rather than cut), or a file name, never the data. Before this, such parts were dropped silently, and a model that had read a screenshot with opencode's `read` tool (opencode sends the result as "Image read successfully" plus a user message holding only the image) described images it never saw. For non-agent models the translate log line shows `media_omitted=N` (agent models have no translate line); it counts every such part in the request, so in a long session it repeats for older images still in the history. The incoming body still carries the base64 data, which is why such sessions log request lengths of many megabytes while `est_prompt_tokens` stays small.
- For container startup, login/restore happens once before the server starts.

## Troubleshooting

### No valid session found

Run:

```powershell
npm run login
```

Or make sure the container has:

- `VENICE_EMAIL`
- `VENICE_PASSWORD`
- a writable mounted session path

### `/v1/models` returns auth errors

Usually this means the session file is stale or missing. Recreate it with `npm run login` locally, or restart the container with valid credentials so it can refresh the session on startup.

### Streaming feels buffered

The current `stream: true` path is implemented as incremental streaming from the Venice response stream. If a client still looks buffered, the next thing to check is the client itself, reverse proxies in front of this service, or buffering in Docker/network middleware.
