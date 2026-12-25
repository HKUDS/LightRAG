# Hardening LightRAG Behind a Reverse Proxy

A reverse proxy, a ban tool and a WAF can protect a LightRAG server, but each needs something only the server knows: which login failed, which routes are expensive, and which inputs are free text. This page lists all three, with example configurations.

Nothing here is on by default, and none of it changes how a request is answered.

- [Security event log](#security-event-log)
- [Banning clients with fail2ban or CrowdSec](#banning-clients-with-fail2ban-or-crowdsec)
- [Rate limits per route cost](#rate-limits-per-route-cost)
- [WAF rules and free text](#waf-rules-and-free-text)

## Before you start

The server has to see the real client IP. uvicorn reads it from `X-Forwarded-For` only when the request comes from an address in `FORWARDED_ALLOW_IPS` (default `127.0.0.1,::1`). Set it to the proxy's address when the proxy runs on another host or LightRAG runs in a container. Otherwise every event carries the proxy's IP, and a ban tool that acts on it blocks every client at once. See the *Client IP behind the proxy* note in [Nginx Reverse Proxy Configuration](./LightRAG-API-Server.md#nginx-reverse-proxy-configuration).

## Security event log

Set a file path to turn it on:

```bash
SECURITY_LOG_FILE=/var/log/lightrag/security.log
```

The server then appends one JSON object per line. It refuses to start when it cannot write the file. These events are not written to the main log.

```json
{"ts": "2026-12-23T10:15:30.123+00:00", "event": "login_failed", "client_ip": "203.0.113.9", "principal": "9f2c4e1ab07d5e38", "method": "POST", "route": "/login", "status": 401, "reason": "credentials"}
```

| Field | Content |
|---|---|
| `ts` | UTC time, ISO 8601 with milliseconds |
| `event` | One of the events below |
| `client_ip` | Client address as the server sees it, or `null` when the transport has none |
| `principal` | Who the request belongs to (see below), or `null` when that is not known |
| `method` | HTTP method |
| `route` | Route template such as `/documents/track_status/{track_id}`, or `null` when the request was refused before a route was matched. Never the raw URL |
| `status` | HTTP status that was sent |
| `reason` | Why, from a fixed list |

The order of the fields is fixed, so a filter can match on it.

| `event` | `reason` | Meaning |
|---|---|---|
| `login_failed` | `credentials` | Wrong username or password on `/login` |
| `login_locked` | `rate_limited` | `/login` answered 429 because of `LOGIN_MAX_FAILED_ATTEMPTS` |
| `token_invalid` | `signature` | The token was not signed with this server's `TOKEN_SECRET` |
| `token_invalid` | `malformed` | The bearer value is not a JWT, or lacks a required claim |
| `token_invalid` | `revoked` | The token is genuine but no longer accepted: the account was removed, its password changed, or the server's authentication mode changed |
| `token_expired` | `expired` | The token is genuine and past its expiry |
| `api_key_invalid` | `mismatch` | A wrong API key was sent, as `X-API-Key` or as a bearer value on the Ollama and OpenAI compatible routes |
| `admission_refused` | `capacity` | Upload, text insert, scan or reprocess answered 429 |
| `admission_refused` | `unavailable` | The same routes answered 503 |

A request writes at most one event. A request without any credential writes none.

`/health` answers 200 to everyone and only shortens its answer for a caller it does not recognize, so an event on that route has status 200. The WebUI polls `/health` with its stored token, which is why the ban examples below ask for a 401 on `token_invalid`.

### Principals and personal data

`principal` is `api_key` for a request that used the API key, `guest` for a guest, and otherwise the first 16 hex digits of `HMAC-SHA256(TOKEN_SECRET, "lightrag-security-principal-v1" || username)`. The raw username is never written, whether the account exists or not, and neither are passwords, tokens, keys, query text or file names. Without `TOKEN_SECRET` nobody can check a guessed username against the log.

Rotating `TOKEN_SECRET` changes every principal, so entries from before and after a rotation cannot be linked. It also makes every token issued before it fail as `token_invalid` with `signature`, so pause bans for that reason until users have signed in again.

`client_ip` is personal data in many jurisdictions, and a keyed hash of a username still is too. Decide how long you need the file and let log rotation enforce it. LightRAG does not rotate or delete it. It reopens the file after a rename, in every gunicorn worker, so no signal or restart is needed:

```
# /etc/logrotate.d/lightrag-security
/var/log/lightrag/security.log {
    daily
    rotate 14
    missingok
    notifempty
    compress
    delaycompress
}
```

Do not use `copytruncate`: lines written during the copy are lost.

## Banning clients with fail2ban or CrowdSec

Both examples ban on the same events:

- `login_failed` and `login_locked`
- `api_key_invalid`
- `token_invalid` with `signature` or `malformed`, answered 401

They never ban on `revoked` or `token_expired`. An open browser tab produces both after a password change or a long weekend. `admission_refused` means the server is busy, not that the client is hostile.

Install the files from [`docs/examples/reverse-proxy`](./examples/reverse-proxy).

### fail2ban

```bash
cp docs/examples/reverse-proxy/fail2ban/filter.d/lightrag.conf /etc/fail2ban/filter.d/
cp docs/examples/reverse-proxy/fail2ban/jail.d/lightrag.conf /etc/fail2ban/jail.d/
fail2ban-regex /var/log/lightrag/security.log /etc/fail2ban/filter.d/lightrag.conf
systemctl reload fail2ban
```

The jail bans an address for one hour after 10 matches in 10 minutes. When LightRAG or the proxy runs in Docker, the ban has to go to the `DOCKER-USER` chain, because published ports bypass `INPUT`. The jail file has the line for it.

### CrowdSec

```bash
cp docs/examples/reverse-proxy/crowdsec/acquis.d/lightrag.yaml /etc/crowdsec/acquis.d/
cp docs/examples/reverse-proxy/crowdsec/parsers/s01-parse/lightrag.yaml /etc/crowdsec/parsers/s01-parse/
cp docs/examples/reverse-proxy/crowdsec/scenarios/lightrag-bf.yaml /etc/crowdsec/scenarios/
cscli explain --file /var/log/lightrag/security.log --type lightrag
systemctl reload crowdsec
```

## Rate limits per route cost

One limit for the whole server is either too loose for a query, which runs an LLM, or too tight for the status polling of the WebUI. Use three classes:

| Class | Routes | Why |
|---|---|---|
| auth | `POST /login` | Every attempt costs one bcrypt |
| expensive | `/query`, `/query/stream`, `/query/data`, `/api/chat`, `/api/generate`, `/v1/chat/completions`, `/documents/upload`, `/documents/text`, `/documents/texts`, `/documents/scan`, `/documents/reprocess_failed`, and every write below `/graph/` (`entity/create`, `entity/edit`, `entity/delete`, `relation/create`, `relation/edit`, `relation/delete`, `entities/merge`) | Calls an LLM or an embedding model, or starts pipeline work |
| cheap | Everything else: `/health`, `/auth-status`, document lists and status, graph reads, the WebUI | A storage read at most |

[`nginx.conf`](./examples/reverse-proxy/nginx.conf) and [`traefik.yaml`](./examples/reverse-proxy/traefik.yaml) implement these classes per client IP. The numbers are starting points for one team behind one address. Raise them when many users share an IP.

With `LIGHTRAG_API_PREFIX` set, add the prefix to the paths in both files.

These limits count requests per address. They do not replace `LOGIN_MAX_FAILED_ATTEMPTS`, which counts failures per address and username, or the pipeline's own admission limit.

## WAF rules and free text

A document about Linux contains `/etc/passwd`, a question about SQL contains `UNION SELECT`, and an entity can be called `<script>`. Rules that look for those strings block legitimate requests, while turning the WAF off for `/query` or `/documents` also removes its protocol, path and header checks there.

Exclude only the inputs below, and only from the injection and XSS rule groups. The exclusion is per input, never for the whole route: every other input of the same route stays covered. With the OWASP Core Rule Set 4 those groups are the tags `attack-lfi`, `attack-rfi`, `attack-rce`, `attack-injection-php`, `attack-injection-generic`, `attack-injection-java`, `attack-ssrf`, `attack-xss` and `attack-sqli`.

| Route | Free-text inputs |
|---|---|
| `POST /query` | `query`, `response_type`, `hl_keywords`, `ll_keywords`, `conversation_history`, `user_prompt` |
| `POST /query/stream` | `query`, `response_type`, `hl_keywords`, `ll_keywords`, `conversation_history`, `user_prompt` |
| `POST /query/data` | `query`, `response_type`, `hl_keywords`, `ll_keywords`, `conversation_history`, `user_prompt` |
| `POST /api/chat` | `messages[].content`, `system`, `options` |
| `POST /api/generate` | `prompt`, `system`, `options` |
| `POST /v1/chat/completions` | `messages[].content` |
| `POST /documents/text` | `text`, `file_source`, `chunking.params` |
| `POST /documents/texts` | `texts`, `file_sources`, `chunking.params` |
| `POST /documents/upload` | `file` |
| `POST /documents/source_check` | `files[].name` |
| `POST /documents/source_conflicts/repair` | `canonical_source_key` |
| `GET /graphs` | `label` |
| `GET /graph/label/search` | `q` |
| `GET /graph/entity/exists` | `name` |
| `POST /graph/entity/create` | `entity_name`, `entity_data` |
| `POST /graph/entity/edit` | `entity_name`, `updated_data` |
| `DELETE /graph/entity/delete` | `entity_name` |
| `POST /graph/entities/merge` | `entities_to_change`, `entity_to_change_into` |
| `POST /graph/relation/create` | `source_entity`, `target_entity`, `relation_data` |
| `POST /graph/relation/edit` | `source_id`, `target_id`, `updated_data` |
| `DELETE /graph/relation/delete` | `source_entity`, `target_entity` |

`[]` stands for each element of a list. An input that is an object with free keys, such as `updated_data` or `options`, is excluded with everything in it.

The same list is in the OpenAPI schema: each of these inputs carries `"x-lightrag-free-text": true`. `/api/chat`, `/api/generate` and `/v1/chat/completions` parse their own body, so the schema has no body for them and the table is the only source. A test keeps the table and the code equal.

Also exclude `password` on `POST /login`. That form comes from FastAPI and cannot carry the marker.

[`crs-exclusions.conf`](./examples/reverse-proxy/crs-exclusions.conf) holds these exclusions for the OWASP Core Rule Set 4 on ModSecurity 2 and 3. Load it after the rules, as `RESPONSE-999-EXCLUSION-RULES-AFTER-CRS.conf`. It selects inputs by name and not by route, so use it only for the virtual host that serves LightRAG.

Three settings outside that file matter as well:

- The Core Rule Set refuses the `DELETE` method by default, which LightRAG uses to delete documents, entities and relations. Add it to `tx.allowed_methods` in `crs-setup.conf`.
- ModSecurity inspects a request body only up to `SecRequestBodyLimit`. Set it to at least `MAX_UPLOAD_SIZE`, or large uploads are refused.
- The Log4Shell rule reads the raw request line, so a graph search for text that contains `${jndi:` is still refused.
