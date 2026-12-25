# History-Aware Query Rewriting

In a conversation, the latest message often only makes sense next to the ones
before it:

```text
user:      Which company builds the Model K warehouse robot?
assistant: Acme Robotics Corporation builds it.
user:      Where is it headquartered?
```

LightRAG sends `conversation_history` to the answer model, but retrieval
searches with the latest message alone. "Where is it headquartered?" names no
entity, so keyword extraction and vector search have nothing to match, and the
answer model gets context about headquarters in general, or none at all.

`rewrite_query_with_history` fixes this by first rewriting the follow-up into a
standalone query, for example "Where is Acme Robotics Corporation
headquartered?", and retrieving with that.

## Turning it on

| Where | How |
| --- | --- |
| Python | `QueryParam(conversation_history=[...], rewrite_query_with_history=True)` |
| REST (`/query`, `/query/stream`, `/query/data`) | `"rewrite_query_with_history": true` in the request body |
| Server default | `QUERY_REWRITE_WITH_HISTORY=true`. This also applies to the Ollama-compatible `/api/chat` and the OpenAI-compatible chat endpoints, whose clients send the history with every message |

A request field overrides the server default. The default is `false`.

## What changes

When the switch is on, the mode is not `bypass`, and the history holds at least
one non-system message with text:

1. The **keyword** role LLM (see
   [RoleSpecificLLMConfiguration.md](./RoleSpecificLLMConfiguration.md)) gets
   the last 6 history messages, each cut to its last 2000 characters, and the
   latest message, and returns a standalone query. System messages are left
   out: they hold instructions, not the topics a follow-up refers to.
2. Keyword extraction, chunk vector search, KG chunk selection and the reranker
   use the rewrite.
3. The answer prompt still carries the **original** question and the history, so
   the reply answers what the user asked, in the user's words. The token budget
   is charged for the original question, because that is what the prompt holds.

Without history, without the switch, or in `bypass` mode, nothing changes and no
extra call is made.

## Cost and caching

Each query that rewrites makes one more LLM call, on the keyword role's queue
at query priority. The rewrite is not cached. Queries carrying a conversation
history never read or write the answer cache, so the rewrite cannot leak into a
cached answer for another conversation. Keyword extraction of the rewritten
query is cached as usual.

To keep the extra latency low, point the keyword role at a small, fast model.

## Failures

The rewrite never makes a query fail. If the call raises, returns no text, only
reasoning, or a reply cut off by the output token limit, a warning is logged and
retrieval uses the original question. Cancellation still propagates.

The reply is cleaned before use: `<think>` blocks are dropped, only the first
non-empty line is kept, a leading label such as `Standalone query:` and
surrounding quotes are removed.

## Seeing the rewrite

`/query/data` (and `aquery_data`, or `raw_data` of `aquery_llm`) reports the
outcome in `metadata.query_rewrite` whenever a rewrite was attempted:

```json
{
  "metadata": {
    "query_rewrite": {
      "original": "Where is it headquartered?",
      "rewritten": "Where is Acme Robotics Corporation headquartered?",
      "applied": true
    }
  }
}
```

- `applied` is `false` when the model returned the question unchanged (it was
  already standalone) or when the rewrite failed. Then `rewritten` equals
  `original`.
- `error` is present only when the LLM call raised, and holds the exception
  type and message.
- The field is absent when no rewrite was attempted.
