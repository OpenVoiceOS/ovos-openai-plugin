# RAG memory

<!-- agent-hint
covers: the vector store memory plugin, its search request, its keys, inject modes and failures
source: ovos_openai_plugin/rag_memory.py, ovos_openai_plugin/chat.py
generated: no
verify: python3 docs/check_examples.py
see: docs/persona-integration.md
-->

This page tells you how to give a persona answers from your documents.
The plugin `ovos-openai-rag-memory-plugin` searches a vector store before each turn and adds the passages to the conversation.
The chat engine of the persona writes the answer.

```mermaid
flowchart LR
    U[User sentence] --> M[RAG memory]
    M -->|search| V[(Vector store)]
    V -->|passages| M
    M -->|messages with context| C[Chat engine]
    C --> A[Answer]
```

## Persona file

The plugin needs ovos-persona 0.9.0a6 or later, which gives the configuration block to a memory plugin.

```json
{
  "name": "kb-assistant",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "https://api.openai.com/v1",
    "key": "sk-xxxx",
    "allow_system_prompts": true
  },
  "memory_module": "ovos-openai-rag-memory-plugin",
  "ovos-openai-rag-memory-plugin": {
    "api_url": "http://localhost:8337/openai/v1",
    "vector_store_id": "vs_abc123",
    "system_prompt": "You are a helpful assistant."
  }
}
```

The chat engine and the memory plugin each have their own `api_url` and `key`.

## Vector store

The plugin only searches. It does not upload documents, make a vector store or make embeddings.
Make the store first, on a server with the OpenAI vector store search endpoint.
[ovos-persona-server](https://github.com/OpenVoiceOS/ovos-persona-server) is such a server:
see its [RAG guide](https://github.com/OpenVoiceOS/ovos-persona-server/blob/dev/docs/rag.md).

The plugin sends one request for each turn:

```text
POST {api_url}/vector_stores/{vector_store_id}/search
{"query": "<search text>", "max_num_results": 5}
```

It reads the `data` list of the reply.
Each item has `content`, `file_id` and `score`.
The `content` value is a text, or a list of parts with a `text` field.

## Keys

The plugin raises `ValueError` without `api_url` or `vector_store_id`, or with an unknown `inject_mode`.
ovos-persona then does not load the persona, and logs `Failed to load`.

| Key | Default | Effect |
|---|---|---|
| `api_url` | `null` | Required. Base URL of the server that holds the vector store. |
| `vector_store_id` | `null` | Required. Identifier of the vector store. |
| `key` | `null` | Bearer token for the search request |
| `max_history` | `10` | Number of messages kept for each session. `0` removes the limit. |
| `retrieval.max_num_results` | `5` | Largest number of passages that the search asks for |
| `retrieval.min_score` | `null` | The plugin drops passages with a lower score |
| `retrieval.query_mode` | `"utterance"` | `"history"` adds earlier user sentences to the search text |
| `retrieval.query_history_turns` | `3` | Number of earlier user sentences in `"history"` mode |
| `context.header` | `"Use the following retrieved context to answer the user's question. If the answer is not in the context, say you don't know."` | Text before the passages |
| `context.chunk_prefix` | `"- "` | Text before each passage |
| `context.chunk_separator` | `"\n\n"` | Text between passages |
| `context.include_sources` | `false` | `true` puts the `file_id` in brackets before each passage |
| `context.tool_name` | `"search_knowledge_base"` | Tool name in the `tool` inject mode |
| `inject_mode` | `"system"` | Where the passages go |
| `system_prompt` | `""` | System prompt of the memory plugin |
| `system_prompt_template` | `"{system}\n\n{header}\n\nContext:\n{context}"` | Template for the `system_prompt` inject mode |
| `user_template` | `"{header}\n\nContext:\n{context}\n\nQuestion: {utterance}"` | Template for the `user` inject mode |

## Inject modes

| `inject_mode` | Where the passages go | With `allow_system_prompts` set to `false` |
|---|---|---|
| `system` | In their own system message | The engine removes them |
| `system_prompt` | In one system message with `system_prompt` | The engine removes them |
| `developer` | In a message with the `developer` role | The model gets them |
| `user` | In the last user message | The model gets them |
| `tool` | In the result of a tool call, before the last user message | The model gets them |

The `developer` mode needs a server that accepts the `developer` role.
The `tool` mode needs a server that accepts tool call messages.
The plugin makes that tool call itself, with the user sentence as its `query` argument.

With `allow_system_prompts` set to `false`, the engine also removes the `system_prompt` of the memory plugin.
Put the prompt in the `system_prompt` of the chat engine in that case.

When the search returns no passage, the plugin adds no context.

## Failures

A search that fails does not stop the persona.
The plugin logs `RAG search failed (...); proceeding without retrieved context`, and the model answers without passages.
This occurs, for example, when the server has no search endpoint or rejects the key.
When answers do not use your documents, look for that line in the log.

The search request has no timeout.
A server that accepts the connection and does not answer holds the turn.

---
[← Persona integration](persona-integration.md) · [Home](index.md)
