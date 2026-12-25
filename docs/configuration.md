# Configuration reference

<!-- agent-hint
covers: every configuration key and default of the plugins that use chat completions, request errors and timeouts
source: ovos_openai_plugin/api.py, ovos_openai_plugin/chat.py, ovos_openai_plugin/summarizer.py, ovos_openai_plugin/translate.py, ovos_openai_plugin/dialog_transformers.py
generated: no
verify: python3 docs/check_examples.py
see: docs/plugins.md
-->

This page lists the keys that each plugin reads from its own configuration block.
The RAG memory plugin has other keys: see [RAG memory](rag-memory.md).

## Connection keys

| Key | Default | Effect |
|---|---|---|
| `api_url` | `"https://api.openai.com/v1"` | Base URL of the server. The plugin adds `/chat/completions`. |
| `key` | `""` | API key, sent as `Authorization: Bearer <key>`. An empty key sends no header. |
| `model` | `"gpt-4o-mini"` | Model name that the server receives. |

## Generation keys

Each request carries these fields.

| Key | Request field | Default | Effect |
|---|---|---|---|
| `max_tokens` | `max_tokens` | `300` | Largest number of tokens in the reply |
| `temperature` | `temperature` | `0.5` | Sampling temperature |
| `top_p` | `top_p` | `0.2` | Nucleus sampling mass |
| `frequency_penalty` | `frequency_penalty` | `0` | Penalty for tokens that repeat |
| `presence_penalty` | `presence_penalty` | `0` | Penalty for tokens that are already in the text |
| `stop_token` | `stop` | `null` | Stop sequence, or a list of stop sequences |

The request field `n` is `1`.

## Other request fields

Servers and models differ in the fields that they accept.
The key `extra_params` is a mapping that the plugin merges into the request body after the fields above.

- It can add a field, such as `reasoning_effort` or `top_k`.
- It can replace a field, such as `max_tokens` or `temperature`.
- A value of `null` removes the field from the request, for a server that rejects it.
- It cannot replace or remove `messages`. The plugin logs a warning and ignores that entry.
- It cannot change or remove `stream` in a stream request. The plugin sets that field to `true` after the merge.
- When `extra_params` is not a mapping, it has no effect. The plugin logs a warning, except when the value is `null`.

```json
{
  "ovos-chat-openai-plugin": {
    "api_url": "https://api.openai.com/v1",
    "key": "sk-xxxx",
    "extra_params": {
      "reasoning_effort": "none",
      "top_k": 40,
      "stop": null
    }
  }
}
```

## Chat engine keys

| Key | Default | Effect |
|---|---|---|
| `system_prompt` | `null` | System message that the engine puts first in each conversation |
| `allow_system_prompts` | `false` | When `false`, the engine removes the system messages of the caller |

With `allow_system_prompts` set to `true`, the engine keeps the system messages of the caller.
When the first message is a system message and `system_prompt` is set, the engine joins them.
The joined text is `system_prompt`, a line break, then the text of the caller.

With `allow_system_prompts` set to `false`, the engine writes one warning to the log at the first removal.

## Summarizer keys

| Key | Default | Effect |
|---|---|---|
| `system_prompt` | see [Default system prompts](#default-system-prompts) | System message |
| `prompt_template` | see below | User message. `{content}` stands for the text. |

The default template is:

```text
Your task is to summarize the text into a suitable format.
Answer in plaintext with no formatting, 2 paragraphs long at most.
Focus on the most important information.
---------------------
{content}
```

## Dialog transformer keys

| Key | Default | Effect |
|---|---|---|
| `system_prompt` | see [Default system prompts](#default-system-prompts) | System message |
| `rewrite_prompt` | `null` | Instruction that goes before each reply. Without it, and without a `prompt` in the context, the reply does not change. |

## Default system prompts

The translator, the language detector, the summarizer and the dialog transformer read `system_prompt`.
An absent or empty value gives these texts.

| Plugin name | Default system prompt |
|---|---|
| `ovos-summarizer-openai-plugin` | Your task is to summarize text in a couple paragraphs. |
| `ovos-translate-openai-plugin` | You are a professional translator. Your task is to translate text |
| `ovos-lang-detect-openai-plugin` | You are a language guru. Your task is to detect text languages and respond with BCP-47 lang codes. You MUST answer ONLY with a language code |
| `ovos-dialog-transformer-openai-plugin` | Your task is to rewrite text as if it was spoken by a different character |

## Errors and timeouts

Each chat request has a connect timeout of 10 seconds and a read timeout of 60 seconds.
No key changes these values.

An HTTP error status raises `requests.RequestException`.
A full reply with an `error` field, or a body that is not JSON, also raises it.
In a stream, an `error` message from the server goes to the log, and the stream ends.

---
[← Plugins](plugins.md) · [Home](index.md) · [Persona integration →](persona-integration.md)
