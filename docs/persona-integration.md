# Persona integration

<!-- agent-hint
covers: the persona file, activation, memory, the demo persona and a persona server
source: ovos_openai_plugin/__init__.py, ovos_openai_plugin/chat.py, pyproject.toml
generated: no
verify: python3 docs/check_examples.py
see: docs/rag-memory.md
-->

This page tells you how to make a persona that answers with the chat engine.
[ovos-persona](https://github.com/OpenVoiceOS/ovos-persona) loads the persona and runs the conversation.

```bash
uv pip install --prerelease=allow ovos-openai-plugin ovos-persona
```

## Persona file

Put a JSON file in `~/.config/ovos_persona/`:

```json
{
  "name": "My LLM",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "https://api.openai.com/v1",
    "key": "sk-xxxx",
    "system_prompt": "You are a helpful assistant. Give short answers."
  }
}
```

| Field | Effect |
|---|---|
| `name` | Name that you say. Without it, ovos-persona uses the file name. |
| `handlers` | Plugin names that answer, in order. ovos-persona also accepts the field name `solvers`. |
| `ovos-chat-openai-plugin` | The [configuration](configuration.md) of the chat engine |

With the persona pipeline of ovos-persona in your intent pipeline, say "chat with My LLM".

When a request to the server fails before the first sentence of the answer, ovos-persona tries the next plugin in `handlers`.
When it fails after the first sentence, the answer stops there.

## Memory

The chat engine keeps no history.
ovos-persona keeps the history of each session and gives it to the engine.
Its default memory plugin is `ovos-agents-short-term-memory-plugin`.
The field `memory_module` selects another memory plugin, and `null` turns memory off.

A memory plugin can return context as a system message.
The chat engine removes system messages unless `allow_system_prompts` is `true`.
To answer with passages from your documents, see [RAG memory](rag-memory.md).

## Demo persona

The package registers a persona with the name `Remote Llama`.
It sends requests to `https://llama.smartgic.io/v1` with the model `llama3.1:8b`.
ovos-persona loads it from the installed package, with no file.

A third party runs that server, so the text of a request to this persona leaves your device.
ovos-persona reads its settings from `intents`, in the section `ovos-persona-pipeline-plugin`.
Without a `default_persona` setting, the default is the first persona that ovos-persona loaded.
Persona files load before the personas of installed packages.

To keep the demo persona unloaded, add it to the blacklist:

```json
{
  "intents": {
    "ovos-persona-pipeline-plugin": {
      "default_persona": "My LLM",
      "persona_blacklist": ["Remote Llama"]
    }
  }
}
```

## Persona server

[ovos-persona-server](https://github.com/OpenVoiceOS/ovos-persona-server) serves a persona with an OpenAI-compatible API.
Point `api_url` at its `/openai/v1` base, for example `http://localhost:8337/openai/v1`.
The server then holds the API keys and does the model work.

---
[← Configuration](configuration.md) · [Home](index.md) · [RAG memory →](rag-memory.md)
