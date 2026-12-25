# OVOS OpenAI Plugin

<!-- agent-hint
covers: what the package does, install, configuration and one Python example
source: pyproject.toml, ovos_openai_plugin/__init__.py, ovos_openai_plugin/api.py, ovos_openai_plugin/chat.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This package holds [OpenVoiceOS](https://openvoiceos.org) plugins that use a server with an OpenAI-compatible API.
With them, OVOS can chat, summarize, translate, detect a language and rewrite spoken replies with a language model.
The model runs on OpenAI or on another server with the same API, such as ollama, llama.cpp, vLLM or LocalAI.

| Plugin name | Group | What it does |
|---|---|---|
| `ovos-chat-openai-plugin` | `opm.agents.chat` | Chat agent for a persona, with tool calls |
| `ovos-openai-rag-memory-plugin` | `opm.agents.memory` | Adds passages from a vector store to the conversation |
| `ovos-summarizer-openai-plugin` | `opm.agents.summarizer` | Summarizes a text |
| `ovos-translate-openai-plugin` | `opm.lang.translate` | Translates a text |
| `ovos-lang-detect-openai-plugin` | `opm.lang.detect` | Detects the language of a text |
| `ovos-dialog-transformer-openai-plugin` | `opm.transformer.dialog` | Rewrites a reply before text-to-speech |

The package also registers a demo persona, `Remote Llama`.

## Install

```bash
uv pip install --prerelease=allow ovos-openai-plugin
```

The option `--prerelease=allow` is necessary, because these pages describe the prerelease.
The stable release on PyPI does not have the chat engine, the RAG memory, the translator or the language detector.

Run the command in the environment that runs OpenVoiceOS, then restart OpenVoiceOS.
The plugins need a server with the OpenAI `/chat/completions` endpoint.
The RAG memory plugin is the exception: it needs the vector store search endpoint.
Set an API key when the server asks for one.
To use a persona, also install [ovos-persona](https://github.com/OpenVoiceOS/ovos-persona):

```bash
uv pip install --prerelease=allow ovos-openai-plugin ovos-persona
```

## Configuration

### Persona

Save this file as `~/.config/ovos_persona/my-llm.json`:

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

With the persona pipeline of ovos-persona in your intent pipeline, say "chat with My LLM".

### mycroft.conf

Add only the sections that you use.

```json
{
  "dialog_transformers": {
    "ovos-dialog-transformer-openai-plugin": {
      "api_url": "https://api.openai.com/v1",
      "key": "sk-xxxx",
      "rewrite_prompt": "rewrite the text as if you were explaining it to a 5-year-old"
    }
  },
  "language": {
    "translation_module": "ovos-translate-openai-plugin",
    "detection_module": "ovos-lang-detect-openai-plugin",
    "ovos-translate-openai-plugin": {
      "api_url": "https://api.openai.com/v1",
      "key": "sk-xxxx"
    },
    "ovos-lang-detect-openai-plugin": {
      "api_url": "https://api.openai.com/v1",
      "key": "sk-xxxx"
    }
  }
}
```

With a `rewrite_prompt`, the dialog transformer sends the text of skill replies to the server.

### Common keys

Every plugin reads these keys, except the RAG memory plugin, which has [its own keys](docs/rag-memory.md).

| Key | Default | Effect |
|---|---|---|
| `api_url` | `"https://api.openai.com/v1"` | Base URL of the server. The plugin adds `/chat/completions`. |
| `key` | `""` | API key, sent as a Bearer token. An empty key sends no `Authorization` header. |
| `model` | `"gpt-4o-mini"` | Model name that the server receives. Set it to a model that your server has. |

The [configuration reference](docs/configuration.md) lists the other keys.

## Example

```python
from ovos_openai_plugin import OpenAIChatEngine

bot = OpenAIChatEngine({
    "api_url": "https://api.openai.com/v1",
    "key": "sk-xxxx",
    "system_prompt": "You give short answers.",
})

print(bot.get_response("What is the capital of France?"))
```

The text of the answer depends on the model.

## Documentation

| Page | What you get there |
|---|---|
| [Plugins](docs/plugins.md) | Each plugin: its class, methods, configuration and Python use |
| [Configuration](docs/configuration.md) | Every configuration key and its default, request errors and timeouts |
| [Persona integration](docs/persona-integration.md) | Persona files, activation, memory and the demo persona |
| [RAG memory](docs/rag-memory.md) | Answers that use passages from a vector store |
| [OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/openai-plugin/) | This package in the context of OpenVoiceOS |

## Credits

Developed by [TigreGótico](https://tigregotico.pt) for [OpenVoiceOS](https://openvoiceos.org).
goldyfruit hosts the public server that the `Remote Llama` demo persona uses.

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

[Apache-2.0](LICENSE)
