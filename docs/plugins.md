# Plugins

<!-- agent-hint
covers: the class, entry point, methods and use of each plugin
source: pyproject.toml, ovos_openai_plugin/chat.py, ovos_openai_plugin/summarizer.py, ovos_openai_plugin/translate.py, ovos_openai_plugin/dialog_transformers.py, ovos_openai_plugin/rag_memory.py
generated: no
verify: python3 docs/check_examples.py
see: docs/configuration.md
-->

This page tells you what each plugin does and how to call it.
The [configuration reference](configuration.md) lists the keys.
The RAG memory plugin searches a vector store. The other plugins send requests to `/chat/completions`.

## Chat engine

- Plugin name: `ovos-chat-openai-plugin`
- Group: `opm.agents.chat`
- Class: `ovos_openai_plugin.chat.OpenAIChatEngine`

The engine answers a conversation that is a list of messages. A [persona](persona-integration.md) uses it.

| Method | Result |
|---|---|
| `continue_chat(messages, session_id="default", lang=None, units=None, tools=None)` | The full reply, as one `AgentMessage` |
| `stream_tokens(messages)` | The reply in pieces, as the server sends them. A piece can be part of a word. |
| `stream_sentences(messages)` | The reply one sentence at a time, for text-to-speech |
| `get_response(utterance)` | The reply text to one user sentence |

The engine does not send the session language or the unit system to the model.
To get answers in one language, name that language in `system_prompt`.

```python
from ovos_openai_plugin import OpenAIChatEngine
from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole

bot = OpenAIChatEngine({"key": "sk-xxxx"})

question = AgentMessage(MessageRole.USER, "Tell me a short story.")
for sentence in bot.stream_sentences([question]):
    print(sentence)
```

### Tool calls

The engine sets `supports_tools = True`.
The keyword argument `tools` of `continue_chat` takes `ToolBox` objects, OpenAI tool dictionaries, or a list of both.
When the model asks for a tool, the reply has the request in `tool_calls`.
Add the reply to the messages.
Run the tool, and add the result as a `MessageRole.TOOL` message with the same `tool_call_id`.
Then call `continue_chat` again.
The two stream methods do not take tools.
The `ovos-native-toolcall-loop` engine of [ovos-agentic-loop](https://github.com/OpenVoiceOS/ovos-agentic-loop) runs this loop.

## RAG memory

- Plugin name: `ovos-openai-rag-memory-plugin`
- Group: `opm.agents.memory`
- Class: `ovos_openai_plugin.rag_memory.PersonaServerRAGMemory`

The plugin searches a vector store before each turn and adds the passages to the conversation.
See [RAG memory](rag-memory.md).

## Summarizer

- Plugin name: `ovos-summarizer-openai-plugin`
- Group: `opm.agents.summarizer`
- Class: `ovos_openai_plugin.summarizer.OpenAISummarizer`

The method `summarize(document)` returns a summary of the text.
The default prompt asks for plain text of two paragraphs or less.
The method does not use its `lang` argument.

```python
from ovos_openai_plugin import OpenAISummarizer

summarizer = OpenAISummarizer({"key": "sk-xxxx"})
print(summarizer.summarize("A long document."))
```

## Translator

- Plugin name: `ovos-translate-openai-plugin`
- Group: `opm.lang.translate`
- Class: `ovos_openai_plugin.translate.OpenAITextTranslator`

The method `translate(text, target=None, source=None)` returns the translated text.
The plugin changes each language code into a language name with `linguatag`, and puts the name in the prompt.
It puts a code that has no name in the prompt as it is.
Without `target`, the plugin uses the `lang` value of the OVOS configuration.
Without `source`, the prompt names no source language.
The package has no list of languages: the model sets which languages give good results.

```python
from ovos_openai_plugin import OpenAITextTranslator

translator = OpenAITextTranslator({"key": "sk-xxxx"})
print(translator.translate("hello world", target="es-ES", source="en-US"))
```

In `mycroft.conf`, select it with `translation_module` in the `language` section:

```json
{
  "language": {
    "translation_module": "ovos-translate-openai-plugin",
    "ovos-translate-openai-plugin": {"key": "sk-xxxx"}
  }
}
```

## Language detector

- Plugin name: `ovos-lang-detect-openai-plugin`
- Group: `opm.lang.detect`
- Class: `ovos_openai_plugin.translate.OpenAITextLangDetector`

The method `detect(text)` asks the model for a language code, then standardizes the code with `linguatag`.
The method `detect_probs(text)` returns that code with the probability `1.0`.

```python
from ovos_openai_plugin import OpenAITextLangDetector

detector = OpenAITextLangDetector({"key": "sk-xxxx"})
print(detector.detect("Good morning."))
```

In `mycroft.conf`, select it with `detection_module` in the `language` section:

```json
{
  "language": {
    "detection_module": "ovos-lang-detect-openai-plugin",
    "ovos-lang-detect-openai-plugin": {"key": "sk-xxxx"}
  }
}
```

## Dialog transformer

- Plugin name: `ovos-dialog-transformer-openai-plugin`
- Group: `opm.transformer.dialog`
- Class: `ovos_openai_plugin.dialog_transformers.OpenAIDialogTransformer`

The plugin rewrites a reply before text-to-speech.
[ovos-audio](https://github.com/OpenVoiceOS/ovos-audio) loads it when its name is in the `dialog_transformers` section:

```json
{
  "dialog_transformers": {
    "ovos-dialog-transformer-openai-plugin": {
      "key": "sk-xxxx",
      "rewrite_prompt": "rewrite the text as if it was an angry old man speaking"
    }
  }
}
```

The rewrite instruction is the `prompt` value of the message context.
When the context has none, the plugin uses `rewrite_prompt`.
When both are absent, the reply does not change.
The user message of the request is the instruction, then `" : "`, then the reply.

The plugin has the priority `10`.
A plugin with a lower priority number runs first.
To turn the plugin off and keep its settings, set `"active": false` in its section.

---
[Home](index.md) · [Configuration →](configuration.md)
