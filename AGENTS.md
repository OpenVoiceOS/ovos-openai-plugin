# ovos-openai-plugin

OVOS plugins that use an OpenAI-compatible API: chat engine, RAG memory, summarizer, translator, language detector and dialog transformer.

## Map

| Path | Content |
|---|---|
| `ovos_openai_plugin/api.py` | `OpenAIChatCompletions`: the HTTP client, the request body and the stream reader |
| `ovos_openai_plugin/chat.py` | `OpenAIChatEngine` |
| `ovos_openai_plugin/rag_memory.py` | `PersonaServerRAGMemory` |
| `ovos_openai_plugin/summarizer.py` | `OpenAISummarizer` |
| `ovos_openai_plugin/translate.py` | `OpenAITextTranslator`, `OpenAITextLangDetector` |
| `ovos_openai_plugin/dialog_transformers.py` | `OpenAIDialogTransformer` |
| `ovos_openai_plugin/__init__.py` | Exports and the `LLAMA_DEMO` persona |
| `ovos_openai_plugin/version.py` | Release automation writes it. Do not edit it. |
| `test/` | Unit tests |
| `test/end2end/` | One ovoscope test file: the chat engine in a persona, with a local stub server |
| `docs/` | User documentation. `docs/check_examples.py` compares it with the source. |
| `pyproject.toml` | Metadata, dependencies and entry points |

## Commands

Setup:

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
```

| Command | CI workflow |
|---|---|
| `.venv/bin/pytest test` | `.github/workflows/build_tests.yml`, `.github/workflows/coverage.yml` |
| `.venv/bin/pytest test/end2end` | `.github/workflows/ovoscope.yml` |
| `ruff check .` | `.github/workflows/lint.yml` |
| `python3 docs/check_examples.py` | none: run it after a change to the source or the docs |

## Rules that tests enforce

- `extra_params` merges after the request fields, and `null` removes a field. It never changes `messages` (`test/test_extra_params.py`).
- A wrong `extra_params` type logs a warning and raises no error (`test/test_extra_params.py`).
- The chat engine warns once when it removes a system message, and the warning names the two settings (`test/test_dropped_system_warning.py`).
- `stream_sentences` returns the last text of a stream, with or without final punctuation (`test/test_chat.py`).
- The translator prompt names languages, and keeps a code that has no name (`test/test_translate_prompt.py`).
- A failed vector store search leaves the user message in place (`test/test_rag_memory.py`).

## Rules of the repository

- Open pull requests against `dev`. A merge into `dev` publishes an alpha (`release_workflow.yml`).
- A push to `master` publishes a stable release (`publish_stable.yml`).
- `.github/workflows/license_check.yml` checks the dependency licenses on pull requests.
- `downstream_report.txt` is the output of `.github/workflows/downstream.yml`.
