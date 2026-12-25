from unittest.mock import MagicMock

from ovos_openai_plugin.translate import OpenAITextTranslator


def test_the_prompt_names_the_languages():
    translator = OpenAITextTranslator({"key": "x"})
    translator.api = MagicMock()
    translator.translate("olá", target="ca", source="pt-BR")
    prompt = translator.api.request.call_args.args[0][1].content
    assert "from Portuguese (Brazil) into Catalan." in prompt
    translator.translate("olá", target="qaa")
    assert "into qaa." in translator.api.request.call_args.args[0][1].content
