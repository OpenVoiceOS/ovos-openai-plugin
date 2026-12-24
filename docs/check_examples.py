#!/usr/bin/env python3
"""Compare the tables and examples of the pages with the source, read as text."""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "ovos_openai_plugin"
failures = []


def check(what, documented, actual):
    if documented != actual:
        failures.append(f"{what}: page has {documented!r}, source has {actual!r}")


def page(name):
    return (ROOT / name).read_text(encoding="utf-8")


def section(text, heading):
    return re.search(rf"^##+ {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.M | re.S).group(1)


def rows(text, first_header):
    """Cells of the body rows of the table that starts with ``| first_header |``."""
    table = re.search(rf"^\| {re.escape(first_header)} \|.*\n\|[-| ]+\|\n((?:\|.*\n?)+)", text, re.M).group(1)
    return [[c.strip() for c in line.strip().strip("|").split("|")] for line in table.splitlines()]


def plain(cell):
    return cell.strip("`")


def literal(cell):
    return json.loads(plain(cell))


def gets(module, name):
    """``{key: default}`` of every ``<name>.get("key", default)`` in a module."""
    tree = ast.parse((SRC / module).read_text(encoding="utf-8"))
    constants = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 for t in n.targets if isinstance(t, ast.Name) and t.id.startswith("DEFAULT_")}
    found = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and ast.unparse(node.func.value) == name
                and isinstance(node.args[0], ast.Constant)):
            default = None
            if len(node.args) > 1:
                arg = node.args[1]
                default = constants[arg.id] if isinstance(arg, ast.Name) else ast.literal_eval(arg)
            found[node.args[0].value] = default
    return found


def classes(module):
    tree = ast.parse((SRC / module).read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}


def init_of(cls):
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")


def default_prompt(module, cls):
    """The string after ``or`` in ``self.system_prompt = ... or "..."``."""
    for node in ast.walk(init_of(classes(module)[cls])):
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "self.system_prompt":
            return ast.literal_eval(node.value.values[1])


# entry points: README table and the sections of docs/plugins.md
entry_points = tomllib.loads(page("pyproject.toml"))["project"]["entry-points"]
persona_names = list(entry_points.pop("opm.plugin.persona"))
plugins = {name: (group, target) for group, items in entry_points.items() for name, target in items.items()}

documented = {plain(r[0]): plain(r[1]) for r in rows(page("README.md"), "Plugin name")}
check("README plugin table", documented, {n: g for n, (g, _) in plugins.items()})
documented = {
    name: (group, f"{module}:{cls}")
    for name, group, module, cls in re.findall(
        r"- Plugin name: `([^`]+)`\n- Group: `([^`]+)`\n- Class: `([\w.]+)\.(\w+)`", page("docs/plugins.md"))
}
check("docs/plugins.md entry points", documented, plugins)
for name in persona_names:
    if f"`{name}`" not in page("docs/persona-integration.md"):
        failures.append(f"demo persona {name!r} is not in docs/persona-integration.md")

# methods named in the pages exist in the class (get_response is inherited)
chat = classes("chat.py")["OpenAIChatEngine"]
methods = {n.name for n in chat.body if isinstance(n, ast.FunctionDef)} | {"get_response"}
named = {plain(r[0]).split("(")[0] for r in rows(page("docs/plugins.md"), "Method")}
check("chat engine methods", sorted(named - methods), [])


def signature(function):
    """``[(name, default)]`` of a function, without ``self``; the default is ``None`` when it has none."""
    args = [a.arg for a in function.args.args if a.arg != "self"]
    defaults = [ast.unparse(d) for d in function.args.defaults]
    return list(zip(args, [None] * (len(args) - len(defaults)) + defaults))


# a documented signature is the start of the real one, in the same order
real = {n.name: signature(n) for n in chat.body if isinstance(n, ast.FunctionDef)}
for row in rows(page("docs/plugins.md"), "Method"):
    documented = ast.parse(f"def {plain(row[0])}: pass").body[0]
    if documented.name in real:
        shown = signature(documented)
        check(f"signature of {documented.name}", shown, real[documented.name][:len(shown)])

# demo persona values
init = ast.parse((SRC / "__init__.py").read_text(encoding="utf-8"))
demo = next(ast.literal_eval(n.value) for n in init.body
            if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "LLAMA_DEMO")
for key in ("api_url", "model"):
    value = demo["ovos-chat-openai-plugin"][key]
    if f"`{value}`" not in page("docs/persona-integration.md"):
        failures.append(f"demo persona {key} {value!r} is not in docs/persona-integration.md")

# connection keys
api_init = init_of(classes("api.py")["OpenAIChatCompletions"])
arg_defaults = dict(zip([a.arg for a in api_init.args.args][-len(api_init.args.defaults):],
                        [ast.literal_eval(d) for d in api_init.args.defaults]))
connection = {"api_url": arg_defaults["api_url"], "key": arg_defaults["api_key"], "model": arg_defaults["model"]}
for name in ("README.md", "docs/configuration.md"):
    check(f"{name} connection keys", {plain(r[0]): literal(r[1]) for r in rows(page(name), "Key")}, connection)

# generation keys and request fields
tree = ast.parse((SRC / "api.py").read_text(encoding="utf-8"))
payload = next(n.value for n in ast.walk(tree)
               if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "payload")
generation = {}
for field, value in zip(payload.keys, payload.values):
    if isinstance(value, ast.Call) and ast.unparse(value.func) == "self.config.get":
        default = ast.literal_eval(value.args[1]) if len(value.args) > 1 else None
        generation[value.args[0].value] = (field.value, default)
config_page = page("docs/configuration.md")
documented = {plain(r[0]): (plain(r[1]), literal(r[2]))
              for r in rows(section(config_page, "Generation keys"), "Key")}
check("generation keys", documented, generation)

# keys of each plugin
plugin_keys = {
    "Chat engine keys": ("chat.py", set()),
    "Summarizer keys": ("summarizer.py", set()),
    "Dialog transformer keys": ("dialog_transformers.py", set()),
}
for heading, (module, _) in plugin_keys.items():
    own = set(gets(module, "self.config")) - set(connection)
    check(heading, sorted(plain(r[0]) for r in rows(section(config_page, heading), "Key")), sorted(own))


def or_default(module, key):
    """The literal after ``or`` in ``self.config.get("key") or <literal>``, else the ``get`` default."""
    for node in ast.walk(ast.parse((SRC / module).read_text(encoding="utf-8"))):
        if (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
                and ast.unparse(node.values[0]) == f"self.config.get({key!r})"):
            return ast.literal_eval(node.values[1])
    return gets(module, "self.config")[key]


for heading, module, keys in (("Chat engine keys", "chat.py", ("system_prompt", "allow_system_prompts")),
                              ("Dialog transformer keys", "dialog_transformers.py", ("rewrite_prompt",))):
    table = {plain(r[0]): r[1] for r in rows(section(config_page, heading), "Key")}
    check(f"{heading} defaults", {k: literal(table[k]) for k in keys}, {k: or_default(module, k) for k in keys})
check("translate.py keys", sorted(gets("translate.py", "self.config")), sorted([*connection, "system_prompt"]))

# default prompts
documented = {plain(r[0]): r[1] for r in rows(section(config_page, "Default system prompts"), "Plugin name")}
check("default system prompts", documented, {
    "ovos-summarizer-openai-plugin": default_prompt("summarizer.py", "OpenAISummarizer"),
    "ovos-translate-openai-plugin": default_prompt("translate.py", "OpenAITextTranslator"),
    "ovos-lang-detect-openai-plugin": default_prompt("translate.py", "OpenAITextLangDetector"),
    "ovos-dialog-transformer-openai-plugin": default_prompt("dialog_transformers.py", "OpenAIDialogTransformer"),
})
template = next(ast.literal_eval(n.value) for n in classes("summarizer.py")["OpenAISummarizer"].body
                if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "TEMPLATE")
check("summarizer template", re.search(r"```text\n(.*?)```", config_page, re.S).group(1), template)

# RAG memory keys
rag = gets("rag_memory.py", "self.config")
rag.pop("retrieval")
rag.pop("context")
rag.update({f"retrieval.{k}": v for k, v in gets("rag_memory.py", "retrieval").items()})
rag.update({f"context.{k}": v for k, v in gets("rag_memory.py", "ctx").items()})
rag["system_prompt"] = ""  # default of AgentContextManager.system_prompt
documented = {plain(r[0]): literal(r[1]) for r in rows(page("docs/rag-memory.md"), "Key")}
check("RAG memory keys", documented, rag)
rag_tree = ast.parse((SRC / "rag_memory.py").read_text(encoding="utf-8"))
modes = next(ast.literal_eval(n.value) for n in rag_tree.body
             if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "_VALID_MODES")
check("inject modes", sorted(plain(r[0]) for r in rows(page("docs/rag-memory.md"), "`inject_mode`")),
      sorted(modes))

# examples: JSON parses and names known keys, Python parses and imports exported names
known = {
    "ovos-chat-openai-plugin": set(gets("chat.py", "self.config")),
    "ovos-openai-rag-memory-plugin": set(gets("rag_memory.py", "self.config")) | {"system_prompt"},
    "ovos-translate-openai-plugin": set(gets("translate.py", "self.config")),
    "ovos-lang-detect-openai-plugin": set(gets("translate.py", "self.config")),
    "ovos-dialog-transformer-openai-plugin": set(gets("dialog_transformers.py", "self.config")),
}
for name in known:
    if name != "ovos-openai-rag-memory-plugin":
        known[name] |= set(connection) | set(generation) | {"extra_params"}
exported = next(ast.literal_eval(n.value) for n in init.body
                if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "__all__")


def check_blocks(where, node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key in known and isinstance(value, dict):
                check(f"{where} unknown keys of {key}", sorted(set(value) - known[key]), [])
            check_blocks(where, value)


pages = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
blocks = 0
for path in pages:
    for language, body in re.findall(r"^```(json|python)\n(.*?)^```", path.read_text(encoding="utf-8"), re.M | re.S):
        blocks += 1
        try:
            if language == "json":
                check_blocks(path.name, json.loads(body))
                continue
            for node in ast.walk(ast.parse(body)):
                if isinstance(node, ast.ImportFrom) and node.module == "ovos_openai_plugin":
                    check(f"{path.name} imports", sorted({a.name for a in node.names} - set(exported)), [])
        except (ValueError, SyntaxError) as error:
            failures.append(f"{path.name}: bad {language} block: {error}")

# every page is in the index
index = page("docs/index.md")
check("docs/index.md pages", sorted(re.findall(r"\]\(([\w-]+\.md)\)", index)),
      sorted(p.name for p in (ROOT / "docs").glob("*.md") if p.name != "index.md"))

print(f"compared: {len(plugins)} plugins, {len(connection) + len(generation)} chat keys, "
      f"{len(rag)} RAG keys, {blocks} code blocks in {len(pages)} pages")
for failure in failures:
    print(f"FAIL {failure}")
sys.exit(1 if failures else 0)
