"""serve/frontend.py's Ergo tool format: Amazon's template reads `tool.function` (Hugging Face's nested form), while
the other models' templates take the flat tool dict.  The OpenAI and Anthropic adapters must hand Ergo the nested one,
or every request with tools dies with "dict object has no attribute 'function'".

    python -m unittest serve.test_ergo_tools
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import (ChatTemplate, ErgoRewriter, anthropic_to_messages,  # noqa: E402
                            openai_to_messages, parse_tool_call)

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
OPENAI_TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Weather.", "parameters": SCHEMA}}
ANTHROPIC_TOOL = {"name": "get_weather", "description": "Weather.", "input_schema": SCHEMA}
REQ = {"messages": [{"role": "user", "content": "hi"}]}


class ErgoTools(unittest.TestCase):
    def test_openai_keeps_the_nested_form(self):
        _, tools, _ = openai_to_messages(dict(REQ, tools=[OPENAI_TOOL]), ergo=True)
        self.assertEqual(tools, [OPENAI_TOOL])
        _, flat, _ = openai_to_messages(dict(REQ, tools=[OPENAI_TOOL]))   # (the other templates)
        self.assertEqual(flat, [OPENAI_TOOL["function"]])

    def test_anthropic_wraps_them(self):
        _, tools, _ = anthropic_to_messages(dict(REQ, tools=[ANTHROPIC_TOOL]), ergo=True)
        self.assertEqual(tools, [OPENAI_TOOL])

    def test_a_call_is_rewritten_and_parsed(self):
        rw = ErgoRewriter()
        out = "".join(rw.feed(p) for p in ['<ctrl', '3>{"name":"get_weather","arg',
                                           'uments":{"city":"Paris"}}<ctrl', '4>']) + rw.finish()
        self.assertEqual(out, '<tool_call>get_weather<arg_key>city</arg_key>'
                              '<arg_value>Paris</arg_value></tool_call>')
        call = parse_tool_call(out[len("<tool_call>"):-len("</tool_call>")])
        self.assertEqual((call.name, call.arguments), ("get_weather", {"city": "Paris"}))

    def test_the_template_renders_them(self):
        # the fragment of Amazon's template that failed: {%- set function = tool.function -%}
        src = ("{# Ergo: <ctrl0> ... CodeExecutor #}{% for tool in tools %}{%- set function = tool.function -%}"
               "{{ function.name }}:{{ function.parameters.type }};{% endfor %}{{ messages[0].content }}")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ergo.jinja"
            p.write_text(src, encoding="utf-8")
            tpl = ChatTemplate(p)
            self.assertTrue(tpl.ergo)
            messages, tools, kwargs = openai_to_messages(dict(REQ, tools=[OPENAI_TOOL]), ergo=True)
            self.assertEqual(tpl.render(messages, tools=tools, **kwargs), "get_weather:object;hi")


if __name__ == "__main__":
    unittest.main()
