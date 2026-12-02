"""Measure the `browser` tool's wire-schema cost the way `/context` does.

`Session.context_breakdown` sums approx_text_tokens(name + "\n" + description +
"\n" + json.dumps(parameters, sort_keys=True, separators=(",", ":"))) per tool;
this prints that figure for `browser` alone, plus the parameters-only part.
"""
import json, sys, os
sys.path.insert(0, os.getcwd())
from scripts.real_tool_surface import build_real_tools
from local_operator.compaction.tokens import approx_text_tokens, count_text_tokens
tools = build_real_tools(".")
b = next(t for t in tools if t.name == "browser")
params = json.dumps(b.parameters, sort_keys=True, separators=(",", ":"))
whole = b.name + "\n" + (b.description or "") + "\n" + params
print(json.dumps({
    "whole_chars": len(whole), "whole_tokens_context": approx_text_tokens(whole),
    "whole_tokens_tiktoken": count_text_tokens(whole),
    "params_chars": len(params), "params_tokens_context": approx_text_tokens(params),
    "description_chars": len(b.description or ""),
}))
