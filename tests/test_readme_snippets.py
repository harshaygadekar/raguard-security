"""Check that the python snippets in README.md compile and, where possible, run."""

import ast
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parent.parent / "README.md"
# Strip blockquote markers so snippets inside "> ```python" notes are found too.
_TEXT = re.sub(r"(?m)^> ?", "", README.read_text(encoding="utf-8"))
BLOCKS = re.findall(r"```python\n(.*?)```", _TEXT, flags=re.DOTALL)


def test_readme_has_python_snippets():
    assert len(BLOCKS) >= 4


@pytest.mark.parametrize("code", BLOCKS, ids=[f"block{i}" for i in range(len(BLOCKS))])
def test_readme_snippet(code):
    compile(code, "README.md", "exec")
    # ponytail: blocks using a user-supplied `retriever` are compile-only;
    # running them would need a real vector store and LLM.
    if "retriever" in code:
        return
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.ImportFrom) and node.module:
            pytest.importorskip(node.module.split(".")[0])
    exec(code, {})
