"""Regenerate the operator table in docs/specifications/operators.md from the schema registry.

    python scripts/gen_operator_docs.py          # rewrite the generated block
    python scripts/gen_operator_docs.py --check  # exit 1 if the document is stale (used in tests/CI)
"""

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DOC = os.path.join(ROOT, "docs", "specifications", "operators.md")
BEGIN, END = "<!-- BEGIN GENERATED OPERATOR TABLE -->", "<!-- END GENERATED OPERATOR TABLE -->"


def table() -> str:
    from mle_runtime.ops.registry import all_schemas
    rows = ["| operator | inputs | outputs | dtypes | attributes (default) | providers |",
            "|---|---|---:|---|---|---|"]
    for name, s in sorted(all_schemas().items()):
        ins = str(s.min_inputs) if s.min_inputs == s.max_inputs else f"{s.min_inputs}–{s.max_inputs}"
        dts = ", ".join(d.name.lower() for d in s.dtypes) if len(s.dtypes) < 10 else "all"
        attrs = "; ".join(f"`{k}`: {a.kind}" + (" (required)" if a.required else f" ({a.default!r})")
                          for k, a in sorted(s.attrs.items())) or "—"
        rows.append(f"| `{name}` | {ins} | {s.num_outputs} | {dts} | {attrs} | {', '.join(s.providers)} |")
    return "\n".join(rows)


def render(text: str) -> str:
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{BEGIN}\n{table()}\n{END}{tail}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    with open(DOC, encoding="utf-8") as f:
        text = f.read()
    new = render(text)
    if a.check:
        if new != text:
            print("docs/specifications/operators.md is out of date; run scripts/gen_operator_docs.py")
            return 1
        return 0
    with open(DOC, "w", encoding="utf-8", newline="\n") as f:
        f.write(new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
