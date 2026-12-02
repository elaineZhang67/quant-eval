"""Export the official tau-bench airline and retail tool schemas to JSON.

This reads the literal dictionaries returned by each tool class's get_info()
method, so exporting schemas does not require installing tau-bench's runtime
dependencies.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TAU_BENCH = ROOT / "vendor" / "tau-bench"
OUTPUT = ROOT / "data" / "tau_bench_tool_schemas.json"


def schema_from_file(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "get_info":
                for statement in item.body:
                    if isinstance(statement, ast.Return):
                        schema = ast.literal_eval(statement.value)
                        if not isinstance(schema, dict):
                            raise TypeError(f"get_info() in {path} did not return a dictionary")
                        return schema
    raise ValueError(f"No literal get_info() schema found in {path}")


def export_domain(domain: str) -> list[dict]:
    tool_dir = TAU_BENCH / "tau_bench" / "envs" / domain / "tools"
    schemas = [
        schema_from_file(path)
        for path in sorted(tool_dir.glob("*.py"))
        if path.name != "__init__.py"
    ]
    return sorted(schemas, key=lambda value: value["function"]["name"])


def main() -> None:
    output = {
        "airline": export_domain("airline"),
        "retail": export_domain("retail"),
    }
    OUTPUT.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for domain, schemas in output.items():
        names = ", ".join(schema["function"]["name"] for schema in schemas)
        print(f"{domain}: {len(schemas)} tools ({names})")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
