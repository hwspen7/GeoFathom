"""Audit tracked project text and filenames for CJK script characters.

External user inputs and runtime source snapshots are not repository prose.
Scientific Greek symbols, SI units and mathematical notation are permitted.
This is a script check, not a natural-language classifier.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import json
from pathlib import Path
import re
import subprocess
import sys

CJK = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af\U00020000-\U000323af]"
)
TEXT = {
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".html",
    ".css",
    ".scss",
    ".vue",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".md",
    ".rst",
    ".txt",
    ".ini",
    ".cfg",
    ".ps1",
    ".bat",
    ".cmd",
    ".sh",
    ".cpp",
    ".c",
    ".h",
    ".hpp",
    ".cmake",
    ".sql",
    ".xml",
    ".svg",
    ".csv",
    ".geojson",
    ".ipynb",
    ".rs",
    ".go",
    ".java",
    ".lock",
}


def audit(root):
    raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
    findings = []
    for name in raw.decode("utf-8").split("\0"):
        if not name:
            continue
        if CJK.search(name):
            findings.append({"path": name, "line": 0, "reason": "CJK filename"})
        p = root / name
        if not p.is_file() or (
            p.suffix.lower() not in TEXT
            and p.name
            not in (
                "Dockerfile",
                "Makefile",
                "LICENSE",
                ".gitignore",
                ".env.example",
            )
        ):
            continue
        try:
            content = p.read_text(encoding="utf-8-sig")
        except UnicodeError:
            findings.append(
                {"path": name, "line": 0, "reason": "Non UTF-8 tracked text"}
            )
            continue
        for i, line in enumerate(content.splitlines(), 1):
            if CJK.search(line):
                findings.append(
                    {"path": name, "line": i, "reason": "CJK project text"}
                )
    return findings


def main():
    root = Path(__file__).resolve().parents[2]
    findings = audit(root)
    print(
        json.dumps(
            {"passed": not findings, "findings": findings},
            ensure_ascii=True,
            indent=2,
        )
    )
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
