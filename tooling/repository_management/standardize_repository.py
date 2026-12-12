"""Apply the preregistered functional layout to a clean standardization checkout.

The manifest binds every original file to its Git blob and destination. No
scientific algorithms are intentionally changed. This is a candidate migration,
not a qualification certificate. Review the generated audit and run all gates
before publishing the staged changes. Untracked files are never staged.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
import posixpath
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "scripts/repository/standardization-plan.json"
SELF = "scripts/repository/standardize_repository.py"
PLAN_NAME = "scripts/repository/standardization-plan.json"
PACKAGES = {
    "analysis", "cartography", "core", "geometry", "imagery", "intelligence",
    "jobs", "places", "services", "storage", "terrain", "vision",
    "scripts", "benchmarks",
}
TEXT = {
    ".py", ".ps1", ".bat", ".cmd", ".sh", ".md", ".rst", ".toml", ".yml",
    ".yaml", ".json", ".txt", ".ini", ".cfg", ".cmake", ".ts", ".tsx",
    ".js", ".mjs", ".cjs", ".html", ".cpp", ".cu", ".h", ".hpp",
    ".css", ".lock",
}


def git(*args, data=None):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], input=data)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_tree():
    result = {}
    for item in git("ls-tree", "-r", "-z", "HEAD").split(b"\0"):
        if item:
            header, name = item.split(b"\t", 1)
            mode, kind, sha = header.decode("ascii").split()
            require(kind == "blob", "Unexpected non-file tree entry")
            result[name.decode("utf-8")] = (mode, sha)
    return result


def safe_path(name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in name,
            "Unsafe manifest path: " + name)
    return ROOT.joinpath(*p.parts)


def verify_manifest(rows):
    tree = read_tree()
    names = {r["old"] for r in rows}
    require(len(names) == len(rows), "Duplicate source path")
    extras = set(tree) - names
    require(extras == {SELF, PLAN_NAME}, "Unexpected tracked files: " + repr(extras))
    require(set(tree) >= names, "Baseline files missing")
    require(not git("status", "--porcelain", "--untracked-files=no").strip(),
            "Tracked working tree or index is dirty; preserve existing edits first")
    require(git("branch", "--show-current").decode().strip() == "repository-standardization",
            "Run only on repository-standardization")
    dest = set()
    for row in rows:
        old, new = row["old"], row["new"]
        require(tree[old] == (row["mode"], row["blob"]), "Baseline blob differs: " + old)
        src, dst = safe_path(old), safe_path(new)
        require(src.is_file() and not src.is_symlink(), "Missing or linked source: " + old)
        require(new.casefold() not in dest, "Destination collision: " + new)
        dest.add(new.casefold())
        if old != new:
            require(not dst.exists(), "Destination already exists: " + new)
            require(not any(p.is_symlink() for p in dst.parents if p != ROOT),
                    "Linked destination parent: " + new)
    for package in ("scripts", "benchmarks"):
        require(not (ROOT / package / "__init__.py").exists(),
                "Unexpected package initializer: " + package)


def immutable(path):
    # Published data and qualification evidence are moved byte-for-byte.
    # Do not rewrite historic digests, measurements, or provenance.
    return (path.startswith(("docs/validation/", "docs/benchmarks/",
                             "docs/building-city-figures/", "tests/fixtures/"))
            or (path.startswith("docs/") and Path(path).suffix in
                {".json", ".svg", ".csv", ".png", ".pdf"}))


def path_rewriter(mapping):
    variants = {}
    for old, new in mapping.items():
        if old == new:
            continue
        for sep in ("/", "\\", "\\\\"):
            variants[old.replace("/", sep)] = new.replace("/", sep)
    pattern = re.compile(
        r"(?<![A-Za-z0-9_.-])(?:" +
        "|".join(re.escape(x) for x in sorted(variants, key=len, reverse=True)) +
        r")(?![A-Za-z0-9_.-])")
    return lambda s: pattern.sub(lambda m: variants[m.group()], s)


def split_path_rewriter(mapping):
    # Only rewrite literal repository-relative Path concatenations, not
    # arbitrary identifiers or runtime-generated artifact names.
    by_root = defaultdict(dict)
    for old, new in mapping.items():
        if old != new and old.count("/") == 1:
            root, name = old.split("/")
            by_root[root][name] = new
    roots = "|".join(re.escape(x) for x in sorted(by_root))
    pattern = re.compile(
        r"(?P<q>['\"])(?P<root>" + roots + r")(?P=q)"
        r"(?P<close>\)?)(?P<sep>\s*/\s*)"
        r"(?P<q2>['\"])(?P<name>[^'\"\r\n/\\]+)(?P=q2)")
    def change(m):
        target = by_root[m["root"]].get(m["name"])
        if not target:
            return m.group()
        tail = target.split("/", 1)[1]
        return (m["q"] + m["root"] + m["q"] + m["close"] +
                m["sep"] + m["q2"] + tail + m["q2"])
    return lambda s: pattern.sub(change, s)


def evaluate_anchor(node, file):
    """Resolve only static pathlib expressions rooted in __file__."""
    if isinstance(node, ast.Call):
        if (isinstance(node.func, ast.Name) and node.func.id == "Path"
                and len(node.args) == 1 and isinstance(node.args[0], ast.Name)
                and node.args[0].id == "__file__"):
            return file
        if isinstance(node.func, ast.Attribute):
            base = evaluate_anchor(node.func.value, file)
            if base is not None:
                if node.func.attr in {"resolve", "absolute"} and not node.args:
                    return base
                if node.func.attr == "joinpath" and all(
                        isinstance(a, ast.Constant) and isinstance(a.value, str)
                        for a in node.args):
                    for a in node.args:
                        if PurePosixPath(a.value).is_absolute():
                            return None
                        base = base / a.value
                    return base
                if (node.func.attr == "with_name" and len(node.args) == 1
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)):
                    return base.with_name(node.args[0].value)
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = evaluate_anchor(node.value, file)
        return base.parent if base is not None else None
    if (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute)
            and node.value.attr == "parents" and isinstance(node.slice, ast.Constant)
            and type(node.slice.value) is int and node.slice.value >= 0):
        base = evaluate_anchor(node.value.value, file)
        if base is not None and node.slice.value < len(base.parents):
            return base.parents[node.slice.value]
    if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            and isinstance(node.right, ast.Constant) and isinstance(node.right.value, str)):
        base = evaluate_anchor(node.left, file)
        if base is not None and not PurePosixPath(node.right.value).is_absolute():
            return base / node.right.value
    return None


def anchor_rewrite(text, old, new, mapping):
    tree = ast.parse(text, filename=old)
    raw = text.encode("utf-8")
    starts = [0]
    for line in raw.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    edits = []
    for n in ast.walk(tree):
        if not isinstance(n, (ast.Call, ast.Attribute, ast.Subscript, ast.BinOp)):
            continue
        before = evaluate_anchor(n, PurePosixPath(old))
        if before is None:
            continue
        before = posixpath.normpath(str(before))
        if before.startswith("../"):
            continue
        after = evaluate_anchor(n, PurePosixPath(new))
        if after is None:
            continue
        target = mapping.get(before, before)
        if posixpath.normpath(str(after)) == target:
            continue
        expr = "Path(__file__).resolve().parents[" + str(len(PurePosixPath(new).parts)-1) + "]"
        if target != ".":
            expr += " / " + json.dumps(target)
        start = starts[n.lineno-1] + n.col_offset
        end = starts[n.end_lineno-1] + n.end_col_offset
        edits.append((start, end, expr.encode("utf-8")))
    chosen = []
    for start, end, value in sorted(edits, key=lambda x: (x[0], -x[1])):
        if not chosen or start >= chosen[-1][1]:
            chosen.append((start, end, value))
    for start, end, value in reversed(chosen):
        raw = raw[:start] + value + raw[end:]
    return raw.decode("utf-8")


def powershell_root(text, moved):
    if moved:
        text = re.sub(r"""(Join-Path\s+\$PSScriptRoot\s+)(['"])\.\.\2""",
                      lambda m: m[1] + m[2] + r"..\.." + m[2], text)
        text = re.sub(r"Split-Path\s+-Parent\s+\$PSScriptRoot",
                      "(Split-Path -Parent (Split-Path -Parent $PSScriptRoot))", text)
        text = re.sub(r"Split-Path\s+\$PSScriptRoot\s+-Parent",
                      "(Split-Path -Parent (Split-Path -Parent $PSScriptRoot))", text)
    return text


def initializer(text, categories, package):
    # Use one stable flat Python module identity after the physical move.
    # Subdirectories are not separate public packages; no alias imports
    # or duplicated wrapper modules are generated.
    suffix = (
        "\n# Public module identities remain stable across physical categorization.\n"
        "from pathlib import Path as _LayoutPath\n"
        "_layout_root = _LayoutPath(__file__).resolve().parent\n"
        "_layout_categories = " + repr(tuple(sorted(categories))) + "\n"
        "__path__.extend(str(_layout_root / part) for part in _layout_categories)\n"
        "del _LayoutPath, _layout_root, _layout_categories\n"
    )
    if package == "scripts":
        suffix += (
            "\n\ndef repository_script_path(name):\n"
            "    \"\"\"Resolve a unique categorized script or data filename.\"\"\"\n"
            "    from pathlib import Path\n"
            "    if Path(name).name != name:\n"
            "        raise ValueError('Expected a script filename')\n"
            "    matches = [Path(folder) / name for folder in __path__\n"
            "               if (Path(folder) / name).is_file()]\n"
            "    if len(matches) != 1:\n"
            "        raise FileNotFoundError(name)\n"
            "    return matches[0]\n"
        )
    return text.rstrip() + "\n" + suffix


def workflow_updates(text, old):
    if old == ".github/workflows/resolve-check-history.yml":
        # Historical deletion is not a migration gate. Keep its triggers.
        return text
    # Every applicable existing acceptance workflow also runs on the
    # standardization branch; do not remove any original branch or job.
    lines = text.splitlines(keepends=True)
    in_push = False
    for i, line in enumerate(lines):
        if re.match(r"^  \S", line):
            in_push = line.strip() == "push:"
        if in_push and re.match(r"^    branches:\s*\[", line):
            if "repository-standardization" not in line:
                lines[i] = line.replace("]", ", repository-standardization]", 1)
    return "".join(lines)


def update_config(text, old):
    if old == "pyproject.toml":
        text = text.replace('intelligence = ["research_skill.md"]',
                            'intelligence = ["prompts/research_skill.md"]')
        if "include_namespace_packages" not in text:
            text = text.replace("[tool.coverage.report]\n",
                                "[tool.coverage.report]\ninclude_namespace_packages = true\n")
    if old.startswith(".github/workflows/"):
        text = workflow_updates(text, old)
        # Matrix-dependent lock filenames and glob paths are not single
        # literal file references.
        text = text.replace("requirements/" + "$" + "{{", "requirements/locks/" + "$" + "{{")
        text = text.replace("tests/test_building*.py", "tests/vision/test_building*.py")
        text = text.replace("scripts/building*.py", "scripts/building/building*.py")
        text = text.replace("scripts/offline*", "scripts/acceptance/offline*")
    return text


def direct_entrypoint(text, old, new):
    # A directly executed script has its new category (not the repository)
    # as sys.path[0]. Keep the documented file-based entrypoints usable
    # without changing the canonical imports during normal module loading.
    if old == new or not old.endswith(".py") or old.split("/")[0] not in {
            "scripts", "benchmarks", "examples"}:
        return text
    tree = ast.parse(text, filename=old)
    index = 0
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(
            tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
        index = tree.body[0].end_lineno
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            index = max(index, node.end_lineno)
    # Preserve shebangs, coding comments, docstrings and future imports.
    if index == 0:
        for i, line in enumerate(text.splitlines()[:2], 1):
            if line.startswith("#!") or re.match(r"^#.*coding[:=]", line):
                index = i
    setup = (
        "\n# Resolve project imports consistently when invoked as a file.\n"
        "if __package__ in (None, ''):\n"
        "    import sys as _entry_sys\n"
        "    from pathlib import Path as _EntryPath\n"
        "    _entry_root = str(_EntryPath(__file__).resolve().parents[2])\n"
        "    if _entry_root not in _entry_sys.path:\n"
        "        _entry_sys.path.insert(0, _entry_root)\n"
        "    del _entry_sys, _EntryPath, _entry_root\n\n"
    )
    lines = text.splitlines(keepends=True)
    lines.insert(index, setup)
    return "".join(lines)


def transform(text, old, new, mapping, literal, split):
    if old.endswith(".py"):
        text = anchor_rewrite(text, old, new, mapping)
    if old.endswith(".ps1"):
        text = powershell_root(text, old != new)
    text = literal(text)
    text = split(text)
    text = update_config(text, old)
    if old == "scripts/Test-WindowsLaunchers.ps1":
        # The launcher contract builds a miniature checkout in a temp dir.
        # Create its new categorized parent before writing the stub.
        text = text.replace("Join-Path $checkout 'scripts'", "Join-Path $checkout 'scripts\\launchers'")
    if old == "tests/test_acceptance_launcher.py":
        # This test deliberately loads script files through importlib
        # rather than normal imports; retain the same loading contract.
        text = re.sub(r'(?m)^(\s*)script\s*=\s*Path\(__file__\).*?/\s*\(name\s*\+\s*["' + "'" + r']\.py["' + "'" + r']\)\s*$',
                      lambda m: m[1] + "from scripts import repository_script_path\n" +
                      m[1] + 'script = repository_script_path(name + ".py")', text)
    return direct_entrypoint(text, old, new)


def markdown_links(text, old, new, mapping):
    # Rebase explicit relative Markdown link destinations. Ignore URLs,
    # anchors, generated code blocks and ambiguous plain-text references.
    pattern = re.compile(r"(\]\()([^\s()<>]+)(\))")
    def change(m):
        dest = m[2]
        if ":" in dest or dest.startswith(("#", "/")):
            return m.group()
        path, sep, fragment = dest.partition("#")
        absolute = posixpath.normpath(posixpath.join(posixpath.dirname(old), path))
        if absolute not in mapping:
            return m.group()
        target = posixpath.relpath(mapping[absolute], posixpath.dirname(new) or ".")
        return m[1] + target + sep + fragment + m[3]
    return pattern.sub(change, text)


def make_candidate(rows):
    mapping = {r["old"]: r["new"] for r in rows}
    literal, split = path_rewriter(mapping), split_path_rewriter(mapping)
    output, originals, review = {}, {}, []
    categories = defaultdict(set)
    for row in rows:
        old, new = row["old"], row["new"]
        p = PurePosixPath(new)
        if p.parts[0] in PACKAGES and len(p.parts) == 3 and p.suffix == ".py":
            categories[p.parts[0]].add(p.parts[1])
        raw = safe_path(old).read_bytes()
        originals[old] = raw
        data = raw
        is_text = (Path(old).suffix.lower() in TEXT or old in
                   {"CMakeLists.txt", ".gitignore", ".env.example"})
        if is_text and not immutable(old):
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                review.append({"path": old, "line": 0, "reason": "Non-UTF-8 text preserved"})
            else:
                bom = text.startswith("\ufeff")
                body = text.removeprefix("\ufeff")
                # Normalize internally for AST offsets and configuration
                # edits, then restore the original newline convention.
                crlf = "\r\n" in body and "\n" not in body.replace("\r\n", "")
                body = body.replace("\r\n", "\n") if crlf else body
                if old.endswith(".md"):
                    body = markdown_links(body, old, new, mapping)
                body = transform(body, old, new, mapping, literal, split)
                if old.endswith(".py"):
                    ast.parse(body, filename=new)
                # Report dynamic path construction and glob patterns for
                # targeted follow-up. Static compilation alone is not proof.
                for i, line in enumerate(body.splitlines(), 1):
                    if (re.search(r"(__file__|PSScriptRoot|MyInvocation)", line)
                            or re.search(r"(?:glob|rglob|listdir|iterdir)\s*\(", line)
                            or re.search(r"(?:tests|scripts|requirements|docs)[/\\][^ ]*[*{]", line)):
                        review.append({"path": new, "line": i, "reason": "Path-anchor/glob review",
                                       "text": line.strip()[:300]})
                data = (("\ufeff" if bom else "") +
                        (body.replace("\n", "\r\n") if crlf else body)).encode("utf-8")
        output[new] = data
    for package, members in sorted(categories.items()):
        name = package + "/__init__.py"
        original = output.get(name, b'"""GeoFathom categorized modules."""\n')
        text = initializer(original.decode("utf-8-sig"), members, package)
        ast.parse(text, filename=name)
        output[name] = text.encode("utf-8")
    require(set(output) >= set(mapping.values()), "Candidate is missing files")
    for row in rows:
        if immutable(row["old"]):
            require(output[row["new"]] == originals[row["old"]],
                    "Historical evidence changed: " + row["old"])
    return output, originals, review


def verify_staged(rows, output):
    names = {x.decode("utf-8") for x in git("ls-files", "-z").split(b"\0") if x}
    expected = set(output) | {SELF, PLAN_NAME}
    require(names == expected, "Staged file inventory differs: " +
            repr(sorted(names ^ expected)[:20]))
    for name, data in output.items():
        require(safe_path(name).read_bytes() == data, "Candidate bytes differ: " + name)
    for name in names:
        parts = PurePosixPath(name).parts
        if parts[0] in {"web", ".github"} or len(parts) == 1:
            continue
        if len(parts) == 2 and parts[-1] == "__init__.py":
            continue
        require(len(parts) == 3, "Unexpected repository depth: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true",
                        help="Apply and stage the candidate locally; never commit or push")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = plan["rows"]
    verify_manifest(rows)
    output, originals, review = make_candidate(rows)
    # The runner and manifest are retained at their final locations.
    report_dir = ROOT / "build/repository-standardization"
    report_dir.mkdir(parents=True, exist_ok=True)
    changes = []
    for row in rows:
        old, new = row["old"], row["new"]
        if old != new or originals[old] != output[new]:
            changes.append({"old": old, "new": new,
                            "content_changed": originals[old] != output[new],
                            "original_sha256": hashlib.sha256(originals[old]).hexdigest(),
                            "candidate_sha256": hashlib.sha256(output[new]).hexdigest()})
    report = {"baseline": plan["baseline"], "original_files": len(rows),
              "planned_moves": sum(r["old"] != r["new"] for r in rows),
              "candidate_files": len(output) + 2,
              "rewritten_original_files": sum(x["content_changed"] for x in changes),
              "path_review_count": len(review), "changes": changes,
              "path_review": review, "applied": False,
              "qualified": False}
    report_path = report_dir / "migration-audit.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("BASELINE INVENTORY:", len(rows), "verified tracked files", flush=True)
    print("PLANNED MOVES:", report["planned_moves"], flush=True)
    print("REWRITTEN ORIGINAL FILES:", report["rewritten_original_files"], flush=True)
    print("PATH REVIEW RECORDS:", len(review), flush=True)
    print("Audit:", report_path, flush=True)
    if not args.apply:
        print("PREVIEW ONLY: no tracked files changed.")
        return
    # Complete every collision and syntax check before the first move.
    # The Git baseline retains all original tracked bytes for recovery.
    for row in rows:
        if row["old"] != row["new"]:
            src, dst = safe_path(row["old"]), safe_path(row["new"])
            dst.parent.mkdir(parents=True, exist_ok=True)
            require(not dst.exists(), "Destination appeared during migration: " + row["new"])
            src.rename(dst)
    for name, data in output.items():
        path = safe_path(name)
        if not path.exists() or path.read_bytes() != data:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    # Exact pathspecs only: local model configuration, evidence and
    # untracked diagnostic archives must not enter the index.
    paths = sorted(set(originals) | set(output))
    git("add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul",
        data=b"\0".join(x.encode("utf-8") for x in paths) + b"\0")
    verify_staged(rows, output)
    report["applied"] = True
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("LAYOUT INVENTORY: PASS")
    print("HISTORICAL EVIDENCE BYTES: PASS")
    print("PYTHON STATIC SYNTAX: PASS")
    print("CANDIDATE STAGED; NOT COMMITTED, NOT PUSHED, NOT QUALIFIED.")
    print("Review dynamic paths, run test collection, full local and CI acceptance.")


if __name__ == "__main__":
    main()
