"""Local source ranking and dependency expansion for bounded development requests."""

import ast
import re
from collections import defaultdict
from pathlib import PurePosixPath

from app.services.workspace import Workspace, WorkspaceError

STOP = set("a an and are as at be by can change code create do file files for from in into is "
           "it new of on or project provide python should the this to use with write test tests "
           "implement implementation function functions module modules update existing "
           "task".split())


def words(text: str) -> set[str]:
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP}


def new_files_only(request: str, paths: list[str]) -> bool:
    named = re.findall(r"[\w./-]+\.py\b", request, re.I)
    if not named or not re.search(r"\b(create|add|new)\b", request, re.I):
        return False
    names = {PurePosixPath(p).name.lower() for p in paths}
    if any(PurePosixPath(p).name.lower() in names for p in named):
        return False
    target_words = set().union(*(words(PurePosixPath(p).stem) for p in named))
    return bool(target_words) and not any(
        target_words & words(PurePosixPath(p).stem) for p in paths
    )


def source_index(workspace: Workspace, paths: list[str]):
    modules = defaultdict(set)
    for path in paths:
        if path.endswith(".py"):
            parts = list(PurePosixPath(path).with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            for i in range(len(parts)):
                modules[".".join(parts[i:])].add(path)
    symbols, dependencies = {}, defaultdict(set)
    for path in paths:
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(workspace.read(path))
        except (SyntaxError, WorkspaceError, ValueError):
            continue
        symbols[path] = words(" ".join(
            node.name for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ))
        package = list(PurePosixPath(path).parent.parts)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[:len(package) - node.level + 1] if node.level else []
                base = ".".join([*prefix, *([node.module] if node.module else [])])
                names = [base, *(f"{base}.{alias.name}" if base else alias.name
                                 for alias in node.names)]
            for name in names:
                matches = modules.get(name, set())
                if len(matches) == 1:
                    dependencies[path].update(matches - {path})
    return symbols, dependencies


def rank_sources(workspace: Workspace, paths: list[str], request: str):
    # Snapshot files already exclude caches and most generated artifacts. Also ignore
    # packaging metadata and generated source files during selection.
    paths = [p for p in paths if not any(
        part.endswith((".egg-info", ".dist-info")) or part in {"generated", "__generated__"}
        for part in PurePosixPath(p).parts
    )]
    symbols, dependencies = source_index(workspace, paths)
    intent = words(request)
    explicit, scores = set(), {}
    for path in paths:
        name = PurePosixPath(path).name
        stem = PurePosixPath(path).stem
        if re.search(r"(?<![\w./-])(?:" + re.escape(path) + "|" + re.escape(name)
                     + r")(?![\w./-])", request, re.I):
            explicit.add(path)
        scores[path] = (8 * len(intent & words(stem)) + 2 * len(intent & words(path))
                        + 3 * len(intent & symbols.get(path, set())))
    for path in explicit:
        scores[path] += 100
    # Local imports and tests that import a relevant module receive a small boost.
    strong = {p for p, score in scores.items() if score >= 8}
    for path, deps in dependencies.items():
        if path in strong or deps & strong:
            for dep in deps:
                scores[dep] += 2
            if deps & strong:
                scores[path] += 2
    ranked = sorted((p for p in paths if scores[p] > 0), key=lambda p: (-scores[p], p))
    return ranked, explicit, dependencies


def expand_selection(selected, explicit, dependencies, maximum):
    # Include direct local imports of selected implementation files and explicitly
    # named files. Fail if the required context cannot fit the configured file cap.
    result = list(dict.fromkeys([*selected, *sorted(explicit)]))
    for path in list(result):
        result.extend(p for p in sorted(dependencies.get(path, ())) if p not in result)
    if len(result) > maximum:
        raise WorkspaceError(
            "Required development context exceeds the file limit. Narrow the task or "
            "increase DEVELOP_MAX_FILES."
        )
    return result


def focused_source(content: str, intent: str, max_chars: int) -> str:
    """Select complete Python statements relevant to a task without cutting source lines."""
    if len(content) <= max_chars:
        return content
    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError):
        raise WorkspaceError("Cannot safely select context from invalid Python source.") from None
    lines = content.splitlines(keepends=True)
    wanted = words(intent)
    candidates = []
    for node in tree.body:
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))]) - 1
        end = node.end_lineno
        text = "".join(lines[start:end])
        name = getattr(node, "name", "")
        score = 4 * len(wanted & words(name)) + len(wanted & words(text))
        if score:
            candidates.append((score, start, end, text))
    chosen, size = [], 0
    best = max(candidates, key=lambda item: (item[0], -item[1]), default=None)
    if best and len(best[3]) > max_chars:
        raise WorkspaceError("The most relevant source block exceeds the budget. Split the file.")
    for _, start, end, text in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if size + len(text) <= max_chars:
            chosen.append((start, end, text))
            size += len(text)
    if not chosen:
        raise WorkspaceError("Relevant source cannot fit the token budget. Split the source file.")
    return "\n".join(
        f"# Source lines {start + 1}-{end}\n{text}" for start, end, text in sorted(chosen)
    )
