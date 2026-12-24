import difflib
import hashlib
import hmac
import json
import logging
import os
import re
import time
from collections.abc import Awaitable, Callable
from uuid import UUID

import httpx

from app.core.config import Settings
from app.schemas.execution import (
    EditBatch,
    FileEdit,
    FileSelection,
    Review,
    TargetedBatch,
    TestAdditions,
    TestReport,
    WorkerRequest,
    WorkerResult,
)
from app.schemas.llm import LLMRequestReport
from app.services.llm import (
    CompletionLimitReached,
    ModelProvider,
    ProviderUnavailable,
    RequestTooLarge,
    StructuredOutputRejected,
)
from app.services.review_evidence import verified_findings
from app.services.source_selection import (
    expand_selection,
    focused_source,
    new_files_only,
    rank_sources,
)
from app.services.token_budget import edit_output_cap, estimate_input_tokens, fits
from app.services.workspace import (
    EXTENSIONS,
    Workspace,
    WorkspaceError,
    checked_path,
    normalize_repository_path,
    read_text,
    validate_edit_content,
)

logger = logging.getLogger(__name__)
EDIT_RESOLUTION_ATTEMPTS = 2
PATCH_ATTEMPTS = 2
PATCH_SOURCE_THRESHOLD = 128
SELECTION_ATTEMPTS = 3
EDIT_SYSTEM_RESERVE = 512


def signature(request: WorkerRequest, settings: Settings) -> str:
    if not settings.sandbox_token or not settings.sandbox_token.get_secret_value():
        raise WorkspaceError("Execution authentication is not configured.")
    payload = json.dumps(
        request.model_dump(mode="json", exclude={"signature"}),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hmac.new(
        settings.sandbox_token.get_secret_value().encode(), b"worker-v1:" + payload, hashlib.sha256
    ).hexdigest()


def sign(request: WorkerRequest, settings: Settings) -> WorkerRequest:
    request = request.model_copy(update={"issued_at": int(time.time())})
    return request.model_copy(update={"signature": signature(request, settings)})


def authorize(request: WorkerRequest, settings: Settings):
    if (
        not settings.execution_enabled
        or abs(time.time() - request.issued_at) > 300
        or not hmac.compare_digest(request.signature, signature(request, settings))
    ):
        raise WorkspaceError("Execution request is not authorized.")


def workspace_for(task_id: UUID, settings: Settings) -> Workspace:
    return Workspace(settings.workspace_root, task_id)


def context(workspace: Workspace, paths: list[str], limit: int = 180_000) -> dict[str, str]:
    result, size = {}, 0
    for path in paths:
        content = workspace.read(path)
        if size + len(content) > limit:
            raise WorkspaceError("Source context exceeds the limit. Narrow the task scope.")
        result[path] = content
        size += len(content)
    return result


def requested_new_files(request: str, existing: list[str]) -> list[str]:
    """Find explicitly named new files without treating existing basenames as new paths."""
    if not re.search(r"\b(create|add|new)\b", request, re.I):
        return []
    suffixes = "|".join(re.escape(ext[1:]) for ext in sorted(EXTENSIONS, key=len, reverse=True))
    pattern = rf"(?<![\w./\\-])(?:[\w.-]+[/\\])*[\w.-]+\.(?:{suffixes})\b"
    existing_names = {p.casefold() for p in existing}
    basenames = {p.rsplit("/", 1)[-1].casefold() for p in existing}
    result = []
    for match in re.finditer(pattern, request, re.I):
        path = normalize_repository_path(match[0])
        if path.casefold() not in existing_names and (
            "/" in path or path.casefold() not in basenames
        ) and path not in result:
            result.append(path)
    return result


def previous_change_context(settings: Settings, data: dict, edits: list[FileEdit]) -> dict:
    """Include prior edits when they fit; always retain their paths and operations."""
    if not edits:
        return data
    prior = [{"path": e.path, "operation": e.operation} for e in edits]
    result = {**data, "previous_changes": prior}
    for index, edit in enumerate(edits):
        if edit.operation == "delete":
            continue
        candidate = [dict(item) for item in prior]
        candidate[index]["content"] = edit.content
        proposal = {**result, "previous_changes": candidate}
        estimate = estimate_input_tokens(EditBatch, "x" * EDIT_SYSTEM_RESERVE, proposal)
        if fits(settings, estimate, edit_output_cap(settings)):
            prior = candidate
            result = proposal
    return result


async def split_on_size(items, call, max_splits: int, depth: int = 0, *, split_invalid=False):
    """Retry smaller complete batches after size or opted-in JSON validation errors."""
    try:
        return [await call(items, depth)]
    except (RequestTooLarge, StructuredOutputRejected) as exc:
        if isinstance(exc, StructuredOutputRejected) and not split_invalid:
            raise
        if len(items) <= 1 or depth >= max_splits:
            if isinstance(exc, CompletionLimitReached):
                raise ProviderUnavailable(
                    f"{exc} No further safe file split is available. No edits were applied.",
                    exc.diagnostics,
                ) from None
            if isinstance(exc, StructuredOutputRejected):
                raise ProviderUnavailable(
                    "Groq repeatedly returned implementation JSON that did not match the "
                    f"{getattr(exc, 'schema_name', 'EditBatch')} schema after a format retry "
                    "and file splitting. Retry the task "
                    "or narrow its scope.",
                    exc.diagnostics,
                ) from None
            name = f" ({items[0]})" if len(items) == 1 else ""
            raise ProviderUnavailable(
                "The task cannot fit the Groq token budget" + name + ". "
                "Narrow the task or split the source file, or increase the configured budget "
                "if your Groq tier permits it.",
                exc.diagnostics,
            ) from None
        middle = len(items) // 2
        return await split_on_size(
            items[:middle], call, max_splits, depth + 1, split_invalid=split_invalid
        ) + await split_on_size(
            items[middle:], call, max_splits, depth + 1, split_invalid=split_invalid
        )


def file_diff(workspace: Workspace, paths: list[str]) -> str:
    before, after = set(workspace.files(base=True)), set(workspace.files())
    chunks = []
    for path in paths:
        old = read_text(checked_path(workspace.base, path)) if path in before else ""
        new = workspace.read(path) if path in after else ""
        chunks.extend(
            difflib.unified_diff(
                old.splitlines(keepends=True),
                new.splitlines(keepends=True),
                fromfile="a/" + path,
                tofile="b/" + path,
            )
        )
    return "".join(chunks)


def normalized_edit(edit: FileEdit) -> FileEdit:
    name = normalize_repository_path(edit.path)
    validate_edit_content(edit.content)
    return edit.model_copy(update={"path": name})


class PatchMismatch(WorkspaceError):
    pass


def materialize_patches(workspace, batch, contents):
    """Apply exact, uniquely matching patches in memory before any filesystem writes."""
    updated = {}
    for patch in batch.patches:
        path = normalize_repository_path(patch.path)
        if path not in contents or patch.before not in contents[path]:
            raise PatchMismatch("A patch does not match the supplied source.")
        original = updated.get(path, workspace.read(path))
        if original.count(patch.before) != 1 or patch.before == patch.after:
            raise PatchMismatch("A patch must match exactly once and change the source.")
        updated[path] = original.replace(patch.before, patch.after, 1)
    edits = [FileEdit(path=path, operation="modify", content=content)
             for path, content in updated.items()]
    for edit in batch.file_edits:
        if edit.operation == "modify":
            raise PatchMismatch("Use a patch for existing file modifications.")
        edits.append(normalized_edit(edit))
    return edits


def unique_variants(edits: list[FileEdit]) -> list[list[FileEdit]]:
    """Group filesystem-equivalent targets and coalesce only identical operations/content."""
    groups: dict[str, list[FileEdit]] = {}
    for raw in edits:
        edit = normalized_edit(raw)
        key = os.path.normcase(edit.path)
        group = groups.setdefault(key, [])
        if group:
            edit = edit.model_copy(update={"path": group[0].path})
        if not any((e.operation, e.content) == (edit.operation, edit.content) for e in group):
            group.append(edit)
    return list(groups.values())


async def resolve_edits(workspace, edits, provider, common, deletions, diagnostics):
    """Resolve differing full-file replacements before applying any of them."""
    resolved, usage = [], {}
    for variants in unique_variants(edits):
        first = variants[0]
        if len(variants) == 1:
            resolved.append(first)
            continue
        if len({e.operation for e in variants}) != 1 or first.operation == "delete":
            raise WorkspaceError(f"Conflicting operations for {first.path}; no edits were applied.")
        target = checked_path(workspace.work, first.path)
        original = workspace.read(first.path) if target.exists() else None
        issue = ""
        for attempt in range(EDIT_RESOLUTION_ATTEMPTS):
            try:
                batch, counts = await provider.structured(
                    EditBatch,
                    "Resolve conflicting full-file edits for one target. Return exactly one "
                    "edit for that target with the same operation. Integrate the intended "
                    "changes from every candidate into the original source. Preserve existing "
                    "code and do not choose one candidate while dropping the others. "
                    "Return complete file content and valid JSON.",
                    {**common, "target": first.path, "operation": first.operation,
                     "original_content": original,
                     "candidates": [e.model_dump(mode="json") for e in variants],
                     "allowed_deletions": deletions, "previous_issue": issue},
                    implementation=True, stage="develop.resolve", file_count=1,
                    retry_attempts=attempt, diagnostics=diagnostics,
                )
            except StructuredOutputRejected:
                issue = "The previous response failed JSON validation. Return one valid edit."
                continue
            for key, value in counts.items():
                usage[key] = usage.get(key, 0) + value
            try:
                candidates = unique_variants(batch.edits)
            except WorkspaceError:
                issue = "The previous response contained an invalid path or protected content."
                continue
            if len(candidates) != 1 or len(candidates[0]) != 1:
                issue = "The previous response did not contain exactly one unambiguous edit."
                continue
            candidate = candidates[0][0]
            if (os.path.normcase(candidate.path) != os.path.normcase(first.path)
                    or candidate.operation != first.operation):
                issue = "The previous response changed the target or operation."
                continue
            if any(candidate.content == e.content for e in variants):
                issue = "The previous response repeated one candidate. Integrate all changes."
                continue
            resolved.append(candidate.model_copy(update={"path": first.path}))
            logger.info("Resolved conflicting edit variants count=%s attempts=%s",
                        len(variants), attempt + 1)
            break
        else:
            raise ProviderUnavailable(
                f"Conflicting edits for {first.path} could not be safely reconciled after "
                f"{EDIT_RESOLUTION_ATTEMPTS} attempts. No edits were applied; narrow the task.",
                diagnostics,
            )
    return resolved, usage


async def run_worker(
    request: WorkerRequest, settings: Settings, provider: ModelProvider,
    check_running: Callable[[], Awaitable[None]] | None = None,
):
    authorize(request, settings)
    workspace = workspace_for(request.task_id, settings)
    files = workspace.files()
    diagnostics: list[LLMRequestReport] = []
    common = {
        "request": request.request,
        "plan": request.plan.model_dump(mode="json"),
        "feedback": request.feedback,
    }
    if request.operation == "develop":
        ranked, explicit, dependencies = rank_sources(workspace, files, request.request)
        candidate_limit = settings.develop_candidate_files
        if new_files_only(request.request, files):
            ranked, explicit = [], set()
        elif not ranked:
            ranked = files[:min(settings.develop_max_files, candidate_limit)]
        candidates = ranked[:candidate_limit]
        if not explicit.issubset(set(candidates)):
            raise WorkspaceError("Explicitly requested files exceed the selection limit.")

        async def select(paths, retry):
            available = {os.path.normcase(p): p for p in paths}
            usage = {}
            for attempt in range(SELECTION_ATTEMPTS):
                instruction = (
                    f"Select at most {settings.develop_max_files} relevant existing paths "
                    "from this ranked candidate list. Select only necessary files. "
                    "Choose implementation files and conventions needed for the task. "
                    "Copy each path exactly from the files list. New files are created "
                    "during implementation, never selected here."
                )
                if attempt:
                    instruction += (
                        " The previous selection contained invalid paths or too many files. "
                        "Return a corrected complete selection using only this files list."
                    )
                selected, counts = await provider.structured(
                    FileSelection, instruction, {**common, "files": paths},
                    implementation=True, stage="develop.select", file_count=len(paths),
                    retry_attempts=retry + attempt, diagnostics=diagnostics,
                )
                for key, value in counts.items():
                    usage[key] = usage.get(key, 0) + value
                try:
                    normalized = [normalize_repository_path(p) for p in selected.paths]
                    valid = (len(set(normalized)) <= settings.develop_max_files and
                             all(os.path.normcase(p) in available for p in normalized))
                except WorkspaceError:
                    valid = False
                if valid:
                    return list(dict.fromkeys(
                        available[os.path.normcase(p)] for p in normalized
                    )), usage
                logger.warning("Invalid development file selection attempt=%s", attempt + 1)
            raise WorkspaceError(
                f"Agent selected an unknown file after {SELECTION_ATTEMPTS} attempts. "
                "Narrow the task or check the repository paths. No edits were applied."
            )

        selections = (await split_on_size(candidates, select, settings.groq_context_retries)
                      if candidates else [])
        paths = list(dict.fromkeys(p for selected, _ in selections for p in selected))
        paths = expand_selection(paths, explicit, dependencies, settings.develop_max_files)
        paths.extend(p for p in request.allowed_deletions if p in files and p not in paths)
        if len(paths) > settings.develop_max_files:
            raise WorkspaceError("Required deletion context exceeds DEVELOP_MAX_FILES.")

        async def edit(batch_paths, retry, *, new_target=None, previous=None, force_targeted=False):
            contents = context(workspace, batch_paths, limit=20_000_000)
            targeted = bool(contents) and (
                force_targeted or bool(request.feedback)
                or any(len(content) >= PATCH_SOURCE_THRESHOLD for content in contents.values())
            )
            if targeted:
                supplied, issue, usage = contents, "", {}
                for attempt in range(PATCH_ATTEMPTS):
                    data = {**common, "files": batch_paths, "contents": supplied,
                            "allowed_deletions": request.allowed_deletions,
                            "previous_issue": issue}
                    data = previous_change_context(settings, data, previous or [])
                    try:
                        batch, counts = await provider.structured(
                            TargetedBatch,
                            "Implement only necessary changes. For existing files use patches "
                            "with an exact, unique before string copied from the supplied source "
                            "and its replacement. Preserve surrounding code. Use file_edits "
                            "only for complete new files or explicitly approved deletions. "
                            "Source excerpts are labeled with original line numbers. "
                            "Address the supplied failure feedback. List implementation tasks.",
                            data, implementation=True, stage="develop.edit",
                            file_count=len(batch_paths),
                            retry_attempts=retry + attempt, diagnostics=diagnostics,
                        )
                    except StructuredOutputRejected as exc:
                        exc.schema_name = "TargetedBatch"
                        raise
                    except CompletionLimitReached:
                        if supplied != contents or attempt == PATCH_ATTEMPTS - 1:
                            raise
                        try:
                            focused = {
                                p: focused_source(c, request.request + " " + request.feedback,
                                                  max(256, len(c) // 2))
                                for p, c in contents.items()
                            }
                        except WorkspaceError:
                            raise CompletionLimitReached(
                                "The edit exceeded the completion allowance and its source "
                                "cannot be safely narrowed. Split the requested change.",
                                diagnostics,
                            ) from None
                        if sum(map(len, focused.values())) >= sum(map(len, contents.values())):
                            raise
                        supplied = focused
                        issue = "Return only targeted patches for the labeled source statements."
                        continue
                    except RequestTooLarge:
                        if supplied != contents or attempt == PATCH_ATTEMPTS - 1:
                            raise
                        cap = max(256, int(settings.groq_token_budget *
                                           settings.groq_budget_utilization / 2))
                        supplied = {p: focused_source(c, request.request + " " + request.feedback,
                                                      max(256, cap // len(contents)))
                                    for p, c in contents.items()}
                        if supplied == contents:
                            raise
                        issue = "Context was reduced to relevant complete source statements."
                        continue
                    try:
                        edits = materialize_patches(workspace, batch, supplied)
                    except PatchMismatch as exc:
                        issue = str(exc)
                        continue
                    for key, value in counts.items():
                        usage[key] = usage.get(key, 0) + value
                    batch = EditBatch(edits=edits, summary=batch.summary,
                                      implementation_tasks=batch.implementation_tasks)
                    break
                else:
                    raise WorkspaceError("Targeted edits could not be matched safely after "
                                         "bounded retries. No edits were applied.")
            else:
                data = {**common, "files": [new_target] if new_target else batch_paths,
                        "related_paths": paths, "contents": contents,
                        "allowed_deletions": request.allowed_deletions}
                data = previous_change_context(settings, data, previous or [])
                try:
                    batch, usage = await provider.structured(
                        EditBatch,
                        "Implement the assigned file only. Return only necessary edits. "
                        "Create at most one new file, using the assigned path when present. "
                        "Modify or delete only the supplied file. Deletions require explicit "
                        "permission. Preserve earlier changes shown in previous_changes.",
                        data, implementation=True, stage="develop.edit",
                        file_count=len(batch_paths) or int(bool(new_target)),
                        retry_attempts=retry, diagnostics=diagnostics,
                    )
                except CompletionLimitReached:
                    if not contents:
                        raise
                    # A patch has a smaller output than a complete replacement.
                    return await edit(batch_paths, retry + 1, previous=previous,
                                      force_targeted=True)
            available = {os.path.normcase(p): p for p in batch_paths}
            normalized = []
            for raw in batch.edits:
                item = normalized_edit(raw)
                key = os.path.normcase(item.path)
                if item.operation == "create":
                    if new_target and item.path != new_target:
                        raise WorkspaceError("Agent created a file outside its assigned target.")
                    if not new_target and new_targets:
                        raise WorkspaceError("Agent created a file outside its assigned target.")
                    if checked_path(workspace.work, item.path).exists():
                        raise WorkspaceError("Agent attempted to create an existing file.")
                elif key not in available:
                    raise WorkspaceError("Agent attempted to edit a file outside its source batch.")
                else:
                    item = item.model_copy(update={"path": available[key]})
                normalized.append(item)
            if new_target and (len(normalized) != 1 or normalized[0].operation != "create"):
                raise WorkspaceError(f"Agent did not create the assigned file {new_target}.")
            if sum(e.operation == "create" for e in normalized) > 1:
                raise WorkspaceError("Agent created multiple files in one edit operation.")
            return batch.model_copy(update={"edits": normalized}), usage

        new_targets = requested_new_files(request.request, files)
        if (not new_targets and re.search(r"\b(create|add|new)\b", request.request, re.I)
                and not re.search(r"\.[a-zA-Z0-9]{1,8}\b", request.request)):
            proposed, counts = await provider.structured(
                FileSelection,
                "Identify the new files required by the approved task. Return only new "
                "repository-relative paths, excluding existing files. Return an empty list "
                "if no new files are needed. Do not generate file contents.",
                {**common, "existing_targets": paths, "candidate_paths": candidates},
                implementation=True, stage="develop.targets", file_count=0,
                diagnostics=diagnostics,
            )
            for key, value in counts.items():
                # Include planning usage with the other selection calls.
                if selections:
                    selections[0][1][key] = selections[0][1].get(key, 0) + value
            if not selections:
                selections.append(([], counts))
            for raw in proposed.paths:
                path = normalize_repository_path(raw)
                if checked_path(workspace.work, path).exists():
                    raise WorkspaceError("Proposed new file already exists.")
                if path not in new_targets:
                    new_targets.append(path)
        if len(new_targets) + len(paths) > settings.develop_max_files:
            raise WorkspaceError("Requested files exceed DEVELOP_MAX_FILES.")
        batches, previous = [], []
        jobs = [(p, None) for p in paths] + [(None, p) for p in new_targets]
        if not jobs:
            jobs = [(None, None)]
        for existing_path, new_target in jobs:
            if check_running:
                await check_running()

            async def run_edit(batch_paths, retry, target=new_target):
                return await edit(batch_paths, retry, new_target=target, previous=previous)

            # A one-file operation cannot be split further. Never resend an unchanged
            # oversized request, and do not write partial results to the workspace.
            result = await split_on_size(
                [existing_path] if existing_path else [new_target or "<new file>"],
                lambda items, retry, path=existing_path, call=run_edit: call(
                    items if path else [], retry
                ),
                settings.groq_context_retries, split_invalid=True,
            )
            batches.extend(result)
            previous.extend(result[0][0].edits)
        edits, resolution_usage = await resolve_edits(
            workspace, [edit for batch, _ in batches for edit in batch.edits], provider,
            common, request.allowed_deletions, diagnostics,
        )
        edits = [edit for edit in edits if edit.operation != "modify"
                 or workspace.read(edit.path) != edit.content]
        if check_running:
            await check_running()
        changed = workspace.apply(edits, request.allowed_deletions)
        usage = resolution_usage.copy()
        for _, counts in selections + batches:
            for key, value in counts.items():
                usage[key] = usage.get(key, 0) + value
        return WorkerResult(
            operation="develop",
            task_id=request.task_id,
            summary="; ".join(batch.summary for batch, _ in batches)[:2000],
            changed_files=changed,
            implementation_tasks=list(
                dict.fromkeys(task for batch, _ in batches for task in batch.implementation_tasks)
            ),
            token_usage=usage,
            llm_requests=diagnostics,
        )
    changed, _ = workspace.changes()
    if request.operation == "test":

        async def generate(paths, retry):
            stems = {p.rsplit("/", 1)[-1].rsplit(".", 1)[0] for p in paths}
            tests = [
                p
                for p in files
                if p.rsplit("/", 1)[-1].startswith("test_")
                and any(stem in p.rsplit("/", 1)[-1] for stem in stems)
            ]
            return await provider.structured(
                TestAdditions,
                "Inspect this batch of changes and related existing tests. Supply additional "
                "pytest modules only when coverage is missing. Return an empty tests list "
                "if existing tests suffice. Each name is a short lowercase identifier "
                "and each content is a complete Python test module.",
                {
                    **common,
                    "files": paths,
                    "diff": file_diff(workspace, paths),
                    "existing_tests": context(workspace, tests, limit=20_000_000),
                },
                implementation=True,
                stage="test.generate",
                file_count=len(paths) + len(tests),
                retry_attempts=retry,
                diagnostics=diagnostics,
            )

        batches = await split_on_size(changed, generate, settings.groq_context_retries)
        edits = []
        usage = {}
        for batch, counts in batches:
            for key, value in counts.items():
                usage[key] = usage.get(key, 0) + value
            for test in batch.tests:
                path = f"test_generated_{test.name}.py"
                if path in files or any(e.path == path for e in edits):
                    continue
                edits.append(FileEdit(path=path, operation="create", content=test.content))
        if check_running:
            await check_running()
        edited = workspace.apply(edits, [], tests_only=True)
        return WorkerResult(
            operation="test",
            task_id=request.task_id,
            summary="; ".join(batch.summary for batch, _ in batches)[:2000],
            changed_files=edited,
            test=await run_pytest(workspace, settings),
            token_usage=usage,
            llm_requests=diagnostics,
        )

    review_digest = workspace.digest()
    current_files = set(workspace.files())
    evidence = {path: path in current_files for path in changed}

    async def review_batch(paths, retry):
        return await provider.structured(
            Review,
            "Independently review this batch of changes against the approved plan. "
            "The workspace inventory and current contents are authoritative. Do not claim "
            "a file is missing when it exists. Check the actual diff and source before "
            "reporting a defect. Numerically equal integers and floats are equivalent unless "
            "the specification explicitly requires strict types. Report only evidenced "
            "specification violations or real security and correctness defects. Mark blocking "
            "defects critical and cite paths.",
            {
                **common,
                "changed_files": paths,
                "workspace_file_exists": evidence,
                "diff": file_diff(workspace, paths),
                "current_contents": context(
                    workspace, [p for p in paths if p in current_files], limit=20_000_000
                ),
            },
            implementation=True,
            stage="review",
            file_count=len(paths),
            retry_attempts=retry,
            diagnostics=diagnostics,
        )

    batches = await split_on_size(changed, review_batch, settings.groq_context_retries)
    if workspace.digest() != review_digest:
        raise WorkspaceError("Workspace changed during review. Review the latest files again.")
    proposed = [finding for review, _ in batches for finding in review.findings]
    findings = verified_findings(
        proposed, current_files,
        request.request + " " + request.plan.model_dump_json(),
        workspace.read,
    )
    if len(findings) > 50:
        raise WorkspaceError("Review exceeds the finding limit. Split the task.")
    summary = (f"Review completed with {len(findings)} remaining findings."
               if len(findings) != len(proposed)
               else "; ".join(r.summary for r, _ in batches)[:3000])
    review = Review(findings=findings, summary=summary)
    usage = {}
    for _, counts in batches:
        for key, value in counts.items():
            usage[key] = usage.get(key, 0) + value
    return WorkerResult(
        operation="review",
        task_id=request.task_id,
        summary=review.summary,
        review=review,
        token_usage=usage,
        llm_requests=diagnostics,
    )


def related_test_paths(files: list[str], changed: list[str]) -> list[str] | None:
    """Run changed tests and existing tests named for changed source modules."""
    def is_test(path):
        name = path.rsplit("/", 1)[-1]
        return name.endswith(".py") and (name.startswith("test_") or name.endswith("_test.py"))

    stems = {p.rsplit("/", 1)[-1][:-3] for p in changed
             if p.endswith(".py") and not is_test(p)}
    related = [p for p in files if is_test(p) and (
        p in changed or p.rsplit("/", 1)[-1][5:-3] in stems
        or p.rsplit("/", 1)[-1][:-8] in stems
    )]
    return sorted(related) or None


async def run_pytest(workspace: Workspace, settings: Settings) -> TestReport:
    if not settings.sandbox_token:
        raise WorkspaceError("Sandbox authentication is not configured.")
    files = context(workspace, workspace.files(), limit=20_000_000)
    test_paths = related_test_paths(list(files), workspace.changes()[0])
    try:
        async with httpx.AsyncClient(
            timeout=settings.sandbox_timeout_seconds + 45, trust_env=False
        ) as client:
            response = await client.post(
                settings.sandbox_url.rstrip("/") + "/pytest",
                headers={"X-Sandbox-Token": settings.sandbox_token.get_secret_value()},
                json={"files": files, "task_id": str(workspace.task_id), "test_paths": test_paths},
            )
            response.raise_for_status()
            return TestReport.model_validate(response.json())
    except (httpx.HTTPError, ValueError):
        raise WorkspaceError("Sandbox pytest service failed or timed out.") from None
