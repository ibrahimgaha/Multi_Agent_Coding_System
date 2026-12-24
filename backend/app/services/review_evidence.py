"""Check narrowly verifiable review claims against the task workspace."""

import ast
import re
from decimal import Decimal
from pathlib import PurePosixPath

from app.schemas.execution import Finding
from app.services.workspace import WorkspaceError, normalize_repository_path


def verified_findings(
    findings: list[Finding], existing: set[str], specification: str, read_source=None
):
    strict_types = bool(
        re.search(
            r"\b(?:strict(?:ly)?\s+(?:type|integer|int|float)|(?:type|types)\s+(?:strict|exact)|"
            r"(?:must|shall|should)\s+(?:be|return|produce|have type)\s+"
            r"(?:an?\s+)?(?:ints?|integers?|floats?)\b|"
            r"(?:return|returns|require|required)\s+(?:an?\s+)?(?:ints?|integers?|floats?)\b|"
            r"isinstance\s*\(|type\s*\()",
            specification,
            re.I,
        )
    )
    result = []
    for finding in findings:
        try:
            path = normalize_repository_path(finding.path)
        except WorkspaceError:
            result.append(finding)
            continue
        description = finding.description
        name = re.escape(PurePosixPath(path).name)
        missing_claim = re.search(
            rf"(?<![\w.]){name}(?![\w.])(?:\s+referenced in the plan)?\s+"
            r"(?:is|was|has been)\s+(?:missing|absent|not (?:found|present|added|created)|"
            r"never (?:added|created))\b|"
            rf"\b(?:missing|absent)\s+file\s+[`\"']?{name}(?![\w.])",
            description.replace("`", ""),
            re.I,
        )
        if path in existing and missing_claim:
            symbol = re.search(
                r"\b([a-zA-Z_]\w*)\s+(?:function|method|class)\s+(?:is|was)\s+"
                r"(?:not (?:implemented|defined|present)|missing)\b",
                description.replace("`", ""),
                re.I,
            )
            if not symbol:
                continue
            if read_source:
                try:
                    tree = ast.parse(read_source(path))
                    names = {
                        node.name
                        for node in ast.walk(tree)
                        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    }
                    if symbol.group(1) in names:
                        continue
                except (SyntaxError, ValueError, WorkspaceError):
                    pass
        if not strict_types and finding.severity in {"low", "info"}:
            numbers = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])", description)
            equivalent = any(
                ("." in a) != ("." in b) and Decimal(a) == Decimal(b)
                for a in numbers
                for b in numbers
            )
            type_only = (
                re.search(r"\bfloat(?:s)?\b", description, re.I)
                and re.search(r"\b(?:int|integer|integers)\b", description, re.I)
                and re.search(r"\b(?:type|assertions?|mismatch|strict)\b", description, re.I)
            )
            other_defect = re.search(
                r"\b(?:zero|crash(?:es)?|incorrect|wrong|invalid|missing|raises?|fails?|"
                r"exception|overflow|rounding|precision|negative|empty|divide|division)\b",
                description,
                re.I,
            )
            if equivalent and type_only and not other_defect:
                continue
        result.append(finding)
    return result
