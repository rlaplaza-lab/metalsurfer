"""Docs drift guards beyond config.rst field tables.

Covers: ``[docs]`` extras vs ``docs/requirements.txt``, public ``__all__``
symbols vs API autodoc pages, YAML campaign root keys vs the guide, and
v0.10.0 renamed APIs that must not reappear in user-facing text.
"""

from __future__ import annotations

import ast
import inspect
import re
import textwrap
import tomllib
from pathlib import Path

import pytest

import metalsurfer
from metalsurfer import campaign_schema, surface_prep
from metalsurfer._numeric_defaults import DEFAULT_BO_ACQUISITION

from .conftest import STALE_CONFIG_KEYS

_ROOT = Path(__file__).resolve().parents[1]
_API_DIR = _ROOT / "docs" / "api"
_YAML_GUIDE = _ROOT / "docs" / "guides" / "yaml_campaigns.rst"
_DOCS_REQS = _ROOT / "docs" / "requirements.txt"
_PYPROJECT = _ROOT / "pyproject.toml"

_AUTODOC_TARGET = re.compile(
    r"^\.\. auto(?:function|class|exception|data|attribute|method|module)"
    r"::\s+(\S+)",
    re.MULTILINE,
)
_PY_CLASS = re.compile(r"^\.\. py:class::\s+(\S+)", re.MULTILINE)


def _api_rst_text() -> str:
    parts = [p.read_text(encoding="utf-8") for p in sorted(_API_DIR.glob("*.rst"))]
    return "\n".join(parts)


def _documented_api_symbol_names() -> set[str]:
    """Leaf names targeted by autodoc / hand-written py:class in docs/api/."""
    text = _api_rst_text()
    names: set[str] = set()
    for match in _AUTODOC_TARGET.finditer(text):
        names.add(match.group(1).rsplit(".", 1)[-1])
    for match in _PY_CLASS.finditer(text):
        names.add(match.group(1).rsplit(".", 1)[-1])
    return names


def _docs_extra_requirements() -> list[str]:
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    return list(data["project"]["optional-dependencies"]["docs"])


def _requirements_txt_lines() -> list[str]:
    lines: list[str] = []
    for raw in _DOCS_REQS.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


def _documented_yaml_root_keys() -> set[str]:
    text = _YAML_GUIDE.read_text(encoding="utf-8")
    start = text.index("Top-level keys:")
    # Simple table: top rule, header, mid rule, rows, bottom rule.
    after = text[start:]
    seps = list(re.finditer(r"^={10,} .*$", after, re.MULTILINE))
    assert len(seps) >= 3, (
        "expected top-level keys table separators in yaml_campaigns.rst"
    )
    body = after[seps[1].end() : seps[2].start()]
    keys: set[str] = set()
    for line in body.splitlines():
        match = re.match(r"^``([a-z_]+)``\s+", line.strip())
        if match:
            keys.add(match.group(1))
    return keys


def test_docs_requirements_match_pyproject_extra():
    """RTD requirements file must stay in lockstep with the [docs] extra."""
    from_extra = _docs_extra_requirements()
    from_file = _requirements_txt_lines()
    assert from_file == from_extra, (
        "docs/requirements.txt must match pyproject.toml [project.optional-dependencies].docs "
        f"exactly.\nrequirements.txt: {from_file}\npyproject: {from_extra}"
    )


def test_public_all_symbols_have_api_docs():
    """Every public export (except ``__version__``) must have an API autodoc target."""
    documented = _documented_api_symbol_names()
    missing = [
        name
        for name in metalsurfer.__all__
        if name != "__version__" and name not in documented
    ]
    assert not missing, (
        f"Public metalsurfer.__all__ symbols missing from docs/api/: {missing}"
    )


def test_yaml_campaign_root_keys_match_schema():
    """Guide top-level YAML keys must match campaign_schema._ROOT_KEYS."""
    documented = _documented_yaml_root_keys()
    schema_keys = set(campaign_schema._ROOT_KEYS)
    assert documented == schema_keys, (
        f"YAML guide keys {sorted(documented)} != schema {sorted(schema_keys)}"
    )


def test_package_version_matches_pyproject():
    """pyproject.toml version metadata and metalsurfer.__version__ must stay in sync."""
    data = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))
    project = data["project"]
    if "version" in project:
        assert metalsurfer.__version__ == project["version"]
        return
    assert "version" in project.get("dynamic", [])
    attr = data["tool"]["setuptools"]["dynamic"]["version"]["attr"]
    assert attr == "metalsurfer._version.__version__"
    assert isinstance(metalsurfer.__version__, str) and metalsurfer.__version__


def test_docs_do_not_revive_slabcontainer_or_config_material_type():
    """Live docs must use Substrate; material_type is not an AdsorptionConfig field."""
    stale_paths: list[str] = []
    paths = list((_ROOT / "docs").rglob("*.rst"))
    paths.extend(_ROOT / name for name in ("README.md", "CORE_SYSTEM_EXPLANATION.md"))
    config_mt = re.compile(
        r"required on\s+(?:``|`)?AdsorptionConfig|AdsorptionConfig\.material_type"
        r"|AdsorptionConfig\(material_type"
    )
    for path in sorted(paths, key=lambda p: p.as_posix()):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(_ROOT).as_posix()
        if "SlabContainer" in text or "coerce_slab_container" in text:
            stale_paths.append(f"{rel}: SlabContainer/coerce_slab_container")
        if config_mt.search(text):
            stale_paths.append(f"{rel}: material_type on AdsorptionConfig")
    assert not stale_paths, "Stale material_type / SlabContainer docs:\n" + "\n".join(
        stale_paths
    )


# ---------------------------------------------------------------------------
# v0.10.0 renamed-API guards
# ---------------------------------------------------------------------------

_RUNNER_CALL = re.compile(
    r"run_(?:adsorption_bo|adsorption|saturation_bo|saturation)\s*\("
)


def _drift_scan_paths() -> list[Path]:
    """User-facing source and docs scanned for revived renamed APIs."""
    paths = [p for p in (_ROOT / "docs").rglob("*.rst") if "_build" not in p.parts]
    paths.extend(_ROOT / name for name in ("README.md", "CORE_SYSTEM_EXPLANATION.md"))
    paths.extend((_ROOT / "examples").glob("*.py"))
    paths.extend((_ROOT / "examples").glob("*.yaml"))
    paths.extend((_ROOT / "scripts").rglob("*.py"))
    for suffix in ("*.yaml", "*.yml"):
        paths.extend((_ROOT / "scripts").rglob(suffix))
    return [p for p in paths if "__pycache__" not in p.parts]


def _runner_call_spans(text: str) -> list[str]:
    """Return the argument text of each ``run_*`` call (paren-balanced)."""
    spans: list[str] = []
    for match in _RUNNER_CALL.finditer(text):
        depth = 1
        start = match.end()
        i = start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        spans.append(text[start : i - 1])
    return spans


def test_docs_do_not_revive_v010_renamed_apis():
    """Docs, examples, and scripts must use the post-0.10.0 API names."""
    stale: list[str] = []
    runner_slab = re.compile(r"(?<![\w.])slab\s*=")
    for path in _drift_scan_paths():
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(_ROOT).as_posix()
        for key in STALE_CONFIG_KEYS:
            if key in text:
                stale.append(f"{rel}: {key}")
        for span in _runner_call_spans(text):
            if runner_slab.search(span):
                stale.append(f"{rel}: run_* called with slab=")
    assert not stale, "Revived 0.10.0 renamed APIs:\n" + "\n".join(sorted(set(stale)))


# ---------------------------------------------------------------------------
# current-API guards for acquisition defaults and guide snippets
# ---------------------------------------------------------------------------

_STALE_BO_ACQUISITION = re.compile(r"(?i)\bPI acquisition\b|\bdefault\s+(?:``)?PI\b")


def test_docs_do_not_describe_pi_as_default_acquisition():
    """Guide prose must follow the configured default BO acquisition."""
    if DEFAULT_BO_ACQUISITION == "pi":
        pytest.skip("PI is the configured default BO acquisition")
    stale: list[str] = []
    for path in _drift_scan_paths():
        rel = path.relative_to(_ROOT).as_posix()
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _STALE_BO_ACQUISITION.search(line):
                stale.append(f"{rel}:{lineno}: {line.strip()}")
    assert not stale, "Docs describe PI as the default acquisition:\n" + "\n".join(
        stale
    )


_CODE_BLOCK = re.compile(
    r"^\.\. code-block:: python[^\n]*\n((?:[ \t]*\n|[ ]{3,}[^\n]*\n)*)",
    re.MULTILINE,
)


def _public_required_kwonly_args() -> dict[str, tuple[str, ...]]:
    required: dict[str, tuple[str, ...]] = {}
    for mod in (metalsurfer, surface_prep):
        for name in mod.__all__:
            obj = getattr(mod, name)
            if not callable(obj):
                continue
            try:
                sig = inspect.signature(obj)
            except (TypeError, ValueError):
                continue
            kw_only = tuple(
                param.name
                for param in sig.parameters.values()
                if param.kind is inspect.Parameter.KEYWORD_ONLY
                and param.default is inspect.Parameter.empty
            )
            if kw_only:
                required[name] = kw_only
    return required


_REQUIRED_HELPER_KWARGS = _public_required_kwonly_args()


def _guide_code_blocks() -> list[tuple[str, int, ast.Module]]:
    blocks: list[tuple[str, int, ast.Module]] = []
    for path in sorted((_ROOT / "docs").rglob("*.rst")):
        if "_build" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(_ROOT).as_posix()
        for match in _CODE_BLOCK.finditer(text):
            lineno = text.count("\n", 0, match.start()) + 2
            source = textwrap.dedent(match.group(1))
            try:
                tree = ast.parse(source)
            except SyntaxError as exc:
                raise AssertionError(
                    f"Invalid Python syntax in {rel}:{lineno}: {exc}"
                ) from exc
            blocks.append((rel, lineno, tree))
    return blocks


def test_guide_code_blocks_pass_required_helper_kwargs():
    """Guide snippets must pass required keyword-only prep helper arguments."""
    stale: list[str] = []
    for rel, start, tree in _guide_code_blocks():
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue
            required = _REQUIRED_HELPER_KWARGS.get(node.func.id)
            if not required:
                continue
            passed = {kw.arg for kw in node.keywords}
            if None in passed or any(isinstance(arg, ast.Starred) for arg in node.args):
                continue
            missing = [name for name in required if name not in passed]
            if missing:
                stale.append(
                    f"{rel}:{start + node.lineno - 1}: {node.func.id}() "
                    f"missing {', '.join(missing)}"
                )
    assert not stale, "Stale helper calls in docs code blocks:\n" + "\n".join(stale)


# ---------------------------------------------------------------------------
# docs/api/config.rst field & default parity
# ---------------------------------------------------------------------------

_CONFIG_RST = _ROOT / "docs" / "api" / "config.rst"
_EXPECTED_TABLE_HEADER = ("Field", "Type", "Default", "Description")


def _config_table_rows() -> list[tuple[str, str, str, str]]:
    """Parse all non-header 4-column ``.. list-table::`` rows in config.rst."""
    lines = _CONFIG_RST.read_text(encoding="utf-8").splitlines()
    all_rows: list[tuple[str, str, str, str]] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() != ".. list-table::":
            i += 1
            continue
        i += 1
        table_rows: list[list[list[str]]] = []
        row_indent: int | None = None
        current_row: list[list[str]] | None = None
        while i < len(lines):
            raw = lines[i]
            stripped = raw.strip()
            if not stripped:
                i += 1
                continue
            indent = len(raw) - len(raw.lstrip(" "))
            if indent == 0:
                break
            if row_indent is None:
                if stripped.startswith(":"):
                    i += 1
                    continue
                assert stripped.startswith("* -"), (
                    f"Unexpected list-table line {i + 1}: {raw!r}"
                )
                row_indent = indent
            if indent == row_indent and stripped.startswith("* -"):
                if current_row is not None:
                    table_rows.append(current_row)
                first_cell = stripped[3:].strip()
                current_row = [[first_cell] if first_cell else []]
            elif (
                current_row is not None
                and indent == row_indent + 2
                and (stripped == "-" or stripped.startswith("- "))
            ):
                cell_text = stripped[1:].strip()
                current_row.append([cell_text] if cell_text else [])
            elif current_row is not None and indent > row_indent + 2:
                current_row[-1].append(stripped)
            else:
                raise AssertionError(
                    f"Malformed list-table row at config.rst:{i + 1}: {raw!r}"
                )
            i += 1
        if current_row is not None:
            table_rows.append(current_row)
        assert table_rows, "Empty list-table in docs/api/config.rst"
        parsed = [tuple(" ".join(parts).strip() for parts in row) for row in table_rows]
        for row_tuple in parsed:
            assert len(row_tuple) == 4, (
                f"Expected 4 columns in config.rst list-table row, got {row_tuple!r}"
            )
        assert parsed[0] == _EXPECTED_TABLE_HEADER, (
            f"Unexpected config.rst table header: {parsed[0]!r}"
        )
        all_rows.extend(parsed[1:])  # type: ignore[arg-type]
    return all_rows


def _documented_field_rows() -> dict[str, tuple[str, str, str]]:
    """Map each documented field name to ``(type_cell, default_cell, desc_cell)``."""
    rows: dict[str, tuple[str, str, str]] = {}
    for field_cell, type_cell, default_cell, desc_cell in _config_table_rows():
        match = re.fullmatch(r"``([^`]+)``", field_cell)
        assert match is not None, (
            f"Each config.rst Field cell must contain exactly one backticked "
            f"field name, got {field_cell!r}"
        )
        name = match.group(1)
        assert name not in rows, f"Duplicate documented field in config.rst: {name}"
        rows[name] = (type_cell, default_cell, desc_cell)
    return rows


def _documented_field_names() -> set[str]:
    return set(_documented_field_rows())


def test_all_config_fields_documented():
    from dataclasses import fields

    from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig

    documented = _documented_field_names()
    ads_missing = {f.name for f in fields(AdsorptionConfig)} - documented
    assert not ads_missing, (
        f"Undocumented AdsorptionConfig fields: {sorted(ads_missing)}"
    )
    bo_missing = {f"bo.{f.name}" for f in fields(BOConfig)} - documented
    assert not bo_missing, f"Undocumented BOConfig fields: {sorted(bo_missing)}"
    transfer_missing = {
        f"bo.transfer.{f.name}" for f in fields(BOTransferConfig)
    } - documented
    assert not transfer_missing, (
        f"Undocumented BOTransferConfig fields: {sorted(transfer_missing)}"
    )


def test_no_stale_documented_fields():
    """Docs must not list fields that no longer exist on the dataclasses."""
    from dataclasses import fields

    from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig

    documented = _documented_field_names()
    known = (
        {f.name for f in fields(AdsorptionConfig)}
        | {f"bo.{f.name}" for f in fields(BOConfig)}
        | {f"bo.transfer.{f.name}" for f in fields(BOTransferConfig)}
    )
    ident = re.compile(r"^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*$")
    stale = {n for n in documented if ident.match(n)} - known
    assert not stale, f"Stale documented fields: {sorted(stale)}"


def test_documented_defaults_match_simple_scalars():
    """Every simple scalar Default cell in docs/api/config.rst must match code."""
    import math
    from dataclasses import MISSING, fields

    from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig

    rows = _documented_field_rows()
    configs_by_name: dict[str, object] = {f.name: f for f in fields(AdsorptionConfig)}
    configs_by_name.update({f"bo.{f.name}": f for f in fields(BOConfig)})
    configs_by_name.update(
        {f"bo.transfer.{f.name}": f for f in fields(BOTransferConfig)}
    )
    bad: list[tuple[str, object, str]] = []
    checked = 0
    for name, (_type_cell, default_cell, _desc_cell) in rows.items():
        field = configs_by_name.get(name)
        if field is None or field.default is MISSING:
            continue
        val = field.default
        if not (val is None or isinstance(val, (bool, int, float, str, tuple))):
            continue
        tick_vals = re.findall(r"``([^`]+)``", default_cell)
        if len(tick_vals) != 1:
            bad.append((name, val, default_cell))
            continue
        doc_val = tick_vals[0]
        if val is None:
            ok = doc_val == "None"
        elif isinstance(val, (bool, int)):
            ok = doc_val == str(val)
        elif isinstance(val, float):
            try:
                ok = doc_val in {str(val), repr(val)} or math.isclose(
                    float(doc_val), val, rel_tol=1e-12, abs_tol=0.0
                )
            except ValueError:
                ok = False
        elif isinstance(val, str):
            ok = doc_val in {str(val), repr(val)} or doc_val.strip("\"'") == val
        elif isinstance(val, tuple):
            ok = doc_val.replace(" ", "") == repr(val).replace(" ", "")
        else:
            continue
        checked += 1
        if not ok:
            bad.append((name, val, default_cell))
    assert checked >= 100, (
        f"Expected >= 100 documented scalar defaults, checked {checked}"
    )
    assert not bad, f"Documented defaults disagree with code: {bad[:10]}"


def test_connectivity_multiplier_documentation_matches_code():
    """Catch list-vs-scalar doc drift in the config.rst field table."""
    from dataclasses import fields

    from metalsurfer.config import AdsorptionConfig

    field = next(
        f for f in fields(AdsorptionConfig) if f.name == "connectivity_multiplier"
    )
    rows = _documented_field_rows()
    assert "connectivity_multiplier" in rows, (
        "connectivity_multiplier row missing from config.rst"
    )
    type_cell, default_cell, _desc_cell = rows["connectivity_multiplier"]
    assert "float" in type_cell, type_cell
    assert "list" not in type_cell.lower(), type_cell
    assert str(field.default) in default_cell, default_cell
