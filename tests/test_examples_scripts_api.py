"""Fail when shipped examples or scripts drift from the current API."""

from __future__ import annotations

import ast
import importlib
import inspect
from pathlib import Path
from typing import Any

from metalsurfer.campaign_schema import load_campaign_yaml
from metalsurfer.config import AdsorptionConfig, BOConfig, BOTransferConfig

_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIRS = (
    _ROOT / "examples",
    _ROOT / "scripts",
    _ROOT / ".github" / "scripts",
)
_YAML_DIRS = (_ROOT / "examples", _ROOT / "scripts")
_CONFIG_CTORS: dict[str, Any] = {
    "AdsorptionConfig": AdsorptionConfig,
    "BOConfig": BOConfig,
    "BOTransferConfig": BOTransferConfig,
}
_KEYWORD_KINDS = frozenset(
    {
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    }
)
_CALLABLE_CACHE: dict[tuple[str, str], Any] = {}


def _resolve_metalsurfer_callable(module_name: str, attr_name: str) -> Any:
    key = (module_name, attr_name)
    if key in _CALLABLE_CACHE:
        return _CALLABLE_CACHE[key]
    try:
        mod = importlib.import_module(module_name)
        obj = getattr(mod, attr_name, None)
    except Exception:
        obj = None
    resolved = obj if callable(obj) else None
    _CALLABLE_CACHE[key] = resolved
    return resolved


class _Scope:
    def __init__(self, tree: ast.Module) -> None:
        self.symbols: dict[str, tuple[str, Any]] = {}
        self.modules: dict[str, str] = {}
        self.local_defs = {
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for node in ast.walk(tree):
            self._bind(node)

    def _bind(self, node: ast.AST) -> None:
        if isinstance(node, ast.ImportFrom):
            self._bind_from(node)
            return
        if isinstance(node, ast.Import):
            self._bind_import(node)

    def _bind_from(self, node: ast.ImportFrom) -> None:
        if (
            node.level != 0
            or node.module is None
            or not _is_metalsurfer_module(node.module)
        ):
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            fn = _resolve_metalsurfer_callable(node.module, alias.name)
            if fn is not None:
                self.symbols[alias.asname or alias.name] = (alias.name, fn)

    def _bind_import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not _is_metalsurfer_module(alias.name):
                continue
            if alias.asname is not None:
                self.modules[alias.asname] = alias.name
            else:
                root = alias.name.split(".")[0]
                self.modules[root] = root


class _NotLiteral(Exception):
    pass


def _rel(path: Path) -> str:
    return path.relative_to(_ROOT).as_posix()


def _python_files() -> list[Path]:
    files = sorted(
        path
        for directory in _PYTHON_DIRS
        for path in directory.rglob("*.py")
        if "__pycache__" not in path.parts
    )
    assert files, f"No shipped Python files found under {_PYTHON_DIRS}"
    return files


def _yaml_files() -> list[Path]:
    files = sorted(
        path
        for directory in _YAML_DIRS
        for pattern in ("*.yaml", "*.yml")
        for path in directory.rglob(pattern)
    )
    assert files, f"No shipped YAML files found under {_YAML_DIRS}"
    return files


def _is_metalsurfer_module(name: str | None) -> bool:
    return name is not None and (
        name == "metalsurfer" or name.startswith("metalsurfer.")
    )


def _attr_chain(expr: ast.expr) -> list[str] | None:
    parts: list[str] = []
    current: ast.expr = expr
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.append(current.id)
    parts.reverse()
    return parts


def _call_target(func: ast.expr, scope: _Scope) -> tuple[str, Any] | None:
    if isinstance(func, ast.Name):
        if func.id in scope.local_defs:
            return None
        return scope.symbols.get(func.id)
    if not isinstance(func, ast.Attribute):
        return None
    chain = _attr_chain(func)
    if chain is None or len(chain) < 2:
        return None
    base_mod = scope.modules.get(chain[0])
    if not _is_metalsurfer_module(base_mod):
        return None
    mod_path = ".".join([base_mod, *chain[1:-1]])
    fn = _resolve_metalsurfer_callable(mod_path, chain[-1])
    if fn is None:
        return None
    return chain[-1], fn


def _allowed_keywords(fn: Any) -> set[str] | None:
    signature = inspect.signature(fn)
    parameters = tuple(signature.parameters.values())
    if any(param.kind is inspect.Parameter.VAR_KEYWORD for param in parameters):
        return None
    return {
        name
        for name, param in signature.parameters.items()
        if param.kind in _KEYWORD_KINDS
    }


def _sequence_literal(node: ast.List | ast.Tuple | ast.Set, scope: _Scope) -> Any:
    if any(isinstance(elt, ast.Starred) for elt in node.elts):
        raise _NotLiteral
    values = [_eval_literal(elt, scope) for elt in node.elts]
    if isinstance(node, ast.List):
        return values
    if isinstance(node, ast.Tuple):
        return tuple(values)
    return set(values)


def _dict_literal(node: ast.Dict, scope: _Scope) -> dict[Any, Any]:
    items: list[tuple[Any, Any]] = []
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None or isinstance(value, ast.Starred):
            raise _NotLiteral
        items.append((_eval_literal(key, scope), _eval_literal(value, scope)))
    return dict(items)


def _unary_literal(node: ast.UnaryOp, scope: _Scope) -> Any:
    if not isinstance(node.op, (ast.UAdd, ast.USub)):
        raise _NotLiteral
    value = _eval_literal(node.operand, scope)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _NotLiteral
    if isinstance(node.op, ast.USub):
        return -value
    return value


def _eval_literal(node: ast.expr, scope: _Scope) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp):
        return _unary_literal(node, scope)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return _sequence_literal(node, scope)
    if isinstance(node, ast.Dict):
        return _dict_literal(node, scope)
    if isinstance(node, ast.Call):
        return _construct_literal_call(node, scope)
    raise _NotLiteral


def _construct_literal_call(node: ast.Call, scope: _Scope) -> Any:
    resolved = _call_target(node.func, scope)
    if resolved is None or resolved[0] not in _CONFIG_CTORS or node.args:
        raise _NotLiteral
    target_name, _fn = resolved
    kwargs: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:
            raise _NotLiteral
        kwargs[kw.arg] = _eval_literal(kw.value, scope)
    return _CONFIG_CTORS[target_name](**kwargs)


def _parsed_modules() -> list[tuple[Path, ast.Module]]:
    return [
        (
            path,
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path)),
        )
        for path in _python_files()
    ]


def _assert_clean(errors: list[str]) -> None:
    assert not errors, "Stale scripts or examples:\n" + "\n".join(errors)


def test_shipped_python_compiles() -> None:
    errors: list[str] = []
    for path in _python_files():
        try:
            source = path.read_text(encoding="utf-8")
            compile(source, str(path), "exec")
        except SyntaxError as exc:
            errors.append(f"{_rel(path)}:{exc.lineno or 0}: {exc.msg}")
    _assert_clean(errors)


def _import_errors(path: Path, tree: ast.Module, loaded: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [
                (alias.name, None)
                for alias in node.names
                if _is_metalsurfer_module(alias.name)
            ]
        elif isinstance(node, ast.ImportFrom) and _is_metalsurfer_module(node.module):
            if node.level != 0 or node.module is None:
                continue
            modules = [(node.module, node.names)]
        else:
            continue
        for module_name, aliases in modules:
            module = _load_module(path, node.lineno, module_name, loaded, errors)
            if module is None or aliases is None:
                continue
            errors.extend(
                _missing_names(path, node.lineno, module_name, module, aliases)
            )
    return errors


def _load_module(
    path: Path,
    lineno: int,
    module_name: str,
    loaded: dict[str, Any],
    errors: list[str],
) -> Any:
    if module_name in loaded:
        return loaded[module_name]
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        loaded[module_name] = None
        errors.append(
            f"{_rel(path)}:{lineno}: import {module_name} "
            f"failed: {type(exc).__name__}: {exc}"
        )
        return None
    loaded[module_name] = module
    return module


def _missing_names(
    path: Path,
    lineno: int,
    module_name: str,
    module: Any,
    aliases: list[ast.alias],
) -> list[str]:
    return [
        f"{_rel(path)}:{lineno}: {module_name}.{alias.name} is missing"
        for alias in aliases
        if alias.name != "*" and not hasattr(module, alias.name)
    ]


def test_shipped_metalsurfer_imports_exist() -> None:
    errors: list[str] = []
    loaded: dict[str, Any] = {}
    for path, tree in _parsed_modules():
        errors.extend(_import_errors(path, tree, loaded))
    _assert_clean(errors)


def _unresolved_metalsurfer_call(func: ast.expr, scope: _Scope) -> str | None:
    """Return dotted target if *func* calls an unresolvable ``metalsurfer`` attribute."""
    if not isinstance(func, ast.Attribute):
        return None
    chain = _attr_chain(func)
    if chain is None or len(chain) < 2:
        return None
    base_mod = scope.modules.get(chain[0])
    if not _is_metalsurfer_module(base_mod):
        return None
    if _call_target(func, scope) is not None:
        return None
    try:
        obj: Any = importlib.import_module(base_mod)
        for part in chain[1:]:
            obj = getattr(obj, part)
    except Exception:
        return ".".join([base_mod, *chain[1:]])
    return None if callable(obj) else ".".join([base_mod, *chain[1:]])


def test_shipped_call_keywords_match_signatures() -> None:
    errors: list[str] = []
    checked_calls = 0
    for path, tree in _parsed_modules():
        scope = _Scope(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            unresolved = _unresolved_metalsurfer_call(node.func, scope)
            if unresolved is not None:
                errors.append(
                    f"{_rel(path)}:{node.lineno}: unresolved metalsurfer callable {unresolved}()"
                )
                continue
            resolved = _call_target(node.func, scope)
            if resolved is None:
                continue
            checked_calls += 1
            target, fn = resolved
            allowed = _allowed_keywords(fn)
            if allowed is None:
                continue
            errors.extend(
                f"{_rel(path)}:{node.lineno}: {target}() has unknown keyword {kw.arg!r}"
                for kw in node.keywords
                if kw.arg is not None and kw.arg not in allowed
            )
    assert checked_calls > 0, (
        "Expected at least one metalsurfer call in shipped scripts"
    )
    _assert_clean(errors)


def test_shipped_calls_have_required_arguments() -> None:
    errors: list[str] = []
    for path, tree in _parsed_modules():
        scope = _Scope(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            resolved = _call_target(node.func, scope)
            if resolved is None:
                continue
            target, fn = resolved
            if any(isinstance(arg, ast.Starred) for arg in node.args) or any(
                kw.arg is None for kw in node.keywords
            ):
                continue
            kwargs: dict[str, object] = {}
            for kw in node.keywords:
                if kw.arg is not None:
                    kwargs[kw.arg] = object()
            try:
                inspect.signature(fn).bind(*(object() for _ in node.args), **kwargs)
            except TypeError as exc:
                errors.append(f"{_rel(path)}:{node.lineno}: {target}() {exc}")
    _assert_clean(errors)


def test_shipped_literal_configs_construct() -> None:
    errors: list[str] = []
    for path, tree in _parsed_modules():
        scope = _Scope(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            resolved = _call_target(node.func, scope)
            if resolved is None or resolved[0] not in _CONFIG_CTORS:
                continue
            target, _fn = resolved
            try:
                _construct_literal_call(node, scope)
            except _NotLiteral:
                continue
            except Exception as exc:
                errors.append(
                    f"{_rel(path)}:{node.lineno}: {target}() "
                    f"{type(exc).__name__}: {exc}"
                )
    _assert_clean(errors)


def test_shipped_campaign_yaml_loads() -> None:
    errors: list[str] = []
    for path in _yaml_files():
        try:
            load_campaign_yaml(path)
        except Exception as exc:
            errors.append(f"{_rel(path)}: {type(exc).__name__}: {exc}")
    _assert_clean(errors)


def _load_script_module(rel_path: str, module_name: str) -> Any:
    import importlib.util
    import sys

    path = _ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(module_name, None)
    return mod


def test_iro2_rutile_110_substrate_validates_for_water_and_hydrogen() -> None:
    from metalsurfer.conformers import create_conformers_from_smiles
    from metalsurfer.surface_prep import finalize_substrate, validate_substrate

    mod = _load_script_module(
        "scripts/iro2_rutile_h2o_h_saturation.py",
        "iro2_rutile_h2o_h_saturation_test",
    )
    slab_atoms = mod.build_iro2_rutile_110()
    assert len(slab_atoms) == 192

    config = AdsorptionConfig(num_conformers=2)
    substrate = finalize_substrate(slab_atoms, config, material_type="slab")
    for smiles in ("O", "[H]"):
        pack = create_conformers_from_smiles(smiles, config=config)
        assert pack is not None
        conformers, _energies = pack
        assert conformers
        validate_substrate(
            substrate.atoms,
            material_type="slab",
            config=config,
            conformers=conformers,
        )


def test_camphor_urlopen_bytes_retries_transient_transport_errors(
    monkeypatch, capsys
) -> None:
    import http.client
    import urllib.error

    import pytest

    mod = _load_script_module(
        "examples/camphor_cu111_binding_energy.py",
        "camphor_cu111_binding_energy_test",
    )

    class _DummyResponse:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __enter__(self) -> _DummyResponse:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def read(self) -> bytes:
            return self._payload

    outcomes: list[object] = [
        http.client.IncompleteRead(b"partial"),
        TimeoutError("timed out"),
        ConnectionResetError("peer reset"),
        urllib.error.URLError("temporary dns failure"),
        _DummyResponse(b"ok-bytes"),
    ]
    slept: list[float] = []
    monkeypatch.setattr(mod, "HTTP_MAX_ATTEMPTS", 5)
    monkeypatch.setattr(mod.time, "sleep", lambda s: slept.append(s))

    def _fake_urlopen(_req: object, timeout: float = 120.0) -> _DummyResponse:
        assert timeout > 0
        item = outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[return-value]

    monkeypatch.setattr(mod.urllib.request, "urlopen", _fake_urlopen)
    assert mod._urlopen_bytes("https://example.invalid/asset") == b"ok-bytes"
    assert len(slept) == 4
    err_out = capsys.readouterr().err
    for exc_name in (
        "IncompleteRead",
        "TimeoutError",
        "ConnectionResetError",
        "URLError",
    ):
        assert exc_name in err_out

    # Exhausting retries re-raises the underlying transport exception.
    monkeypatch.setattr(mod, "HTTP_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(
        mod.urllib.request,
        "urlopen",
        lambda *_a, **_k: (_ for _ in ()).throw(http.client.RemoteDisconnected("gone")),
    )
    with pytest.raises(http.client.RemoteDisconnected):
        mod._urlopen_bytes("https://example.invalid/asset")
