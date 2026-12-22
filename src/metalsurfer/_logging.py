"""Context vars and formatters for structured logging (e.g. ``ctx_prefix``)."""

import contextvars
import io
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager
from typing import Any, TypeGuard

_LOG_CTX: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "adsorption_log_ctx", default=None
)
CTX_KEY_ORDER = ("molecule", "surface_type", "placement_id", "seed")


@contextmanager
def log_prefix_context(prefix: str):
    """Map a legacy string prefix onto ``log_context(phase=...)`` when non-empty."""
    phase = prefix.strip().rstrip(" |:")
    if not phase:
        yield
        return
    with log_context(phase=phase):
        yield


@contextmanager
def log_context(**kwargs: Any):
    """Push key-value pairs into logging context for this scope.

    Parameters
    ----------
    **kwargs
        Key-value pairs to add to the logging context.
    """
    prev = _LOG_CTX.get() or {}
    merged = {**prev, **kwargs}
    token = _LOG_CTX.set(merged)
    try:
        yield merged
    finally:
        _LOG_CTX.reset(token)


_warned_once: set[str] = set()
_warned_once_lock = threading.Lock()


def warn_once(
    logger: logging.Logger, key: str, message: str, *args: Any, **kwargs: Any
) -> None:
    """Emit a warning log message at most once per *key* across the process.

    Parameters
    ----------
    logger
        Logger instance to emit through.
    key
        Deduplication key.
    message
        Warning message text (printf-style; extra *args*/*kwargs* go to
        ``logger.warning``).
    """
    if not logger.isEnabledFor(logging.WARNING):
        return
    with _warned_once_lock:
        if key in _warned_once:
            return
        _warned_once.add(key)
    logger.warning(message, *args, **kwargs)


def _format_ctx_prefix(ctx: dict[str, Any]) -> str:
    if not ctx:
        return ""
    parts = []
    for k in CTX_KEY_ORDER:
        if k in ctx:
            parts.append(f"{k}={ctx[k]}")
    for k, v in ctx.items():
        if k not in CTX_KEY_ORDER:
            parts.append(f"{k}={v}")
    return "[" + " ".join(parts) + "] "


def _ctx_prefix_from_context() -> str:
    return _format_ctx_prefix(_LOG_CTX.get() or {})


def _install_log_record_factory() -> None:
    """Ensure every LogRecord always has ctx_prefix; re-wrap if replaced."""
    current = logging.getLogRecordFactory()
    if getattr(current, "_metalsurfer_ctx_prefix_factory", False):
        return

    old_factory = current

    def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
        """Create a log record with ctx_prefix set.

        Parameters
        ----------
        *args
            Positional arguments forwarded to the original factory.
        **kwargs
            Keyword arguments forwarded to the original factory.

        Returns
        -------
        logging.LogRecord
            The newly created log record.
        """
        record = old_factory(*args, **kwargs)
        if not hasattr(record, "ctx_prefix"):
            record.ctx_prefix = _ctx_prefix_from_context()
        return record

    record_factory._metalsurfer_ctx_prefix_factory = True  # type: ignore[attr-defined]
    logging.setLogRecordFactory(record_factory)


def ensure_log_record_defaults() -> None:
    """Ensure LogRecords include required contextual fields."""
    _install_log_record_factory()


def reset_warned_once() -> None:
    """Clear process-wide ``warn_once`` keys (for tests)."""
    with _warned_once_lock:
        _warned_once.clear()


class _LogStreamToLogger(io.TextIOBase):
    """File-like object that forwards writes to a logger.

    Designed for capturing non-logging output (e.g. progress bars) and turning
    it into coherent line-based log records.
    """

    def __init__(
        self,
        *,
        logger: logging.Logger,
        level: int,
        carriage_return_rate_limit_s: float = 1.0,
        underlying_stream: Any = None,
    ):
        super().__init__()
        self._logger = logger
        self._level = level
        self._rate_limit_s = float(carriage_return_rate_limit_s)
        self._underlying_stream = underlying_stream
        self._encoding = str(getattr(underlying_stream, "encoding", None) or "utf-8")
        self._emitting = threading.local()

        self._pending_parts: list[str] = []
        self._last_cr_text: str = ""
        self._last_emit_t: float = time.monotonic()
        self._last_emit_msg: str = ""

    @property
    def encoding(self) -> str:  # type: ignore[override]
        return self._encoding

    def writable(self) -> bool:  # pragma: no cover
        return True

    def isatty(self) -> bool:  # pragma: no cover
        return False

    def _emit_log(self, msg: str) -> None:
        if getattr(self._emitting, "active", False):
            fallback = self._underlying_stream or sys.__stderr__
            if fallback is not None:
                fallback.write(msg + "\n")
            return
        self._emitting.active = True
        try:
            self._logger.log(self._level, msg)
            self._last_emit_t = time.monotonic()
            self._last_emit_msg = msg
        finally:
            self._emitting.active = False

    def _pending_text(self) -> str:
        return "".join(self._pending_parts)

    def _clear_pending(self) -> None:
        self._pending_parts.clear()

    def _maybe_emit_cr_snapshot(self, snapshot: str) -> None:
        msg = snapshot.strip()
        if not msg:
            return
        if msg == self._last_emit_msg:
            self._last_cr_text = ""
            return

        now = time.monotonic()
        if now - self._last_emit_t >= self._rate_limit_s:
            self._emit_log(msg)
            self._last_cr_text = ""

    def _emit_final_line(self) -> None:
        msg = self._pending_text().strip()
        self._clear_pending()
        if msg:
            self._emit_log(msg)
        self._last_cr_text = ""

    def flush(self) -> None:
        # Emit any trailing content at context exit.
        if self._pending_text().strip():
            self._emit_final_line()
            return
        cr_msg = self._last_cr_text.strip()
        if cr_msg:
            self._last_cr_text = ""
            if cr_msg != self._last_emit_msg:
                self._emit_log(cr_msg)

    def write(self, s: str) -> int:
        """Write a string to the logger, handling newlines and carriage returns.

        Parameters
        ----------
        s
            String to write.

        Returns
        -------
        int
            Number of characters written.
        """
        if not s:
            return 0
        if not isinstance(s, str):
            s = str(s)
        if getattr(self._emitting, "active", False):
            fallback = self._underlying_stream or sys.__stderr__
            if fallback is not None:
                fallback.write(s)
            return len(s)

        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if ch == "\n":
                if self._pending_parts:
                    self._emit_final_line()
                else:
                    cr_msg = self._last_cr_text.strip()
                    if cr_msg:
                        self._last_cr_text = ""
                        if cr_msg != self._last_emit_msg:
                            self._emit_log(cr_msg)
                i += 1
                continue

            if ch == "\r":
                snapshot = self._pending_text()
                self._clear_pending()
                if snapshot.strip():
                    self._last_cr_text = snapshot.strip()
                    self._maybe_emit_cr_snapshot(snapshot)
                i += 1
                continue

            j = i + 1
            while j < n and s[j] not in "\n\r":
                j += 1
            self._pending_parts.append(s[i:j])
            i = j

        return n


def _unwrap_capture_stream(stream: Any, fallback: Any) -> Any:
    seen: set[int] = set()
    cur = stream
    while isinstance(cur, _LogStreamToLogger) and id(cur) not in seen:
        seen.add(id(cur))
        cur = cur._underlying_stream
    if cur is None or isinstance(cur, _LogStreamToLogger):
        return fallback
    return cur


def _parse_level(level_name: str, default: int) -> int:
    mapping = logging.getLevelNamesMapping()
    key = str(level_name).strip().upper()
    return mapping.get(key, default)


def _is_console_stream_handler(
    handler: logging.Handler,
) -> TypeGuard[logging.StreamHandler]:
    """Return True only for handlers writing to the real stdout/stderr.

    ``logging.FileHandler`` subclasses ``StreamHandler``, so a naive isinstance
    check would retarget a caller's file handler at stdout (silently killing
    file logging and leaking the open file object). Restrict retargeting to
    handlers that are already pointed at a console stream.
    """
    if not isinstance(handler, logging.StreamHandler):
        return False
    if isinstance(handler, logging.FileHandler):
        return False
    stream = getattr(handler, "stream", None)
    if stream is None or isinstance(stream, _LogStreamToLogger):
        return False
    real_stdout = _unwrap_capture_stream(sys.stdout, sys.__stdout__)
    real_stderr = _unwrap_capture_stream(sys.stderr, sys.__stderr__)
    return any(
        stream is console
        for console in (real_stdout, real_stderr, sys.__stdout__, sys.__stderr__)
    )


def configure_logging(
    *,
    default_level: str = "INFO",
    fmt: str = "%(asctime)s %(name)s %(levelname)s %(ctx_prefix)s%(message)s",
    datefmt: str = "%H:%M:%S",
) -> None:
    """Configure project logging with sane HPC defaults.

    Environment overrides:
    - METALSURFER_LOG_LEVEL (default: INFO)
    - TORCHSIM_LOG_LEVEL (default: WARNING)

    Notes
    -----
    - Metalsurfer logs are routed to stdout (not stderr) so HPC job
      launchers that split stdout/stderr capture INFO logs in `.out`.
    - When running under pytest, we avoid reconfiguring stream handlers by
      default to avoid interacting badly with pytest's logging capture.

    Parameters
    ----------
    default_level
        Default logging level.
    fmt
        Log record format string.
    datefmt
        Date format string for log timestamps.
    """
    _install_log_record_factory()

    root = logging.getLogger()
    level_name = os.getenv("METALSURFER_LOG_LEVEL", default_level)
    formatter = logging.Formatter(fmt=fmt, datefmt=datefmt)
    running_pytest = "PYTEST_CURRENT_TEST" in os.environ or any(
        name.startswith("pytest") for name in sys.modules
    )
    force_stdout = os.getenv("METALSURFER_FORCE_STDOUT_LOGS", "") == "1"
    raw_target = sys.stdout if (force_stdout or not running_pytest) else sys.stderr
    fallback_target = (
        sys.__stdout__ if (force_stdout or not running_pytest) else sys.__stderr__
    )
    target_stream = _unwrap_capture_stream(raw_target, fallback_target)

    resolved_level = _parse_level(level_name, logging.INFO)
    root.setLevel(resolved_level)

    # Avoid touching stream handlers under pytest unless explicitly forced.
    if not (running_pytest and not force_stdout):
        stream_handler_found = False
        if not root.handlers:
            logging.basicConfig(
                level=resolved_level,
                format=fmt,
                datefmt=datefmt,
                stream=target_stream,
            )
            stream_handler_found = True
        else:
            console_handlers = [
                handler
                for handler in list(root.handlers)
                if _is_console_stream_handler(handler)
            ]
            if console_handlers:
                primary = console_handlers[0]
                primary.setStream(target_stream)
                primary.setFormatter(formatter)
                for duplicate in console_handlers[1:]:
                    root.removeHandler(duplicate)
                    duplicate.close()
                stream_handler_found = True

        if not stream_handler_found:
            sh = logging.StreamHandler(target_stream)
            sh.setFormatter(formatter)
            root.addHandler(sh)

    torchsim_level = _parse_level(
        os.getenv("TORCHSIM_LOG_LEVEL", "WARNING"),
        logging.WARNING,
    )
    for logger_name in ("torch_sim", "torchsim", "torch_sim.autobatching"):
        torch_logger = logging.getLogger(logger_name)
        torch_logger.setLevel(torchsim_level)
        # Avoid changing propagation if TorchSim already installed its own handlers.
        # When there are no handlers, propagation ensures logs reach our root setup.
        if not torch_logger.handlers:
            torch_logger.propagate = True
        if not (running_pytest and not force_stdout):
            for handler in torch_logger.handlers:
                if _is_console_stream_handler(handler):
                    handler.setStream(target_stream)
                    handler.setFormatter(formatter)


@contextmanager
def torchsim_output_capture(
    *,
    logger_name: str = "metalsurfer.torchsim",
    stdout_level: int = logging.INFO,
    stderr_level: int = logging.WARNING,
    carriage_return_rate_limit_s: float = 1.0,
):
    r"""Capture TorchSim's stdout/stderr and route through logging.

    Useful because TorchSim (and its progress bars) may print directly to
    stdout/stderr, bypassing Python's logging configuration.

    Notes
    -----
    - stdout is mapped to INFO, stderr is mapped to WARNING.
    - stdout updates using carriage return (``\r``) are rate-limited so we
      don't emit thousands of near-identical log lines.
    - This context swaps process-global ``sys.stdout`` / ``sys.stderr``. Nested
      captures are safe (inner restores the outer streams), but overlapping
      concurrent uses from multiple threads are not: serialize TorchSim work
      that needs capture. Autobatcher/capacity cache locks in
      :mod:`metalsurfer.optimization._optimize` do not protect this swap.

    Parameters
    ----------
    logger_name
        Name of the logger to forward to.
    stdout_level
        Logging level for stdout lines.
    stderr_level
        Logging level for stderr lines.
    carriage_return_rate_limit_s
        Minimum interval between emitting consecutive ``\r`` snapshot lines.
    """
    pkg_logger = logging.getLogger(logger_name)
    old_stdout = sys.stdout
    old_stderr = sys.stderr

    out_stream = _LogStreamToLogger(
        logger=pkg_logger,
        level=stdout_level,
        carriage_return_rate_limit_s=carriage_return_rate_limit_s,
        underlying_stream=_unwrap_capture_stream(old_stdout, sys.__stdout__),
    )
    err_stream = _LogStreamToLogger(
        logger=pkg_logger,
        level=stderr_level,
        carriage_return_rate_limit_s=carriage_return_rate_limit_s,
        underlying_stream=_unwrap_capture_stream(old_stderr, sys.__stderr__),
    )
    try:
        sys.stdout = out_stream
        sys.stderr = err_stream
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        for stream_obj in (out_stream, err_stream):
            try:
                stream_obj.flush()
            except Exception as exc:
                if sys.__stderr__ is not None:
                    sys.__stderr__.write(
                        f"torchsim_output_capture flush error: {exc}\n"
                    )


# Install record defaults at import time so early log emissions are safe
# even before configure_logging() is called by library entrypoints.
ensure_log_record_defaults()
