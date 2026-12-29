"""Shared logging test helpers."""

from __future__ import annotations

import logging
from contextlib import contextmanager


class CaptureHandler(logging.Handler):
    def __init__(self, sink: list[logging.LogRecord]):
        super().__init__()
        self._sink = sink

    def emit(self, record: logging.LogRecord) -> None:
        self._sink.append(record)


@contextmanager
def configured_logger(
    logger: logging.Logger,
    *,
    level: int = logging.INFO,
    propagate: bool = False,
    handler: logging.Handler | None = None,
):
    old_handlers = list(logger.handlers)
    old_level = logger.level
    old_propagate = logger.propagate
    logger.handlers.clear()
    if handler is not None:
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = propagate
    try:
        yield
    finally:
        logger.handlers = old_handlers
        logger.setLevel(old_level)
        logger.propagate = old_propagate


@contextmanager
def isolated_root_logger():
    """Snapshot and restore root logger handlers, streams, formatters, filters, and level."""
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_filters = list(root.filters)
    old_level = root.level
    old_formatters = [h.formatter for h in old_handlers]
    old_streams = [
        (h, h.stream)
        for h in old_handlers
        if isinstance(h, logging.StreamHandler)
        and not isinstance(h, logging.FileHandler)
    ]
    try:
        yield root
    finally:
        for h in list(root.handlers):
            if h not in old_handlers:
                root.removeHandler(h)
        root.handlers = old_handlers
        root.filters = old_filters
        root.setLevel(old_level)
        for h, fmt in zip(old_handlers, old_formatters, strict=True):
            h.setFormatter(fmt)
        for h, stream in old_streams:
            h.setStream(stream)


@contextmanager
def capturing_log_records(
    logger: str | logging.Logger,
    *,
    level: int = logging.INFO,
    propagate: bool = False,
):
    """Isolate *logger* and append emitted records to a list."""
    sink: list[logging.LogRecord] = []
    handler = CaptureHandler(sink)
    log = logging.getLogger(logger) if isinstance(logger, str) else logger
    with configured_logger(log, level=level, propagate=propagate, handler=handler):
        yield sink
