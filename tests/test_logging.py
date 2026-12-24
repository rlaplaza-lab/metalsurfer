"""Tests for the CR-aware log stream in :mod:`metalsurfer._logging`."""

import logging

from metalsurfer._logging import (
    _LogStreamToLogger,
    configure_logging,
    reset_warned_once,
    torchsim_output_capture,
    warn_once,
)

from ._logging_helpers import capturing_log_records, isolated_root_logger


class TestLogStreamToLogger:
    def test_cr_rate_limited_not_duplicated(self):
        """Rapid CR-only updates within the rate window are coalesced."""
        with capturing_log_records("test.cr.ratelimit") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.ratelimit"),
                level=logging.INFO,
                carriage_return_rate_limit_s=100.0,
            )
            stream.write("a\r")
            stream.write("b\r")
            stream.write("c\r")
            # Within the rate window, nothing is emitted yet.
            assert len(sink) == 0
            # Flush emits only the latest snapshot, exactly once.
            stream.flush()
            assert len(sink) == 1
            assert sink[0].getMessage() == "c"

    def test_cr_emitted_immediately_when_rate_limit_zero(self):
        """With a zero rate limit each CR snapshot is emitted once."""
        with capturing_log_records("test.cr.zerolimit") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.zerolimit"),
                level=logging.INFO,
                carriage_return_rate_limit_s=0.0,
            )
            stream.write("a\r")
            stream.write("b\r")
            assert len(sink) == 2
            assert sink[0].getMessage() == "a"
            assert sink[1].getMessage() == "b"

    def test_trailing_newline_flushes_pending(self):
        """A trailing newline flushes any buffered (non-CR) content."""
        with capturing_log_records("test.cr.newline") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.newline"),
                level=logging.INFO,
                carriage_return_rate_limit_s=100.0,
            )
            stream.write("hello")
            assert len(sink) == 0
            stream.write("\n")
            assert len(sink) == 1
            assert sink[0].getMessage() == "hello"

    def test_flush_emits_trailing_cr_text(self):
        """flush emits the last CR snapshot when no pending line exists."""
        with capturing_log_records("test.cr.flush") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.flush"),
                level=logging.INFO,
                carriage_return_rate_limit_s=100.0,
            )
            stream.write("status\r")
            assert len(sink) == 0
            stream.flush()
            assert len(sink) == 1
            assert sink[0].getMessage() == "status"

    def test_newlines_split_records(self):
        """Each newline-terminated chunk becomes its own log record."""
        with capturing_log_records("test.cr.split") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.split"),
                level=logging.INFO,
                carriage_return_rate_limit_s=100.0,
            )
            stream.write("line1\nline2\n")
            assert len(sink) == 2
            assert sink[0].getMessage() == "line1"
            assert sink[1].getMessage() == "line2"

    def test_incomplete_line_buffered_until_flush(self):
        """Content without a trailing newline is buffered until flush."""
        with capturing_log_records("test.cr.partial") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.partial"),
                level=logging.INFO,
                carriage_return_rate_limit_s=100.0,
            )
            stream.write("partial")
            assert len(sink) == 0
            stream.flush()
            assert len(sink) == 1
            assert sink[0].getMessage() == "partial"

    def test_crlf_preserves_progress_snapshot_without_duplicate(self):
        """A final ``\\r\\n`` emits the CR snapshot once and does not re-emit on flush."""
        with capturing_log_records("test.cr.crlf") as sink:
            stream = _LogStreamToLogger(
                logger=logging.getLogger("test.cr.crlf"),
                level=logging.INFO,
                carriage_return_rate_limit_s=0.0,
            )
            stream.write("50%\r")
            stream.write("100%\r\n")
            stream.flush()
            assert [rec.getMessage() for rec in sink] == ["50%", "100%"]


def test_configure_logging_inside_torchsim_output_capture_no_recursion(monkeypatch):
    monkeypatch.setenv("METALSURFER_FORCE_STDOUT_LOGS", "1")
    with isolated_root_logger(), capturing_log_records("metalsurfer.torchsim") as sink:
        with torchsim_output_capture():
            configure_logging()
            print("captured safely")
        assert any("captured safely" in rec.getMessage() for rec in sink)


def test_warn_once_respects_logger_level():
    reset_warned_once()
    log = logging.getLogger("test.warn_once.level")
    prev = log.level
    try:
        with capturing_log_records("test.warn_once.level") as sink:
            log.setLevel(logging.ERROR)
            warn_once(log, "gate_key", "suppressed while ERROR")
            assert len(sink) == 0
            log.setLevel(logging.WARNING)
            warn_once(log, "gate_key", "emitted once WARNING enabled")
            warn_once(log, "gate_key", "duplicate suppressed")
            assert [r.getMessage() for r in sink] == ["emitted once WARNING enabled"]
    finally:
        log.setLevel(prev)
        reset_warned_once()


def test_configure_logging_preserves_file_handlers(tmp_path, monkeypatch):
    """Regression: ``FileHandler`` subclasses ``StreamHandler``.

    The isinstance sweep pointed the caller's file handler at stdout, silently
    killing file logging and dropping the open file object without closing it.
    """
    monkeypatch.setenv("METALSURFER_FORCE_STDOUT_LOGS", "1")
    log_path = tmp_path / "run.log"
    file_handler = logging.FileHandler(log_path)
    with isolated_root_logger() as root:
        root.addHandler(file_handler)
        try:
            root.setLevel(logging.INFO)
            logging.getLogger("metalsurfer.test").info("before configure")
            configure_logging()
            logging.getLogger("metalsurfer.test").info("after configure")
            file_handler.flush()

            assert file_handler.stream.name == str(log_path)
            contents = log_path.read_text()
            assert "before configure" in contents
            assert "after configure" in contents
        finally:
            root.removeHandler(file_handler)
            file_handler.close()


def test_log_prefix_context_sets_phase(caplog):
    from metalsurfer._logging import log_prefix_context

    caplog.set_level(logging.INFO)
    logger = logging.getLogger("metalsurfer.test_log_prefix_ctx")
    with log_prefix_context("Saturation for water | step 2 | "):
        logger.info("slab saturated at step %d", 2)
    prefixes = [getattr(r, "ctx_prefix", "") for r in caplog.records]
    assert any("phase=Saturation for water" in p for p in prefixes)
