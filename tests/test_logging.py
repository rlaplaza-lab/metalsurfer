"""Tests for :mod:`metalsurfer._logging`: CR stream, context, routing, and capture."""

import logging
import sys
from io import StringIO

import pytest

from metalsurfer._logging import (
    _LOG_CTX,
    _LogStreamToLogger,
    configure_logging,
    ensure_log_record_defaults,
    log_context,
    reset_warned_once,
    torchsim_output_capture,
    warn_once,
)

from ._logging_helpers import (
    capturing_log_records,
    configured_logger,
    isolated_root_logger,
)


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


class TestLogContext:
    def test_preconfigure_formatter_with_ctx_prefix_does_not_fail(self):
        """Formatter with ctx_prefix is safe before configure_logging."""
        stream = StringIO()
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter("%(ctx_prefix)s%(message)s"))
        logger = logging.getLogger("metalsurfer.preconfig_test")

        try:
            with configured_logger(logger, handler=handler):
                logger.info("preconfig message")
                assert stream.getvalue().strip() == "preconfig message"
        finally:
            logger.removeHandler(handler)
            handler.close()

    def test_nested_context(self):
        with log_context(molecule="water"):
            assert dict(_LOG_CTX.get() or {})["molecule"] == "water"
            with log_context(placement_id=5):
                ctx2 = dict(_LOG_CTX.get() or {})
                assert ctx2["molecule"] == "water"
                assert ctx2["placement_id"] == 5
            ctx3 = dict(_LOG_CTX.get() or {})
            assert "placement_id" not in ctx3
            assert ctx3["molecule"] == "water"
        assert dict(_LOG_CTX.get() or {}) == {}

    def test_log_record_factory_adds_prefix_and_extra_keys(self):
        ensure_log_record_defaults()
        factory = logging.getLogRecordFactory()
        assert factory("test", logging.INFO, "", 0, "hello", (), None).ctx_prefix == ""
        with log_context(
            molecule="ethanol", surface_type="Ru001", custom_key="extra_value"
        ):
            record = factory("test", logging.INFO, "", 0, "hello", (), None)
            assert "molecule=ethanol" in record.ctx_prefix
            assert "surface_type=Ru001" in record.ctx_prefix
            assert "custom_key=extra_value" in record.ctx_prefix

    def test_configured_logging_has_ctx_prefix_on_child_logger(self):
        """Ensure child loggers emit records with injected ctx_prefix."""
        with (
            capturing_log_records("metalsurfer.io_results") as captured,
            log_context(molecule="ethanol"),
        ):
            logging.getLogger("metalsurfer.io_results").info("hello")
        assert len(captured) == 1
        assert "molecule=ethanol" in captured[0].ctx_prefix

    def test_configure_logging_routes_info_to_stdout(self, monkeypatch):
        """Regression test: INFO logs should go to stdout (HPC `.out`)."""
        stdout = StringIO()
        monkeypatch.setattr(sys, "stdout", stdout)
        monkeypatch.setenv("METALSURFER_FORCE_STDOUT_LOGS", "1")

        with isolated_root_logger() as root:
            root.setLevel(logging.WARNING)
            configure_logging(default_level="INFO")
            logger = logging.getLogger("metalsurfer.stdout_route_test")
            with (
                configured_logger(logger, propagate=True),
                log_context(molecule="water"),
            ):
                logger.info("hello stdout routing")

            out = stdout.getvalue()
            assert "hello stdout routing" in out
            assert "metalsurfer.stdout_route_test" in out
            assert "[molecule=water]" in out
            stream_handlers = [
                h for h in root.handlers if isinstance(h, logging.StreamHandler)
            ]
            assert any(getattr(h, "stream", None) is stdout for h in stream_handlers)

    @pytest.mark.parametrize(
        ("to_stderr", "expected_level", "message"),
        [
            (False, logging.INFO, "hello torchsim"),
            (True, logging.WARNING, "problem torchsim"),
        ],
    )
    def test_torchsim_output_capture_stream_levels(
        self, to_stderr, expected_level, message
    ):
        with (
            capturing_log_records("metalsurfer.torchsim") as captured,
            torchsim_output_capture(carriage_return_rate_limit_s=0.0),
        ):
            print(message, file=sys.stderr if to_stderr else sys.stdout)
        assert len(captured) == 1
        assert captured[0].levelno == expected_level
        assert captured[0].name == "metalsurfer.torchsim"
        assert captured[0].getMessage() == message

    def test_torchsim_output_capture_coalesces_carriage_returns(self):
        with (
            capturing_log_records("metalsurfer.torchsim") as captured,
            torchsim_output_capture(carriage_return_rate_limit_s=9999.0),
        ):
            sys.stdout.write("p1\rp2\rp3\n")
        assert len(captured) == 1
        assert captured[0].levelno == logging.INFO
        assert captured[0].getMessage() == "p3"

    def test_torchsim_output_capture_restores_streams_when_flush_raises(
        self, monkeypatch
    ):
        """Body exceptions must propagate; failing flush must not leave streams swapped."""
        real_out = sys.stdout
        real_err = sys.stderr

        class _FlakyStream:
            def __init__(self, *args, **kwargs):
                pass

            def write(self, s):
                return len(s) if isinstance(s, str) else 0

            def flush(self):
                raise OSError("flush failed")

            def isatty(self):
                return False

        monkeypatch.setattr("metalsurfer._logging._LogStreamToLogger", _FlakyStream)
        with (
            pytest.raises(RuntimeError, match="body"),
            torchsim_output_capture(carriage_return_rate_limit_s=0.0),
        ):
            raise RuntimeError("body")

        assert sys.stdout is real_out
        assert sys.stderr is real_err

    def test_log_record_factory_reinstalls_when_replaced(self):
        ensure_log_record_defaults()

        def foreign_factory(*args, **kwargs):
            return logging.LogRecord(*args, **kwargs)

        logging.setLogRecordFactory(foreign_factory)
        ensure_log_record_defaults()
        factory = logging.getLogRecordFactory()
        assert getattr(factory, "_metalsurfer_ctx_prefix_factory", False)
        with log_context(molecule="water"):
            record = factory("test", logging.INFO, "", 0, "hello", (), None)
        assert "molecule=water" in record.ctx_prefix

    def test_configure_logging_dedups_console_handlers_and_updates_torchsim(
        self, monkeypatch
    ):
        stdout = StringIO()
        monkeypatch.setattr(sys, "stdout", stdout)
        monkeypatch.setenv("METALSURFER_FORCE_STDOUT_LOGS", "1")
        stream_helper = _LogStreamToLogger(
            logger=logging.getLogger("test.writable"), level=logging.INFO
        )
        assert stream_helper.writable() is True
        assert stream_helper.isatty() is False

        # Consecutive identical CRLF (\r\n) lines must both be emitted.
        crlf_records: list[str] = []
        crlf_logger = logging.getLogger("test.crlf")
        crlf_logger.setLevel(logging.INFO)
        crlf_handler = logging.Handler()
        crlf_handler.emit = lambda r: crlf_records.append(r.getMessage())  # type: ignore[method-assign]
        crlf_logger.addHandler(crlf_handler)
        try:
            crlf_stream = _LogStreamToLogger(logger=crlf_logger, level=logging.INFO)
            crlf_stream.write("dup\r\n")
            crlf_stream.write("dup\r\n")
            crlf_stream.flush()
            assert crlf_records == ["dup", "dup"]
        finally:
            crlf_logger.removeHandler(crlf_handler)

        ts_log = logging.getLogger("torch_sim")
        ts_handler = logging.StreamHandler(sys.__stderr__)
        old_ts_handlers = list(ts_log.handlers)
        try:
            ts_log.handlers = [ts_handler]
            with isolated_root_logger() as root:
                h1 = logging.StreamHandler(sys.__stderr__)
                h2 = logging.StreamHandler(sys.__stderr__)
                root.addHandler(h1)
                root.addHandler(h2)
                configure_logging(default_level="INFO")
                console_handlers = [
                    h for h in root.handlers if type(h) is logging.StreamHandler
                ]
                assert len(console_handlers) == 1
                assert console_handlers[0].stream is stdout
                assert ts_handler.stream is stdout
        finally:
            ts_log.handlers = old_ts_handlers
            ts_handler.close()
