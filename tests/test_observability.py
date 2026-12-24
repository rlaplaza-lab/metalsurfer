"""Tests for observability features.

Covers:
- load_molecules single-read CSV caching
- run_metadata.json output
- Logging context manager and record factory
- Vectorized connectivity helpers produce correct results on edge cases
"""

import json
import logging
import sys
from io import StringIO

import pandas as pd
import pytest

from metalsurfer._logging import (
    _LOG_CTX,
    configure_logging,
    ensure_log_record_defaults,
    log_context,
    torchsim_output_capture,
)
from metalsurfer.config import AdsorptionConfig
from metalsurfer.io_results import _timing_extra_fields, write_run_settings
from metalsurfer.workflow import load_molecules

from ._logging_helpers import CaptureHandler, configured_logger, isolated_root_logger

# ---------------------------------------------------------------------------
# load_molecules — single CSV read
# ---------------------------------------------------------------------------


class TestLoadMoleculesCaching:
    def test_reads_csv_once_with_skip_existing(self, workdir, monkeypatch):
        """Ensure the summary CSV is read at most once, not per molecule."""
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\nCCO,ethanol\nCO,methanol\n")

        results_dir = workdir / "results_manual"
        results_dir.mkdir()
        summary = pd.DataFrame(
            {
                "molecule": ["water"],
                "energy_adsorption": [-1.0],
            }
        )
        summary.to_csv(
            results_dir / "adsorption_energies_detailed.csv",
            index=False,
        )

        read_calls = 0
        orig_read_csv = pd.read_csv

        def _counting_read_csv(*args, **kwargs):
            nonlocal read_calls
            read_calls += 1
            return orig_read_csv(*args, **kwargs)

        monkeypatch.setattr(pd, "read_csv", _counting_read_csv)
        molecules, smiles, _ = load_molecules(
            str(csv_path),
            skip_existing=True,
            surface_type="manual",
        )
        assert read_calls == 1
        assert "water" not in molecules
        assert set(molecules) == {"ethanol", "methanol"}
        assert len(smiles) == 2

    def test_corrupt_summary_does_not_crash(self, workdir):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\n")

        results_dir = workdir / "results_manual"
        results_dir.mkdir()
        (results_dir / "adsorption_energies_detailed.csv").write_text(
            "garbage\nnot,a,csv\n"
        )

        molecules, smiles, _ = load_molecules(
            str(csv_path),
            skip_existing=True,
            surface_type="manual",
        )
        assert molecules == ["water"]

    def test_no_summary_file_loads_all(self, workdir):
        csv_path = workdir / "smiles.csv"
        csv_path.write_text("O,water\nCCO,ethanol\n")

        molecules, _, _ = load_molecules(
            str(csv_path),
            skip_existing=True,
            surface_type="manual",
        )
        assert len(molecules) == 2


# ---------------------------------------------------------------------------
# run_metadata.json output
# ---------------------------------------------------------------------------


class TestRunMetadata:
    def _write_timed(
        self,
        surface_type: str,
        config: AdsorptionConfig,
        *,
        smiles_file: str,
        n_molecules: int,
        total_configs: int,
        t_ref_s: float,
        t_total_s: float,
    ) -> None:
        write_run_settings(
            surface_type,
            config,
            **_timing_extra_fields(
                smiles_file=smiles_file,
                n_molecules=n_molecules,
                total_configs=total_configs,
                t_ref_s=t_ref_s,
                t_total_s=t_total_s,
            ),
        )

    def test_writes_valid_json(self, workdir):
        config = AdsorptionConfig(seed=123)

        self._write_timed(
            surface_type="test",
            config=config,
            smiles_file="smiles.csv",
            n_molecules=3,
            total_configs=10,
            t_ref_s=1.5,
            t_total_s=5.0,
        )

        path = workdir / "results_test" / "run_metadata.json"
        assert path.exists()

        with open(path) as f:
            meta = json.load(f)

        assert meta["surface_type"] == "test"
        assert meta["config"]["seed"] == 123
        assert meta["input"]["smiles_file"] == "smiles.csv"
        assert meta["input"]["n_molecules"] == 3
        assert meta["results"]["total_configurations"] == 10
        assert meta["timing"]["total_wall_clock_s"] == pytest.approx(5.0)
        assert "timestamp" in meta

    def test_write_settings_and_metadata_merge(self, workdir):
        """Repeated write_run_settings calls merge into one run_metadata.json file."""
        config = AdsorptionConfig(seed=7)

        write_run_settings(
            surface_type="merge_test",
            config=config,
            campaign="multi_molecule_binding",
            mode="non_bo",
            n_molecules=2,
        )
        self._write_timed(
            surface_type="merge_test",
            config=config,
            smiles_file="demo.csv",
            n_molecules=2,
            total_configs=8,
            t_ref_s=1.0,
            t_total_s=4.0,
        )

        with open(workdir / "results_merge_test" / "run_metadata.json") as f:
            meta = json.load(f)

        assert meta["campaign"] == "multi_molecule_binding"
        assert meta["mode"] == "non_bo"
        assert meta["input"]["smiles_file"] == "demo.csv"
        assert meta["timing"]["total_wall_clock_s"] == pytest.approx(4.0)
        assert meta["config"]["seed"] == 7

    def test_metadata_contains_throughput(self, workdir):
        config = AdsorptionConfig()
        self._write_timed(
            surface_type="bench",
            config=config,
            smiles_file="s.csv",
            n_molecules=10,
            total_configs=50,
            t_ref_s=2.0,
            t_total_s=20.0,
        )

        with open(workdir / "results_bench" / "run_metadata.json") as f:
            meta = json.load(f)

        assert meta["timing"]["molecules_per_second"] == pytest.approx(0.5)
        assert meta["timing"]["configs_per_second"] == pytest.approx(2.5)

    def test_config_excludes_callable_placement_filter(self, workdir):
        """placement_filter (callable) is omitted from JSON, not stringified."""
        config = AdsorptionConfig(seed=42, placement_filter=lambda s: True)

        self._write_timed(
            surface_type="test",
            config=config,
            smiles_file="s.csv",
            n_molecules=1,
            total_configs=5,
            t_ref_s=0.0,
            t_total_s=1.0,
        )

        with open(workdir / "results_test" / "run_metadata.json") as f:
            meta = json.load(f)

        config_json = json.dumps(meta["config"])
        assert "<function" not in config_json
        assert meta["config"]["seed"] == 42

    def test_results_dir_helper(self):
        from metalsurfer.result_paths import results_dir_for

        assert results_dir_for("demo").as_posix() == "results_demo"


# ---------------------------------------------------------------------------
# Logging context
# ---------------------------------------------------------------------------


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
                output = stream.getvalue()
                assert output.strip() == "preconfig message"
        finally:
            logger.removeHandler(handler)
            handler.close()

    def test_nested_context(self):
        with log_context(molecule="water"):
            ctx = dict(_LOG_CTX.get() or {})
            assert ctx["molecule"] == "water"

            with log_context(placement_id=5):
                ctx2 = dict(_LOG_CTX.get() or {})
                assert ctx2["molecule"] == "water"
                assert ctx2["placement_id"] == 5

            ctx3 = dict(_LOG_CTX.get() or {})
            assert "placement_id" not in ctx3
            assert ctx3["molecule"] == "water"

        assert dict(_LOG_CTX.get() or {}) == {}

    def test_log_record_factory_adds_prefix(self):
        ensure_log_record_defaults()
        factory = logging.getLogRecordFactory()
        with log_context(molecule="ethanol", surface_type="Ru001"):
            record = factory("test", logging.INFO, "", 0, "hello", (), None)
            assert "molecule=ethanol" in record.ctx_prefix
            assert "surface_type=Ru001" in record.ctx_prefix

    def test_empty_context_no_prefix(self):
        ensure_log_record_defaults()
        factory = logging.getLogRecordFactory()
        record = factory("test", logging.INFO, "", 0, "hello", (), None)
        assert record.ctx_prefix == ""

    def test_log_record_factory_includes_extra_keys(self):
        """Factory includes keys beyond CTX_KEY_ORDER in ctx_prefix."""
        ensure_log_record_defaults()
        factory = logging.getLogRecordFactory()
        with log_context(molecule="water", custom_key="extra_value"):
            record = factory("test", logging.INFO, "", 0, "hello", (), None)
            assert "molecule=water" in record.ctx_prefix
            assert "custom_key=extra_value" in record.ctx_prefix

    def test_configured_logging_has_ctx_prefix_on_child_logger(self):
        """Ensure child loggers emit records with injected ctx_prefix."""
        logger = logging.getLogger("metalsurfer.io_results")

        captured: list[logging.LogRecord] = []
        handler = CaptureHandler(captured)
        with configured_logger(logger, handler=handler):
            with log_context(molecule="ethanol"):
                logger.info("hello")

            assert len(captured) == 1
            assert hasattr(captured[0], "ctx_prefix")
            assert "molecule=ethanol" in captured[0].ctx_prefix

    def test_configure_logging_routes_info_to_stdout(self, monkeypatch):
        """Regression test: INFO logs should go to stdout (HPC `.out`)."""
        stdout = StringIO()
        monkeypatch.setattr(sys, "stdout", stdout)
        monkeypatch.setenv("METALSURFER_FORCE_STDOUT_LOGS", "1")

        # Ensure we don't depend on test-runner prior logging configuration.
        with isolated_root_logger() as root:
            root.setLevel(logging.WARNING)
            configure_logging(default_level="INFO")

            logger = logging.getLogger("metalsurfer.stdout_route_test")
            old_logger_handlers = list(logger.handlers)
            old_logger_level = logger.level
            old_logger_propagate = logger.propagate
            try:
                logger.handlers.clear()
                logger.setLevel(logging.INFO)
                logger.propagate = True

                with log_context(molecule="water"):
                    logger.info("hello stdout routing")

                out = stdout.getvalue()
                assert "hello stdout routing" in out
                assert "metalsurfer.stdout_route_test" in out
                assert "[molecule=water]" in out

                stream_handlers = [
                    h for h in root.handlers if isinstance(h, logging.StreamHandler)
                ]
                assert any(
                    getattr(h, "stream", None) is stdout for h in stream_handlers
                )
            finally:
                logger.handlers = old_logger_handlers
                logger.setLevel(old_logger_level)
                logger.propagate = old_logger_propagate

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
        torchsim_logger = logging.getLogger("metalsurfer.torchsim")

        captured: list[logging.LogRecord] = []
        handler = CaptureHandler(captured)
        with configured_logger(torchsim_logger, handler=handler):
            with torchsim_output_capture(carriage_return_rate_limit_s=0.0):
                if to_stderr:
                    print(message, file=sys.stderr)
                else:
                    print(message)

            assert len(captured) == 1
            record = captured[0]
            assert record.levelno == expected_level
            assert record.name == "metalsurfer.torchsim"
            assert record.getMessage() == message

    def test_torchsim_output_capture_coalesces_carriage_returns(self):
        torchsim_logger = logging.getLogger("metalsurfer.torchsim")

        captured: list[logging.LogRecord] = []
        handler = CaptureHandler(captured)
        with configured_logger(torchsim_logger, handler=handler):
            # Very large rate limit: only the final newline-terminated line
            # should be emitted.
            with torchsim_output_capture(carriage_return_rate_limit_s=9999.0):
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

        monkeypatch.setattr(
            "metalsurfer._logging._LogStreamToLogger",
            _FlakyStream,
        )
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
        assert hasattr(record, "ctx_prefix")
        assert "molecule=water" in record.ctx_prefix
