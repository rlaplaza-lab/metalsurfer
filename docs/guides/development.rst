Development
=============

Setup
-----

Install the library from :doc:`quickstart` (PyPI, editable, and the MLIP extra).
This page only adds the developer extra.

Developer tooling (ruff, mypy, vulture, pytest, coverage), which is what CI's
lint and quick-test jobs install:

.. code-block:: bash

   pip install -e ".[dev]"

For TorchSim/FairChem-backed relaxation plus those tools:

.. code-block:: bash

   pip install -e ".[mlip,dev]"

Linting
-------

Ruff enforces style (pycodestyle, pyflakes), import sorting, bugbear checks,
pyupgrade modernizations, simplifications, and a small de-slop set (commented-out
code, stale ``noqa`` comments, and similar).

.. code-block:: bash

   ruff check .
   ruff format --check .    # use ``ruff format .`` to apply formatting

Per-file pydocstyle (``D``) ignores for scripts, examples, and tests are listed
under ``[tool.ruff.lint.per-file-ignores]`` in ``pyproject.toml``.

Vulture checks for dead code across ``src/metalsurfer`` and ``tests/``:

.. code-block:: bash

   vulture --min-confidence 80 src/metalsurfer tests/

Type checking
-------------

Mypy is configured in ``pyproject.toml`` and run on the library only:

.. code-block:: bash

   mypy src/metalsurfer

RDKit wheels ship a broken ``rdkit-stubs/`` tree; delete it from site-packages
before mypy (CI does this). Only ``src/metalsurfer`` is type-checked.

Logging
-------

Call ``configure_logging()`` at the start of driver scripts. The library uses
structured context (``molecule``, ``surface_type``, ``placement_id``, ``seed``)
via ``log_context`` in screening and saturation workflows.

Environment overrides:

- ``METALSURFER_LOG_LEVEL`` (default: ``INFO``)
- ``TORCHSIM_LOG_LEVEL`` (default: ``WARNING``)

By default, INFO logs go to **stdout** so HPC schedulers capture progress in
``.out`` files. TorchSim stdout/stderr during relaxation is routed through
``torchsim_output_capture``.

Tests
-----

Three suites (``quick`` / ``cpu`` / ``gpu`` are applied automatically in
``tests/conftest.py``). Activate the ``metalsurfer`` conda env (or any env with
``pip install -e ".[mlip,dev]"``) from the repo root:

.. code-block:: bash

   python -m pytest tests/ -m quick --cov=src/metalsurfer --tb=short -v   # CI default
   python -m pytest tests/ -m cpu --tb=short -v                           # full CPU
   python -m pytest tests/ -m dependency_behavior --tb=short -v           # isolated import guards
   python -m pytest tests/ -m gpu --tb=short -v                           # CUDA + [mlip]
   ./scripts/run_gpu_tests.sh                                             # GPU, VRAM-safe
   METALSURFER_GPU_MODE=smoke ./scripts/run_gpu_tests.sh                  # short GPU subset
   ./scripts/run_all_tests.sh                                             # all phases

Pyridone pair and trimer checks are marked ``slow``. They assemble the joint
configs a run would screen, so they run in the CPU phase and not in ``quick``.

Edge-chemistry tests (oleic, pyridone, PMe\ :sub:`3`) pin exact counts read
from the snapshots in ``tests/data/edge_placements``. Any change to site
detection, placement policy, or pose heights must refresh them:

.. code-block:: bash

   PYTHONPATH=. python tests/edge_placement_snapshots.py

The ``slow`` test ``test_committed_edge_snapshots_match_current_code`` in
``tests/test_edge_chemistry_coverage.py`` regenerates every snapshot and fails,
naming the stale files, when the committed fixtures no longer match the code.

Offline CPU MLIP tests (``cpu and mlip and not hf_model``) need
``pip install -e ".[mlip]"`` and always run in ``test-mlip-cpu``. Gated UMA
CPU tests (``cpu and mlip and hf_model``) additionally require a HuggingFace
token and run in ``test-mlip-cpu`` when ``HF_TOKEN`` is set. GPU tests run
locally via ``./scripts/run_gpu_tests.sh``
(or ``METALSURFER_GPU_MODE=smoke`` for the short subset) and on Kaggle via the
``kaggle-gpu.yml`` workflow (``KAGGLE_API_TOKEN`` + ``HF_TOKEN`` secrets).

CI parity
---------

+----------------------------------+------------------------------------------+
| Local command                    | GitHub Actions job                       |
+==================================+==========================================+
| ``ruff check .``                 | ``lint``                                 |
| ``ruff format --check .``        | ``lint``                                 |
| ``mypy src/metalsurfer``         | ``lint``                                 |
| ``vulture --min-confidence 80``  | ``lint``                                 |
| ``python -m build`` + ``twine``  | ``lint`` (wheel + ``[mlip]`` resolution) |
| ``pytest -m quick`` + coverage   | ``test-quick`` (Py 3.12–3.14 + check)    |
| ``pytest -m slow``               | ``test-slow`` (``slow.yml``, weekly/     |
|                                  | manual dispatch)                         |
| ``pytest -m dependency_behavior``| ``test-dependency-behavior``             |
| ``pytest -m "cpu and mlip"``     | ``test-mlip-cpu`` (offline always;       |
|                                  | ``hf_model`` gated on ``HF_TOKEN``)      |
| ``cd docs && make html``         | ``docs`` (Sphinx ``-W --keep-going``,    |
|                                  | ``sphinx-lint``, linkcheck)              |
| ``./scripts/run_gpu_tests.sh``   | ``kaggle-gpu`` (Kaggle T4; smoke Tue,    |
| ``METALSURFER_GPU_MODE=smoke``   | full Sat; examples manual dispatch)      |
| ``./scripts/run_all_examples.sh``| ``kaggle-gpu`` mode=examples (manual)    |
+----------------------------------+------------------------------------------+

Kaggle GPU CI
-------------

``kaggle-gpu.yml`` (needs ``KAGGLE_API_TOKEN`` + ``HF_TOKEN``): weekly
**smoke** (Tue 03:17 UTC) and **full** (Sat 03:23 UTC) GPU suites, or manual
sharded **examples** (``scripts/run_all_examples.sh`` across ``core``,
``rutile``, and ``camphor`` shards, ``max-parallel: 1``). Runs use ephemeral
per-run slugs, verify bundle ``RUN_STAMP`` / exit-code markers, and cancel
active remote kernels on timeout or cancellation.

Documentation
-------------

Install docs extras, then build HTML (Sphinx + Furo). ``make html`` defaults to
the same ``-W --keep-going`` flags as CI and Read the Docs
(``fail_on_warning: true``)::

   pip install -e ".[docs]"
   cd docs
   make html
   sphinx-lint .
   sphinx-build -b linkcheck -W --keep-going . _build/linkcheck

Keep ``docs/requirements.txt`` in lockstep with the ``[docs]`` extra in
``pyproject.toml`` (RTD installs the requirements file; a docs test asserts
they match).

Config / public-API / YAML key drift is gated by
``pytest tests/test_docs_drift.py`` (part of the quick suite).

Fixing failures
---------------

- **Ruff:** run ``ruff check . --fix`` for auto-fixable rules, then ``ruff format .``.
- **Mypy:** read the error code (e.g. ``[arg-type]``) and fix the annotation or add a
  targeted ignore only when third-party stubs are missing.
- **Coverage:** the gate is ``fail_under`` in ``.coveragerc`` on ``src/metalsurfer``;
  add tests for new branches rather than lowering the threshold.

Publishing
----------

Release builds are uploaded manually via the **Publish to PyPI** GitHub Actions
workflow (``workflow_dispatch``).

1. Bump ``__version__`` in ``src/metalsurfer/_version.py``
   (``pyproject.toml`` and ``docs/conf.py`` read it dynamically).
2. Merge to ``main`` and wait for CI to pass.
3. On PyPI (and TestPyPI if used), configure a **trusted publisher** for this repo:
   owner ``rlaplaza-lab``, repository ``metalsurfer``, workflow
   ``publish-pypi.yml``, environment ``pypi`` or ``testpypi``.
4. In GitHub, create matching **environments** (``pypi``, ``testpypi``) if you want
   release approvals.
5. Actions → **Publish to PyPI** → Run workflow → choose target → type ``publish``.

The workflow builds with ``python -m build``, runs ``twine check`` and
``check_packaging_resolution.py --wheel-dir dist``, and uploads via OIDC
trusted publishing (no long-lived API token required when configured).
