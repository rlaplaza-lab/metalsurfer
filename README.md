# Metalsurfer

[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/) [![PyPI](https://img.shields.io/pypi/v/metalsurfer.svg)](https://pypi.org/project/metalsurfer/) [![Docs](https://img.shields.io/readthedocs/metalsurfer.svg)](https://metalsurfer.readthedocs.io/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![Metalsurfer Logo](docs/_static/logo_metalsurfer.svg)

Library for adsorption on arbitrary materials (slabs, nanoparticles, and periodic porous frameworks).

Pass any ASE `Atoms` structure after optional prep with `prepare_substrate`, supply adsorbates as SMILES, and run screening, Bayesian placement search, or sequential saturation via the four `run_*` campaign APIs.

**Documentation:** https://metalsurfer.readthedocs.io

## Features

- **Substrate-agnostic** — slabs, nanoparticles, and porous frameworks
- **MLIP relaxation** — TorchSim 0.7+ / FairChem UMA (default `uma-s-1p2` / `oc25`, dispersion off)
- **Automatic sites** — exact rolling-probe wall sites across slabs, nanoparticles, and porous walls plus 3D Voronoi voids in pores; optional fast `topology` / `voronoi` plugins
- **Four campaign modes** — screening, Bayesian screening, saturation, and BO saturation
- **Surface prep** — equilibration, alloys, adatoms, and freeze constraints
- **Reproducible output** — seeded sampling; CSV and XYZ results

The default checkpoint stays `uma-s-1p2` with the `oc25` head and no extra dispersion. Opt-in checkpoints are `uma-s-1p2p1` (same heads, including `oc25`), `uma-s-1p2p1-ft-d4rev` (`omol` only; dispersion is already in the labels), and `uma-s-1p2p1-ft-r2scan` (`omat` only). Set `dispersion="d3"` only for a base `omat` head (PBE-D3) or the r²SCAN fine-tune. `oc25` already includes D3 and refuses a second correction. TorchSim adds that term with `SumModel`, using its own 95 Bohr hard cutoff rather than fairchem's ASE wrapper.

## Install

Requires **Python 3.12 or newer**.

From PyPI (core library; MLIP stack for campaigns):

```bash
pip install metalsurfer
pip install "metalsurfer[mlip]"
```

Editable install from a clone (core dependencies only — library import and CPU-only workflow tests):

```bash
pip install -e .
```

**Running examples, scripts, or any `run_*` campaign requires the MLIP stack:**

```bash
pip install -e ".[mlip]"
```

For TorchSim/FairChem-backed relaxation plus the developer toolchain:

```bash
pip install -e ".[mlip,dev]"
```

See the [installation guide](https://metalsurfer.readthedocs.io/en/latest/guides/quickstart.html#installation) for editable installs and documentation build extras.

## Quick start

```python
from metalsurfer import AdsorptionConfig, prepare_substrate, run_adsorption

config = AdsorptionConfig(seed=42)

substrate = prepare_substrate(
    bulk_id="mp-33",
    miller_indices=(0, 0, 1),
    material_type="slab",
    config=config,
    results_dir="results_Ru0001",
)

result = run_adsorption(
    substrate=substrate,
    molecules=[("C=C", "ethene")],
    config=config,
    surface_type="Ru0001",
)

for summary in result.molecule_summaries:
    print(summary.molecule, summary.best_adsorption_energy)
```

## Workflows

| Goal | Entry point | Documentation |
|------|-------------|---------------|
| Standard screening | `run_adsorption` | [Quick start](https://metalsurfer.readthedocs.io/en/latest/guides/quickstart.html) |
| Bayesian screening | `run_adsorption_bo` | [Quick start — Bayesian](https://metalsurfer.readthedocs.io/en/latest/guides/quickstart.html#bayesian-screening) |
| Sequential saturation | `run_saturation` | [Quick start — Saturation](https://metalsurfer.readthedocs.io/en/latest/guides/quickstart.html#sequential-saturation) |
| BO saturation | `run_saturation_bo` | [Quick start — Saturation](https://metalsurfer.readthedocs.io/en/latest/guides/quickstart.html#sequential-saturation) |
| Substrate preparation | `prepare_substrate` | [Surface engineering](https://metalsurfer.readthedocs.io/en/latest/guides/surface_engineering.html) |
| Configuration options | `AdsorptionConfig` | [Field reference](https://metalsurfer.readthedocs.io/en/latest/api/config.html) · [Configuration guide](https://metalsurfer.readthedocs.io/en/latest/guides/configuration.html) |
| YAML campaign | `load_campaign_yaml` + `run_campaign` | Demo YAMLs in [`examples/`](examples/); production templates in [`scripts/campaigns/`](scripts/campaigns/); `campaign:` is `adsorption` / `adsorption_bo` / `saturation` / `saturation_bo` ([API](https://metalsurfer.readthedocs.io/en/latest/api/campaigns.html)) |

`material_type` is required on the substrate (`slab`, `nanoparticle`, or `porous`) — pass it to `prepare_substrate` / `finalize_substrate` or construct `Substrate(..., material_type=...)`. It must match the ASE PBC mask (`[T,T,F]`, `[F,F,F]`, or `[T,T,T]`). Geometry follows that mask: 2D slabs ignore one face; 3D systems use the whole surface. Campaign APIs take a prepared `Substrate` via `substrate=` (bare `Atoms` are rejected). See the [configuration guide](https://metalsurfer.readthedocs.io/en/latest/guides/configuration.html).

Output is written under `results_{surface_type}/` (XYZ structures, CSV summaries, optional VASP inputs). See [architecture — output structure](https://metalsurfer.readthedocs.io/en/latest/guides/architecture.html#output-structure) for layout details.

## Examples

Runnable scripts in [`examples/`](examples/) (requires `pip install -e ".[mlip]"`):

| Script | `material_type` | Notes |
|--------|-----------------|-------|
| [`examples/ethene_pt12_binding_energy.py`](examples/ethene_pt12_binding_energy.py) | `nanoparticle` | Ethene on a Pt₁₂ cluster |
| [`examples/ethene_ru55_binding_energy.py`](examples/ethene_ru55_binding_energy.py) | `nanoparticle` | Ethene on ASE Ru₅₅ icosahedron |
| [`examples/h2_pt13_binding_energy.py`](examples/h2_pt13_binding_energy.py) | `nanoparticle` | H₂ dissociative adsorption on ASE Pt₁₃ icosahedron |
| [`examples/co2_mof_binding_energy.py`](examples/co2_mof_binding_energy.py) | `porous` | CO₂ in a MOF (RUBTAK01) |
| [`examples/ethene_ru_slab_binding_energy.py`](examples/ethene_ru_slab_binding_energy.py) | `slab` | Ethene on Ru(0001) |
| [`examples/h2_ru_slab_binding_energy.py`](examples/h2_ru_slab_binding_energy.py) | `slab` | H₂ dissociative adsorption (`enable_dissociative_placement` + `skip_topology_check`) |
| [`examples/water_oh_rutile_saturation.py`](examples/water_oh_rutile_saturation.py) | `slab` | Water + OH⁻ competing on rutile TiO₂(110) (multi-molecule + joint n-tuplet saturation) |
| [`examples/camphor_cu111_binding_energy.py`](examples/camphor_cu111_binding_energy.py) | `slab` | Bayesian placement search on literature Cu(111) slab |

Omit `num_placements` in production to autotune to GPU parallel capacity. See [`examples/README.md`](examples/README.md) for how to run them.

## Development

```bash
pip install -e ".[mlip,dev]"
./scripts/run_all_tests.sh             # quick + cpu + gpu
METALSURFER_GPU_MODE=smoke ./scripts/run_gpu_tests.sh  # short GPU subset
ruff check . && ruff format --check . && mypy src/metalsurfer
vulture --min-confidence 80 src/metalsurfer tests/
python -m pytest tests/ -m quick \
  --cov=src/metalsurfer --cov-report=term-missing --tb=short -v
```

CI parity (including Kaggle GPU), coverage gates, and contributor test markers: [development guide](https://metalsurfer.readthedocs.io/en/latest/guides/development.html). Mental model: [`CORE_SYSTEM_EXPLANATION.md`](CORE_SYSTEM_EXPLANATION.md). Full mechanics: [architecture guide](https://metalsurfer.readthedocs.io/en/latest/guides/architecture.html).

---

MIT License — see [`LICENSE`](LICENSE).
