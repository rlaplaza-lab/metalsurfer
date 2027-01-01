# Metalsurfer: core system

One-page mental model for developers.

Install / demos: [`README.md`](README.md), [`examples/`](examples/). Field knobs:
[configuration](https://metalsurfer.readthedocs.io/en/latest/guides/configuration.html).
YAML campaigns:
[yaml_campaigns](https://metalsurfer.readthedocs.io/en/latest/guides/yaml_campaigns.html).
Full mechanics:
[architecture](https://metalsurfer.readthedocs.io/en/latest/guides/architecture.html).

## What it does

Metalsurfer takes a material (the *substrate*) and a list of molecules, finds
candidate surface/pore binding sites, builds 3D initial poses, batch-relaxes
them with a machine-learned interatomic potential (MLIP), and keeps the best
unique survivors. In saturation mode it repeats that loop to grow coverage
until adsorption stops being favorable.

Adsorption energy is always defined the same way:

```text
E_ads = E_adslab - E_slab - E_molecule
```

A negative `E_ads` means favorable binding. Coverage mode ranks and stops on
`Ω = E_ads − k_B T ln(a · p / p°)` (terminating when `Ω >= 0`; SATP defaults
make `Ω == E_ads`).

## How to enter

| Want                         | Call                                                       |
|------------------------------|------------------------------------------------------------|
| Screen many molecules        | `run_adsorption` / `run_adsorption_bo`                     |
| Grow coverage on one surface | `run_saturation` / `run_saturation_bo`                     |
| YAML campaign                | `load_campaign_yaml` + `run_campaign`                      |
| Build/load the surface first | `prepare_substrate` (also `surface_prep.prepare_substrate`) |

BO vs non-BO is chosen by the entry point (`run_*_bo` or YAML
`campaign: *_bo`); config holds only nested hyperparameters (`config.bo` /
`config.bo.transfer`, flat `bo_*` keys are rejected). Campaign APIs require a
prepared `Substrate` (bare ASE `Atoms` are rejected), with `material_type`
(`slab`, `nanoparticle`, or `porous`) validated against ASE PBC
(`[T,T,F]`, `[F,F,F]`, or `[T,T,T]`). `surface_type` is only the results folder
label; freeze constraints are set during prep, not on campaign kwargs.

## 1. The pipeline, end to end

```mermaid
flowchart LR
  prep[Prepare substrate] --> ref[Compute reference energies]
  ref --> conf[Generate conformers]
  conf --> sites[Find candidate sites]
  sites --> pose[Choose orientation + height for each site]
  pose --> relax[Batch-relax with MLIP]
  relax --> filter[Filter survivors]
  filter --> out[Report best E_ads]
  filter -. saturation only .-> sites
```

1. **Prepare the substrate.** Build or load a slab, nanoparticle, or porous
   framework, equilibrate via TorchSim `ts.optimize()` (by default), enforce
   `material_type`-matched PBC, and attach ASE `FixAtoms`.
2. **Compute reference energies.** Compute `E_slab` and `E_molecule`, and cache
   each molecule's pre-optimized conformer pack on
   `ReferenceEnergies.conformer_packs`.
3. **Generate conformers.** Sample 3D molecular conformers once; placement
   reuses these pre-relaxed shapes.
4. **Find candidate sites.** Enumerate contact sites (`atop`, `bridge`,
   `hollow`, and porous `pore` voids) on the bare substrate geometry, cluster
   duplicates by `env_fingerprint`, and apply spglib symmetry reduction on
   clean bare surfaces.
5. **Build placements.** Pair sites and conformers with orientations,
   contact-solved heights, validation, and automatic distance/clash recovery
   into a seeded, stratified batch (or BO acquisition batch).
6. **Relax.** Batch-relax all candidate adslabs with TorchSim 0.8+
   `ts.optimize()` (`InFlightAutoBatcher`) using FairChem UMA (default
   `uma-s-1p2` / `oc25`, dispersion off).
7. **Filter and keep the best.** Drop unconverged, desorbed, or
   topology-broken runs, deduplicate symmetry/translation-equivalent relaxed
   poses, and report the lowest `E_ads` per unique structure. In saturation
   mode, commit the step winner(s) onto the slab, refresh `E_slab`, and loop
   back to step 4 until `Ω >= 0` or no valid sites remain.

## 2. The three views that matter

Almost every packing or coverage bug traces back to one of three distinctions
the code keeps deliberately separate:

1. **Substrate vs covered slab**
   Site catalogs and distance checks against the surface use a *substrate-only*
   view (the bare atoms, `slab_for_sites`). Relaxation and checks between
   already-placed molecules use the *full* slab (earlier adsorbates appended as
   a suffix). Mixing these two views is the classic source of "ghost" overlaps.

2. **Spec vs pose**
   A `PlacementSpec` is a discrete *instruction slot*: "conformer 3, site 7,
   tilt 30°, azimuth 90°". Turning that slot into actual xyz coordinates yields
   a `PlacementDescriptor`, also called the *pose*. The machine-learning features
   and the Bayesian optimizer see only absolute xyz plus a rotation
   (quaternion) — never the site index or the orientation label. CSV exports
   default to those pose features plus labels; set
   `export_placement_provenance=True` to also record the pre-relaxation
   *intent* (which site and orientation were chosen), which is not necessarily
   the final binding mode after relaxation.

3. **Prep freeze vs adsorption freeze**
   During surface preparation the bare substrate may be allowed to equilibrate
   (`slab_relaxation_mode`). During adsorbate relaxation, the substrate atoms
   that are frozen come from ASE `FixAtoms` attached back at prep time and are
   preserved on relaxed `Atoms` and saturation outputs (`final_slab_atoms` and
   VASP `POSCAR`). In saturation the original substrate length is preserved so
   newly added adsorbate atoms are free to move.

## Where the detail lives

All detailed mechanics and field tables live in Sphinx docs (not duplicated here):

| Topic | Doc |
|-------|-----|
| Architecture overview & API layers | [Architecture](https://metalsurfer.readthedocs.io/en/latest/guides/architecture.html) (`docs/guides/architecture.rst`) |
| Site detection, clustering, symmetry, placement, recovery & dissociative pairs | [Sites & placement](https://metalsurfer.readthedocs.io/en/latest/guides/architecture_sites_placement.html) (`docs/guides/architecture_sites_placement.rst`) |
| TorchSim relaxation, BO surrogates, transfer & saturation modes | [Relaxation, BO & saturation](https://metalsurfer.readthedocs.io/en/latest/guides/architecture_relaxation_bo.html) (`docs/guides/architecture_relaxation_bo.rst`) |
| Validation, deduplication, outputs & AdsorbML/BOSS comparison | [Validation & outputs](https://metalsurfer.readthedocs.io/en/latest/guides/architecture_outputs.html) (`docs/guides/architecture_outputs.rst`) |
| `AdsorptionConfig` recipes, UMA/D3, logging & gotchas | [Configuration](https://metalsurfer.readthedocs.io/en/latest/guides/configuration.html) (`docs/guides/configuration.rst`) |
| Prep, freeze, resize, alloys & adatoms | [Surface engineering](https://metalsurfer.readthedocs.io/en/latest/guides/surface_engineering.html) (`docs/guides/surface_engineering.rst`) |
| YAML schema, limitations & demo files | [YAML campaigns](https://metalsurfer.readthedocs.io/en/latest/guides/yaml_campaigns.html) (`docs/guides/yaml_campaigns.rst`) |
| Field & API reference | [API: config](https://metalsurfer.readthedocs.io/en/latest/api/config.html) (`docs/api/config.rst`) · [API: campaigns](https://metalsurfer.readthedocs.io/en/latest/api/campaigns.html) · [API: surface_prep](https://metalsurfer.readthedocs.io/en/latest/api/surface_prep.html) |
| Tests, CI & release | [Development](https://metalsurfer.readthedocs.io/en/latest/guides/development.html) (`docs/guides/development.rst`) |

Python **3.12+**. Core deps: `numpy`, `ase`, `pandas`, `rdkit`, `scipy`,
`scikit-learn`, `spglib`. Optional MLIP stack: `torch`, `torch-sim-atomistic`,
FairChem/UMA.
