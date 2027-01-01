Outputs, Durability, and ML Schema
==================================

Results directory layout, locking and rerun cleanup semantics, and the ML
Schema 4.0 pose contract. See :doc:`architecture` for overall flow and
:doc:`../api/models` for typed dataclass definitions.

Results directory layout
------------------------

Campaign outputs live under ``results_{surface_type}/`` (see
:func:`~metalsurfer.results_dir_for`). Writers and CSV builders share canonical
paths through ``metalsurfer.result_paths`` (directory helpers such as
``molecule_all_xyz_dir`` / ``saturation_xyz_dir`` and leaf names such as
``conformer_xyz_name``, ``step_placements_dirname``, and
``FINAL_SATURATED_SLAB_XYZ``). Result-object export helpers (``to_row``,
``to_rows``, ``format_completion``) live on the typed result classes.

.. list-table:: Generated artifacts under ``results_{surface_type}/``
   :header-rows: 1
   :widths: 34 66

   * - Path
     - Contents
   * - ``adsorption_energies_detailed.csv`` / ``adsorption_energy_summary.csv``
     - Per-placement and per-molecule binding screening results.
   * - ``saturation_summary.csv`` / ``saturation_details.csv``
     - Per-step saturation coverage trajectory and winner details.
   * - ``saturation_placements_detailed.csv`` & ``step_{NNN}_placements/``
     - All step placements when ``saturation_save_all_placements=True``
       (default); single- and multi-molecule rows emit aligned
       ``bo_transfer_*`` columns. Multi-molecule labels
       (``saturation_molecule_label``) sort species canonically, escape
       ``~`` / ``_``, and hash-truncate with ``~h<16hex>`` at 180 UTF-8 bytes
       (within ``validate_safe_path_label``'s 200-byte cap).
   * - ``xyz_structures/``
     - Relaxed structures, plus optional ``sites_plugin*.xyz`` /
       ``sites_final*.xyz`` (``sites_plugin_{label}_stepNNN.xyz`` /
       ``sites_final_{label}_stepNNN.xyz`` in saturation) when
       ``debug_write_sites=True`` and ``initial_*.xyz`` /
       ``stepNN_*initial_*.xyz`` when ``debug_write_initial_placements=True``.
   * - ``vasp_inputs/``
     - Optional VASP ``POSCAR`` / ``INCAR`` / ``KPOINTS`` bundles when
       ``write_vasp_inputs=True``.
   * - ``run_metadata.json``
     - Strict RFC 8259 JSON run provenance, configs, counts, and timings.
   * - ``.metalsurfer.lock``
     - POSIX ``flock`` sidecar (listed in ``.gitignore``).

Durability and rerun cleanup
----------------------------

- **Locking & atomic persistence** — ``.metalsurfer.lock`` serializes
  read-modify-write CSV/metadata merges and multi-file saturation-step XYZ
  updates across threads and processes via POSIX ``flock`` (falling back to
  in-process locking on unsupported filesystems). Atomic writers ``fsync`` both
  the temporary file and its parent directory before/after ``os.replace``.
- **Skip-existing and context-hash conflict check** — with
  ``skip_existing=True``, already-present molecules are skipped only after
  validating ``context_hash`` against existing CSVs; mismatched settings raise
  ``ValueError`` (use a distinct ``surface_type`` or ``skip_existing=False``).
- **CSV row pruning** — re-running with ``skip_existing=False`` (including
  zero-result reruns) prunes stale rows for re-screened molecules via
  ``save_summary_results(..., prune_keys=...)`` while preserving untouched
  molecules.
- **Scoped generated-artifact pruning** — rewriting placement or saturation
  artifacts regex-prunes superseded generated files (``conformer_*.xyz``,
  ``conformer_*_adsorbate.xyz``, saturation ``step_*`` XYZ /
  ``step_*_placements/``, and generated VASP ``POSCAR`` / ``INCAR`` /
  ``KPOINTS``) while preserving user or external DFT files (e.g. ``OUTCAR``,
  ``POTCAR``).
- **Metadata merge semantics** (``run_metadata.json``) — serialized as strict RFC 8259
  JSON (``allow_nan=False``; converts ``np.generic`` and ``os.PathLike``, while
  non-JSON-serializable objects raise ``TypeError``). Records ``timestamp``,
  ``surface_type``, as-authored ``config`` (callables omitted),
  ``placement_filter_set``, optional campaign fields (canonical ``campaign``
  kind ``"adsorption"`` / ``"adsorption_bo"`` / ``"saturation"`` /
  ``"saturation_bo"``, ``molecules``, ``n_molecules``, ``n_saturation_runs`` on
  direct ``save_saturation_results`` writes, ``resolved_configs`` for autotuned
  saturation configs), and ``input`` / ``results`` / ``timing`` blocks
  (``results.total_configurations`` and ``n_configurations`` count post-filter
  survivors). Repeated writes merge nested dicts recursively, except:

  - ``config`` uses atomic replace/delete (non-``None`` replaces wholesale;
    ``None`` deletes the key).
  - ``resolved_configs`` shallow-merges top-level molecule keys (replacing
    updated molecules wholesale while preserving untouched molecules, leaving
    prior saturation ``resolved_configs`` intact when a binding campaign shares
    the directory, and deleting the key only when ``None`` is passed
    explicitly).

ML Schema 4.0
-------------

The surrogate and dataset layer consume **resolved absolute geometry**, never
discrete site IDs:

- **8 numeric features** (``extract_descriptor_features``) — ``x``, ``y``,
  ``z`` (from ``x_abs``, ``y_abs``, ``z_abs``), ``conformer_index``, and unit
  quaternion ``quat_w``, ``quat_x``, ``quat_y``, ``quat_z``. Discrete slot
  fields (``site_index``, ``site_type``, ``hollow_order``,
  ``orientation_type``, tilts/azimuths, ``z_fraction``, ``face_flip``,
  ``fragment_positions``) are excluded from the feature vector.
- **Lean vs rich CSV** — campaign CSVs are **lean by default** (8 pose features
  + energies/labels + ``context_hash``). Setting
  ``export_placement_provenance=True`` adds pre-relax ``initial_*`` provenance
  (site, orientation, ``initial_fragment_positions``, …) and full ``ctx_*``
  settings. Provenance describes the *started* placement intent, not the final
  relaxed geometry (relaxed structures live in XYZ/POSCAR; ``distance`` and
  energies are post-relax).
- **Contracts & utilities** — ``ml/schema.py`` enforces ``SCHEMA_VERSION``
  **4.0** (validated by ``extract_features_from_dataset`` when
  ``schema_version`` is present) and defines
  :class:`~metalsurfer.ml.schema.ComputationContext` (hashed into
  ``context_hash``). :class:`~metalsurfer.models.PlacementPose` (replayed by
  ``generate_placement_from_pose``) rejects ``orientation_type="dissociative"``
  at construction time; :class:`~metalsurfer.models.PlacementDescriptor` holds
  pose coordinates plus optional provenance/fragments. Shared numeric defaults
  live in ``_numeric_defaults.py``.
