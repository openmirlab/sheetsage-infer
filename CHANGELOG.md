# Changelog

## Unreleased — distribution policy

- Point the seven unchanged SheetSage V1 handcrafted v0.2 assets to the public, commit-pinned OpenMIRLab HF mirror; preserve checksum verification and legacy URL/cache behavior. V2 is unaffected and model weights remain CC BY-NC-SA 3.0.

- Reorder the README to credit the SheetSage1/2 authors before package details, put installation before Quick Start, and make the current inference scope and support path explicit.
- Stop publishing new versions to PyPI; GitHub source is the maintained installation channel. GitHub release CI continues to run verification and build checks.

All notable changes to this project are documented here. Format loosely
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Shared `SheetSageTranscriber`/`transcribe` interface with typed model options,
  versioned JSON/MIDI results, native result preservation and explicit capability
  discovery. SheetSage2 structure is a first-class timed field and supports
  structure-only prompts; SheetSage1 reports it as unsupported. Shared times use
  the source-audio clock and notes retain raw predicted pitch. Legacy APIs and
  native rendering remain unchanged.

- SheetSage2 session and one-shot transcription API, with complete
  upstream ABC/MIDI/event results, pinned SHA-256-verified
  runtime code/weights, configurable caches and offline local directories.
  Upstream source is not redistributed; its code licensing remains unresolved.
  Transformers 5 is excluded because the pinned implementation requires the
  removed BART `embed_tokens` constructor argument. SheetSage1 behavior is unchanged.

### Changed

- Include both SheetSage backends in the default installation and remove the
  SheetSage2 experimental label. Keep `[sheetsage2]` as an empty compatibility
  extra; imports, model loading and weight downloads remain lazy.

- Refresh the previously stale lockfile against the existing Git dependency
  pins: Jukebox now resolves to its declared Torch >=2.13 floor. CPU delivery
  checks install both Torch and torchaudio from the CPU index and exercise the
  SheetSage2 backend's import/dependency contracts without downloading models.

- Remove checked-in HookTheory dataset copies and generated transcriptions. The
  repository-only transcription example now downloads its test segments through
  the checksum-verified dataset helper when invoked.

- Gate delivery on Python 3.10–3.12 fresh CPU installs, contract tests, wheel-from-sdist and
  installed-byte checks; publishing depends on this matrix. Add explicit cached portable CPU
  verification with exact decoded outputs and float diagnostics, retaining exact baseline replay.
  Hosted model coverage remains unavailable until access to the seven configured handcrafted
  assets is resolved (unauthenticated S3 403 / Hugging Face 401); no cache or weights are published.

- Build with Hatchling and a single `sheetsage/__about__.py` version owner, exported as
  `sheetsage.__version__`. Preserve runtime/assets and dataset exclusions in wheel and sdist;
  ship verification tools and immutable derived fixtures in the source archive.

- Remove HookTheory/RWC training and evaluation dataset tags from the installed asset API
  and CLI. Their unchanged catalogs and checksum-verified helper now serve repository-only
  examples and are excluded from both source and wheel distributions. Model/test asset
  tags and inference outputs remain unchanged, verified against a committed real/silence
  CPU baseline with all returned intermediate fields.

### Fixed

- Snapshot SheetSage2 checkpoint provenance at construction so later manifest
  changes cannot corrupt result metadata. Preserve independent fields when
  native event/rhythm containers are malformed.
- Keep long shared MIDI exports readable with adaptive tick resolution and an
  exact encoding tempo. Compare NumPy dtype and shape as well as values in
  integration verification.

- Make session failures and releases observable as `failed` and `released`. Failed or
  interrupted loads clear session-owned references and can retry; successful loads remain
  reusable. Preserve terminal, idempotent close/context exit and exact CPU inference outputs.

- **DBN decoding uses the exact Viterbi accelerator when available.** The beat-tracking consumer
  forwards `fast_viterbi=True` only to madmom-infer processors whose constructor explicitly
  supports it, while retaining the legacy constructor and decoded output for 0.2.0-compatible
  installations.

- **Handcrafted checkpoints now have a HuggingFace fallback.** `sheetsage.s3.amazonaws.com`
  (the `url` leg for all seven `SHEETSAGE_V02_HANDCRAFTED_*` artifacts) now returns HTTP 403 for
  every file, matching #44/#45/#31 upstream. `retrieve_asset` already falls back to
  `huggingface_repo`/`huggingface_filename` when the URL leg fails — the jukebox artifacts have
  carried this since the last release, the handcrafted ones never did. All seven now point at a
  mirror with byte-identical, checksum-verified copies of the original files (verified against
  every `integrity_digest` already in this file).
- **The HuggingFace fallback leg was unreachable.** `_download_from_huggingface` imports
  `huggingface_hub` at call time, but this package never declared it as a dependency, so the
  fallback above raised `ImportError` instead of running -- found while verifying the fix above
  end to end. Added `huggingface-hub>=0.20.0` to `dependencies`.
- **Legacy manifest drifted out of sync with the HuggingFace-fallback fix above.**
  `sheetsage/assets/sheetsage.json` (the pre-`checkpoints.toml` manifest kept only for
  `test_checkpoint_catalog_preserves_legacy_resolver_legs`'s consistency check, not read at
  runtime) never got the `huggingface_repo`/`huggingface_filename` fields the two fixes above
  added to `checkpoints.toml` for the seven handcrafted artifacts, so that test started failing
  on this branch. Added the matching fields to the legacy manifest; no runtime behavior change
  (`_ASSETS` is built from `checkpoints.toml` alone).

### Added

- **Explicit device and reusable session contract.** `sheetsage()`, `SheetSageSession`, and
  the CLI accept `auto`, `cpu`, `cuda`, and `cuda:N`; `auto` resolves explicitly and invalid or
  unavailable explicit CUDA now raises. Legacy one-shot/CLI calls retain CPU handcrafted and CUDA
  Jukebox defaults, while new sessions default to `auto`. Sessions construct their extractor and transducers once,
  reuse them across `infer()` calls, and release resident memory without removing checkpoints.
  `cache_info()` now reports the same asset paths used by loading. Jukebox CUDA OOM no longer
  silently falls back to CPU.
- **Runtime checkpoint catalog.** Packaged `sheetsage/config/checkpoints.toml` is now the
  source of truth for all SheetSage assets, preserving URL and HuggingFace fallback legs with
  license/provenance, revision, and update metadata. It retains every legacy digest with an
  explicit algorithm: SHA-1 for CFG assets and SHA-256 for models, moments, and STEP artifacts.

- **`sheetsage.assets.get_asset_checksum(tag)`.** `get_asset_tags()` only ever exposed the set
  of tag names, never the checksum each one resolves to, so a downstream caller that needs to
  publish a checkpoint's identity (for example Phonon's provider wrapper reporting real device +
  per-model observability) had no public way to read it without reaching into the private
  `_ASSETS` dict. Raises `ValueError` for an unknown tag.

## [0.2.1] - 2026-07-12

### Changed

- **Package renamed: `openmirlab-sheetsage-infer` -> `sheetsage-infer`.** The PyPI name
  `sheetsage-infer` was free and the org's trusted-publisher config was moved to it in the same
  change window (see `pyproject.toml`'s `[project.urls]` and the constitution's packaging
  article). `openmirlab-sheetsage-infer` is deprecated as of this release and will not receive
  further updates. The import name is unchanged (`import sheetsage`).
- **`madmom` replaced by [`madmom-infer`](https://pypi.org/project/madmom-infer/).** The bare
  `madmom` PyPI dependency (broken 0.16.1 release) plus its `[tool.uv.sources]` git-HEAD pin are
  gone; `sheetsage/beat_track.py` now depends on plain, `pip install`-able `madmom-infer>=0.1.0`.
  This also changes *how* it's called: the original `madmom` package installed a
  `DBNDownBeatTracker` console script that `beat_track.py` invoked via `subprocess`;
  `madmom-infer` is a pure-Python/numpy library with no console script, so `beat_track.py` now
  calls its Python API directly (`RNNDownBeatProcessor` + `DBNDownBeatTrackingProcessor`).
  Verified bit-identical against real upstream `madmom` (git HEAD) on the bundled `TEST_WAV`
  asset: same beat times, same first-downbeat index, same detected beats-per-bar. One gap
  bridged in the process: `madmom-infer` has no ffmpeg-backed resampler, so non-44.1kHz audio is
  now resampled with `librosa` before being handed to it (not bit-identical to `madmom`'s ffmpeg
  resample, but avoids a hard crash on non-44.1kHz input where `madmom-infer` would otherwise
  raise `NotImplementedError`; doesn't affect `TEST_WAV`, which is 44.1kHz native).
- `.github/workflows/publish.yml` no longer needs the `numpy`+`cython`-first,
  `--no-build-isolation` git-`madmom` install dance -- `pip install -e ".[dev]"` alone now
  resolves every dependency from PyPI.
- README/CLAUDE.md: removed the `madmom` install-workaround sections entirely (plain
  `pip install` / `uv add` now just works); added the rename notice above.

### Fixed

- **`tests/test_lead_sheet_regression.py`'s fixture was recorded against a silently-degraded
  path, not real madmom DBN tracking.** Investigating why this test's output changed after the
  swap surfaced that the *previously recorded* fixture (0.2.0) matches this project's own
  `librosa` beat-tracking **fallback** exactly (3/4 time, tempo 120, first-downbeat assumed at
  index 0 -- `_librosa_fallback`'s documented behavior), not the DBN's real detection for this
  audio (4/4 time, tempo 170, first downbeat at index 3 -- confirmed against real upstream
  `madmom` git HEAD, byte-for-byte identical beat times to the new `madmom-infer` path). In
  other words: whatever environment recorded the 0.2.0 fixture never actually exercised the
  advertised premium madmom DBN path -- it silently fell back to the librosa heuristic tracker
  the whole time, and the regression test was unknowingly pinning that degraded output. The
  fixture (`tests/fixtures/lead_sheet_test_wav_ref.ly`) is re-recorded against the now-working
  `madmom-infer` DBN path; `tests/_env_fixtures.py`'s environment fingerprint now also records
  `madmom_infer`'s version so a future madmom-infer release that shifts its DBN decode
  invalidates (skips, not silently passes) this fixture the same way a torch/numpy bump does.

### Removed

- Google Colab quickstart notebook (`examples/sheetsage_infer_colab.ipynb`) --
  maintaining a separate notebook environment alongside the PyPI package was
  more upkeep than the audience justified. No README/docs referenced it.

### Internal

- Split `infer.py`'s pipeline steps into `sheetsage/pipeline/` -- no behavior change. The four
  enums and module-level constants moved to `sheetsage/pipeline/types.py`; the private `_*`
  step helpers (`_init_extractor`, `_init_model`, `_closest_idx`, `_beat_tracking_with_hints`,
  `_split_into_chunks`, `_extract_features`, `_transcribe_chunks`, `_format_lead_sheet`) moved
  to `sheetsage/pipeline/steps.py`, verbatim. `infer.py` now keeps only the public `sheetsage()`
  function and the `main()` CLI, and re-exports every moved name so existing imports from
  `sheetsage.infer` keep working unchanged.

## [0.2.0] - 2026-07-11

### Fixed

- **`use_jukebox=True` was broken.** The vendored `sheetsage/representations/
  jukebox_modules/` fork was missing its `data/` submodule (`labels.py`,
  `text_processor.py`, `artist_genre_processor.py`), so any call that built
  Jukebox's prior stack (i.e. every real use of the Jukebox feature path)
  crashed with `ModuleNotFoundError: No module named 'jukebox_modules.data'`.
  This was hit unconditionally, not on an edge case.
- Along the way, uncovered and worked around a real bug in the
  `jukebox_infer` package that the fix above now depends on:
  `RangeEmbedding.__init__` stores `n_time` without casting it to `int`;
  arithmetic upstream in `make_vqvae` taints it as `numpy.float64`, and
  `RangeEmbedding.forward`'s `t.arange(...).view(1, n_time)` then raises
  `TypeError` because `torch.Tensor.view` rejects `numpy.float64`. Worked
  around locally in `sheetsage/representations/jukebox.py` via a small,
  documented monkeypatch (the vendored fork had independently discovered
  and fixed the same bug by casting to `int`); the proper fix belongs
  upstream in `jukebox_infer`.

### Changed

- **Replaced the vendored Jukebox fork with the real `jukebox_infer`
  package.** `sheetsage/representations/jukebox_modules/` (~5.4k LOC,
  loaded via a `sys.path.insert` hack) is gone; `sheetsage/representations/
  jukebox.py` now imports `jukebox_infer` directly. `jukebox-infer` was
  already declared as a pyproject dependency but nothing imported it before
  this change -- it was dead weight next to the vendored duplicate.
  Verified: the CPU (handcrafted-features) lead-sheet output is
  byte-identical before/after (untouched code path); the GPU (Jukebox)
  path could not be compared byte-for-byte because it did not previously
  produce output at all (see Fixed above) -- post-swap it now runs to
  completion and produces finite, plausibly-ranged fp16 activations.
- Diffed every vendored file against `jukebox_infer` 0.1.1 file-by-file
  before swapping: all core inference-path files (`hparams.py`,
  `utils/*.py`, `prior/*.py`, `transformer/*.py`, `vqvae/*.py`) were
  cosmetic-only divergence (black reformatting, quote style, dict-literal
  vs `dict()`), *except* the two real divergences noted above (missing
  `data/` package; the `n_time` int-cast fix) and one dead-code divergence
  in `api.py`/`cli.py` (a generation-oriented API sheetsage never imports).
  `make_models.py` also carried an additive checkpoint-corruption-retry
  feature not present in `jukebox_infer`; deliberately not ported back in
  this pass (exceptional-path robustness, doesn't affect representation
  correctness) -- flagged for a future upstream contribution instead.

### Documentation

- README's Installation section now documents the real install path: a
  bare `pip install openmirlab-sheetsage-infer` resolves `madmom` to the
  broken PyPI 0.16.1 release, so an explicit `pip install git+https://
  github.com/CPJKU/madmom.git` step is required for anyone not using `uv`
  (which already picks up the git pin via `[tool.uv.sources]`).
  `pyproject.toml` now carries inline comments explaining this, plus a
  `TODO` marking the dependency swap to `madmom-infer` (the org's
  maintained replacement) as blocked until it is published to PyPI
  (Phase 1+2 are done locally, not yet released).
- Added `NOTICE` documenting the MIT (code) vs CC BY-NC-SA (downloaded
  weights/HookTheory-derived data, plus madmom's bundled DBN models) split
  that `LICENSE` already asserted but nothing else in the repo explained.
- Added nav-style headers (what it is, what it reads/is read by) to the
  larger load-bearing modules: `infer.py`, `representations/jukebox.py`,
  `utils.py`, `beat_track.py`, `assets.py`.

### Added

- `tests/` did not exist despite README instructing `pytest tests/`. Added:
  import smoke tests (including one asserting the Jukebox path resolves to
  the real `jukebox_infer` package, not a re-appearing vendor fork); a
  bit-exact CPU regression test for `Handcrafted` features against a
  fixture recorded in this environment (skips, not fails, on a
  torch/librosa/numpy/python mismatch -- confirmed necessary: the
  project's own *original* `TEST_MP3_OAFMELSPEC_REF` fixture no longer
  matches under librosa>=0.11, off by ~12.8 max-abs-diff); a discrete
  (LilyPond text) end-to-end lead-sheet regression test on the same
  env-guard convention; and an opt-in GPU smoke test for the Jukebox path
  (`SHEETSAGE_RUN_JUKEBOX_TESTS=1`, skipped by default -- loads a ~5GB
  checkpoint).
- `.github/workflows/publish.yml` now runs `pytest tests/` before building
  the package.
- Removed `sheetsage/representations/__init__bak.py`, an unreferenced
  backup file.
- Removed the stale, unreferenced `requirements.txt` (duplicated
  `pyproject.toml`'s dependency list and had drifted out of sync -- it
  listed neither `madmom` nor `jukebox-infer`, so `pip install -r
  requirements.txt` would have silently produced a broken install).
  `pyproject.toml` is the single source of truth for dependencies.

## [0.1.1] - see prior git history for changes up to this release.
