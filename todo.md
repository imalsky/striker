# todo

## Speed campaign (emission first)

The owner closed the emission speed campaign on 2026-12-16: the items below are open ways on, not planned work,
except the cloudy gradient, which was asked for.

Start from notes.md, "Checks and speed at c91d93d" and the entries after it. Each item is a numerics change: a plan,
tests against the JAX path and the forward model, new references. A timing script must state which path ran (CUDA,
Pallas or XLA): a fallback is silent. The plan for the three kernel items is reviewed as one
(`runs/emission_campaign/kernel_features_plan.md`).

- Emission3D's gradient costs 5.6 to 6.1 forward calls on the adjoint kernels (338 ms clear, 487 ms with Doppler),
  against a floor of 59 ms for the launches alone. Open ways to cut it: the adjoints walk each lane twice per
  tile; the limb's reference-row sums cost 6 to 15 % of the limb gradient and could be dropped where the table is
  not smooth (notes.md). Optional accuracy: a compensated running depth in the limb adjoint (+3 % time).
- Emission cases still over 0.1 s a call at production size (notes.md, "Every emission case against 0.1 s a
  call": the matrix at `31f8423`; the Doppler and deck times below are after `1bd7343` and `f187a82`). None is
  proven to need it. A call on the kernels is GPU-bound: the limb's kernel (42 to 46 ms) and the disc's run one
  after the other from 6 ms after the call starts (notes.md, "The limb kernel again"). Ways on, none started:
  - Over on the kernels: clouds with Doppler shifts at phase 0 120 ms, a haze in every layer 123 to 190,
    reflected light with Doppler 128, clouds over a deck with reflected light 137 (EmissionModel); clouds with
    starlight and Doppler 120 (Emission3D). At the limit (97 to 103 ms): clouds with Doppler, clouds at phase
    0, clouds with reflected light, clouds with `'tau=2/3'`, a deck with albedo 0.5, clouds with an opaque deck
    (EmissionModel); clouds with Doppler, clouds at phase 0 and with starlight (Emission3D).
  - (a) The scattering kernel walks every layer under an opaque deck's top with its full step (32 % of the
    deck case's cells, 2.9 times the clear step), though nothing under the deck is seen. A sweep that starts at
    the highest layer whose transmission is exactly 0 would give the same bits where the inputs are finite
    (to check in `thermal_layer` and `star_layer`), but only a deck that scatters has such layers: under an
    absorbing deck the cloud-free form passes exp(-30). Estimate 100 to 75 ms for the deck with albedo 0.5,
    the one case it serves. It would no longer pass on a NaN from under the deck.
  - (b) A stop at the opaque depth in the disc kernels is bounded at 6 to 7 ms (notes.md, "Where a cloudy
    forward call's time goes"): not worth its numerics change alone.
  - (c) The limb with clouds takes 3 to 4 ms more than the clear limb (2 ms of it with cloud fields of 0).
  - (d) Two GPUs, the limb's kernel on one and the disc's on the other: a cloudy call would take about the
    longer of the two (estimate: 60 to 70 ms with clouds and Doppler). Not built; one GPU is the limit
    here. An owner's decision.
  - (e) Why limb blocks of 256 rays are faster with Doppler shifts and 384 are not (notes.md, "Limb blocks of
    256 rays"): the cause was not found, so the limb with shifts (still about 10 ms over the clear limb) may
    have more to give. Start from a trace of the block schedule at 128, 256 and 384 rays.
  - With clouds and an opaque deck `_limb_areas` waits 25 to 43 ms on the device on the limb's thread
    (notes.md, "The forward model's radii from the limb kernels' walk").
  - `emitting_radius='tau=2/3'` computes the limb sums in the walk and drops them: a walk of depths only
    would skip three of a crossing's four exponentials.
  - Over by the option's own terms on this machine: `return_columns` (2.8 s; it returns 1.9 GB of host
    arrays, 0.4 s for one host copy). float64 models (2.3 s and 7.3 s) are outside the goal: the owner dropped
    float64 speed on 2026-12-16. No kernel written: `full_solve` (2.1 s, the tridiagonal solve for benchmarks
    against the C code, on the XLA `'point'` kernel). `emitting_radius='transit'` (0.19 s) waits for the
    transmission kernel.
  - Whole analyses: `phase_curve` takes 106 ms a phase clear and 145 with clouds; `emission_contribution`
    1.4 s by level, 1.8 s by latitude or longitude, 3.4 s by level with stride 10.
- Asked for by the owner (2026-12-16): the gradient of Emission3D with clouds on the kernels. Today it takes
  39 s a call at production size (0.85 GB), against 82 ms forward and 334 to 515 ms for the clear gradient:
  `jax.vjp` of the plain-JAX path, whose scattering solve is float64. Two parts, each a numerics change with
  its review: a backward (adjoint) kernel of the float32 scattering solve (`rt/kernels/column_scatter.cu`),
  and clouds in the limb's backward kernel (`limb_adjoint` refuses a call with clouds). Check both against
  finite differences and against the JAX-path gradient. No time estimate yet: measure the float32 solve's
  backward error first, since its forward error already grows with the count of layers.
- Emission3D with clouds on the kernels builds its optics table, (species x rows, wavelengths, 4) float32, in
  every call: 99 MB a species at production size, 1.3 GB for the 13 species of the RM GCM. Build it once per
  model for the model's own cloud arrays, as the forward code keeps its device copy. Not timed with more than
  one species.
- The float32 scattering kernel's error grows with the count of layers: 8e-7 for 60 equal thin layers, 2e-5 for
  960 (docs/method_emission.rst). Check it before a grid with far more than 60 layers.
- For the owner: float64 `two_stream` is not exact on columns with temperatures in no order or clipped layers
  (up to 3.3e-3 at 10 um against a 400-digit solve; notes.md, "A two-stream solve that is safe in float32").
  On smooth and production columns it agrees to 1e-9. Proposed: nothing now; a decision if such columns matter.
- The plain JAX path's clear thermal solve still takes one wavelength at a time on a GPU
  (`emission_disc.DISC_BATCH`): a batch of 16 to 22 took the clear gradient from 8.6 s to 2.8 to 3.4 s and the
  forward call from 1.17 s to 0.8 s in one noisy run each (notes.md). It matters for the calls the kernels do
  not cover (float64, abundances). The cloudy solve already takes a chunk together there.
- The forward EmissionModel takes 80 ms with Doppler shifts against Emission3D's 75 (after `1bd7343`):
  `_cached_model` takes 5.3 ms before the first kernel is launched (it hashes the winds;
  `timeline_doppler_31f8423.log`).
- Deferred: CUDA kernels for transmission (forward and Transmission3D, 119 ms per call) and Transmission3D's
  gradient (365 ms, 5.05 GB). At `15bf3c2` (`runs/transmission_speed/time_15bf3c2.log`, production case, one
  process each): forward `TransmissionModel` 179 ms, 97 ms with `max_memory_gb=30`, 744 ms with Doppler shifts;
  Transmission3D 118 ms, gradient 346 ms.

## Science decisions

- Radius anchor differs from the C pipeline. striker ties the planet radius to the GCM's 100-bar level; the C pipeline
  ties it to 1 bar. At 1 bar that puts striker's planet 9,720 km larger, which alone accounts for about 3,320 ppm
  (estimate). Details: notes.md, "Comparison with the C code".
- Emission phase curves with a sharp deck step by up to 63 % between 5-deg phases on a 12x24x30 grid (whole-level
  deck quantisation; shrinks with resolution). A sub-level deck top would remove it.
- Array clouds (BinnedCloud, RM condensates) are still interpolated bilinearly under slant sampling and may lift a
  sharp cloud base by up to a level. Measure on an RM cloudy run, slant on against off.

## Retrieval models: forward features they do not have yet

- The log-kappa blend and latitude drift on Transmission3D's limb (it blends linearly, with no drift; the Emission3D
  limb has both).
- Decks as hard surfaces on the limb, as the forward code's deck_top_altitude / deck_weights: both retrieval models
  blend the deck's extinction on whole cells. Emission3D against the forward opaque deck on HAT-P-32b: Fp/Fs up to
  2 % (top at 0.1 bar) and 4 % (10 mbar) at phase 0, under 0.1 % at phase 180, the disc at rounding
  (`runs/deck_kappa/against_forward_74684d8.log`). Proposed, not asked for.
- Emission Doppler modes 'first' and 'second' (only 'off' and 'exact' exist).
- One shared wavelength padding for joint transmission + emission fits.

## Engineering

- Emission3D with starlight on the kernels keeps every limb ray's optical depth: 0.73 GB a state and phase at
  production size, outside WORKING_MEMORY_GB, and one buffer per state of a vmap. Count it in the model's
  memory estimate, or reduce it in wavelength pieces.
- Tests a review found missing in the forward model's early-start code (notes.md, "A model's host work runs
  beside its kernels"): the two identity memos and their clearing, the early return for clouds that follow the
  temperature, the thick-top warning's assembly (cells, threshold, the number in the message); and the race
  check there rests on a 0.3 s sleep.
- two_stream._bottom_seed returns 2 pi (mu b0 + b1); the diffusion approximation is 2 pi (b0 + mu b1). Both callers
  pass mu = 1, where the two are equal. Move the factor or drop the argument before any other mu is used.
- The limb emission CUDA path sizes XLA batches first (fast_transit.limb_batches) and can warn about a memory
  budget that the kernel does not use. To check, then skip the call on that path.
- Emission3D's chunk estimate bounds a forward call's temporaries, not a gradient's: with clouds the gradient
  needed 1.6 to 2.2 times the estimate on a test grid (notes.md). docs/retrievals.rst says "about one chunk's".
- column_cuda and limb_cuda repeat `_block_room` and `row_limit`; a kernel launcher that failed to build is
  tried again on every forward call (cheap, but it retraces).
- The kernel files: column_partial takes nw_pad beside nw; kDtauMax means 30 in column_emission.cu and 1e30 in
  limb_emission.cu; the two files repeat their device helpers. fast_transit's limb sweep has the 1e30 clip and
  the 1 K floor as bare literals, so no test can compare them with the kernel's constants.
- Forward emission's point kernel (clouds, Doppler, contributions) looks opacity up with float32 wavelengths by
  default: about 6e-4 pixel at R = 1e4 (negligible), 0.06 pixel at R = 1e6 (estimate, from float32 spacing). Pass
  float64 wavelengths there before using tables at R >= 1e6 (a numerics change: new references).
- two_stream: the optical-depth clip at 30 lets exp(-30) of the light below an opaque layer through. With a cold
  opaque lid over hot layers (300 K over 3000 K at 1 um) that leak is about 3e5 times the true intensity there,
  though the absolute flux is negligible. Removing it means not clipping the transmission (a numerics change).
- JAX deprecates the Pallas Triton backend (warning in the GPU tests); the fallback column kernel
  (striker/rt/column_kernel.py) will need porting to Mosaic GPU or plain CUDA before JAX removes it.
- GPU, multi-GPU only, plausible and unconfirmed (needs two GPUs or fault injection): the workspace finalizer binds
  the CUDA context during garbage collection without restoring it; the stream lock is not reentrant against that
  finalizer; a workspace is lost if start() raises; Emission3D kernels with the table on a non-default GPU fail
  instead of falling back.
- PCAOpacity refuses a table with one logT node (it computed correctly by index wrap-around); allow it if a
  one-temperature PCA table is ever needed.

## Outside the code

- The tutorial data bundle is not published: tutorials/download_tutorial_data.py holds placeholders for its Zenodo
  record. Without the bundle 46 CPU tests skip and the four notebooks cannot run.
- pandoc is not installed on the workstation, so the docs build there leaves the four notebooks out.

- Tell the striker developers about the 15-column CIA file. The Counterparts CIA file
  has 15 pair columns. striker only knows the 14- and 8-column layouts, so
  `from_dat` refuses the file unless given `cia_columns`. The smoke run passed column 1 as H2-H2 and column 2 as
  H2-He, the mapping the old C code's reader records as checked. Details: notes.md, "HAT-P-32b clear run with the
  Counterparts CHIMERA opacity set".
- Upstream pull request from the fork's isaac-dev to elizakempton/striker python-jax: not yet (owner's call).
  The branch tracks `CLAUDE.md`, `oracle.md`, `notes.md` and `todo.md`: leave them out of the pull request.
