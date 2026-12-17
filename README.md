<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/_static/striker_dark.png">
    <img src="docs/_static/striker_light.png" alt="striker: a ray striking a banded planet" width="360">
  </picture>
</p>

# striker

[![tests](https://github.com/elizakempton/striker/actions/workflows/tests.yml/badge.svg)](https://github.com/elizakempton/striker/actions/workflows/tests.yml)
[![Documentation Status](https://readthedocs.org/projects/striker/badge/?version=latest)](https://striker.readthedocs.io/en/latest/?badge=latest)

Ray-striking radiative transfer for post-processing 3D GCMs. striker computes transmission and emission spectra that
account for the underlying 3D structure, including winds and rotation (Doppler shifts) and clouds, with JAX on CPUs
and GPUs. It is based on the Kempton / Rauscher ray-strike C code. It uses a faster formulation of the transmission
geometry: each ray crossing's cells and weights are laid out once per grid and phase.

```python
from striker import gcm, opacity, spectra

atm = gcm.read_rm('tutorials/tutorial_data/HAT-P-12b-1xsol-clear')              # or gcm.read_tp_table(...)
opac = opacity.OpacityTable.load('tutorials/tutorial_data/opacity_lowres_R1000.npz')

spec = spectra.transmission(atm, opac, r_star=4.88e8)              # spec.wavelength_um, spec.depth_ppm
em = spectra.emission(atm, opac, r_star=4.88e8, t_star=4650.)      # em.fp_fs_ppm (phase 180: dayside)
```

On the tutorial grid this prints a few warnings. They are expected: the grid is deep for constant gravity
(`read_rm(..., vary_gravity=True)`), and its top is optically thick in the strongest lines (`extend_top=5`). See
Things to know below.

Start with the tutorials in `tutorials/`: transmission, emission, phase curves, and clouds. They need the tutorial
data (see Data below).

## Install

```
pip install -e .            # from this directory; add [test] for pytest, [tables] for pandas, [docs] for the documentation
```

striker needs Python >= 3.12 and `jax` >= 0.12.1, < 0.13 (`jax[cuda12]` for NVIDIA GPUs), `numpy`, `matplotlib`, `h5py`,
`tqdm` and `filelock`. Building opacity tables from raw files also needs `pandas` (`pip install -e .[tables]`).
On Apple silicon, use `JAX_PLATFORMS=cpu`: JAX's Metal backend has no float64, which the opacity tables need.

Tests: `pytest` from this directory. The suite has about 1200 tests. It took 27–28 min on 24 cores of a Linux workstation, without the tutorial data (the tests that need it skip).

## Data

The tutorials read `tutorials/tutorial_data/` (~56 MB): RM GCM runs of HAT-P-12b (clear, and with KCl + ZnS
condensate clouds, with their Mie tables) and two opacity tables (R = 1000 over 1.0–2.6 µm, and R = 10⁶ across the
2.3 µm CO band head). The data are not in the repository.

- **Zenodo (not published yet).** `python tutorials/download_tutorial_data.py` is meant to download the bundle from
  Zenodo, check its SHA-256 checksum and unpack it. The record does not exist yet: the script holds placeholders for
  the DOI, the URL and the checksum. Today it prints that there is nothing to download and exits. Ask the striker
  developers for a copy of `tutorial_data/` and put it in `tutorials/`. DOI: *to be added*.
  <!-- TODO(release): the Zenodo DOI and link, and the three constants in tutorials/download_tutorial_data.py. -->
- **From raw output.** With the raw RM GCM output and cross-section tables (PCA tables and CHIMERA-format `.dat`
  files), `python tutorials/make_tutorial_data.py ...` builds the same bundle (its docstring lists the arguments).

The tests that need the data skip without it.

## Layout

| | contents |
|---|---|
| `spectra` | the entry points: `transmission`, `TransmissionModel` (build once, call many times), `emission`, `EmissionModel` (the same for emission), `phase_curve`, `transmission_contribution`, `emission_contribution`, `load`, `convolve_to_resolution` |
| `results` | `Spectrum`, `EmissionSpectrum`, `PhaseCurve`, `Contribution`, saved and loaded as HDF5 |
| `atmosphere/` | `gcm`: `Atmosphere` (lat, lon, altitude grid, P, T, winds, clouds), `read_rm`, `read_tp_table`, `with_temperature` (re-balances hydrostatically); `clouds`: `Cloud`, `BinnedCloud`, `gray_deck`, `power_law_haze`; `rm_clouds`: Roman & Rauscher condensate clouds from an RM run. Also importable as `striker.gcm`, `striker.clouds`, `striker.rm_clouds` |
| `opacity/` | `OpacityTable`: log₁₀ κ(T, P, λ) with equilibrium chemistry, built `from_dat`, `from_pca` or `from_prt`, `save` / `load` (`.h5` loads a wavelength window lazily), `subset`; `prt_to_file`. Readers: `chimera` (CHIMERA .dat, CIA, chemistry), `prt` (petitRADTRANS, read a window and stride at a time); `lookup` (interpolation); `providers` (`PCAOpacity`, `GridOpacity`: opacity providers for the retrieval models) |
| `rt/` | the radiative transfer: `transmission` and `emission` (drivers), `fast_transit` (the fast backend: each ray crossing's cells and weights laid out once per grid and phase, τ summed crossing by crossing), `raystrike` (the C code's ray striking), `two_stream` (Toon et al. 1989), `flux`, `geometry` (path lengths and crossing angles, and the limb geometry that the fast backend and `retrieval/` share), `doppler`. GPU modules: `column_cuda` (the column solve without scattering as CUDA kernels: clear sky, Doppler shifts, gray clouds that do not scatter), `column_kernel` (the clear-sky solve as a Pallas kernel), `scatter_cuda` (the column solve with scattering clouds, in float32), `limb_cuda` (the limb emission sums as CUDA kernels), `_ffi` (runs the kernels as XLA custom calls, inside `jit` and `vmap`), `_cuda` (compiles kernel files with NVRTC and launches them), `kernels/` (the `.cu` and `.cc` sources) |
| `retrieval/` | pure-JAX models for retrievals, `jit`- and `vmap`-able over samples: `Transmission3D`, `Emission3D`, `Grid` (the grid both are built on), `AtmosphereState` (one sample's atmosphere on common altitude levels), `RMClouds` (condensate clouds of each sample's temperature), the settings (`DopplerSettings`, `Starlight`); the ray geometry is rebuilt in every call (`geometry`, on `rt/geometry`); see `docs/retrievals.rst` |
| `plotting/` | `map_at_pressure`, `tp_profiles`, `field_on_pressure`, `abundance_map` (needs `pandas`, for the chemistry table), `limb_velocity` / `limb_velocities` (line-of-sight velocity around the limb), `contribution`; the shared style (`striker.mplstyle`) |
| `utils/` | `constants`, `log` (also `striker.log`, `striker.set_log_level`), `spectral` (`convolve_to_resolution`, `planck_nu`), `interp` (column interpolation helpers), `checks` (input checks), `paths` (paths fit for shared metadata) |

## Transmission backends

Both trace the same rays through the 3D atmosphere (the C code's `RAYSTRIKE == 1` geometry):

- `backend='fast'` (default) lays out each ray crossing's cells (2 columns × 2 latitude rows) and weights once per
  grid and phase. By default (`kappa_blend='state'`) each crossing blends its cells' T and ln P and looks κ up
  there, as raystrike does; `'log'` and `'linear'` instead look κ up once per (column, level) and blend κ. τ is
  summed crossing by crossing. The emission limb rays use the same layout. It handles many phases in one call, Doppler shifts, clouds,
  and leave-one-out contribution functions. It follows each ray's latitude as it drifts toward the equator away
  from its tangent point (`latitude_drift=True`, default).
- `backend='raystrike'` interpolates T and P and looks κ up at every ray sample. It is the C-code-faithful backend:
  like the C code, each ray reads its tangent latitude row along its whole path, and its Doppler velocities use the
  tangent latitude and the C code's phase-0 projection (u sin(lon)). Away from phase 0 that biases its line shapes
  (rigid rotation: −3% at phase 0, horns merged by 45°); the fast backend is the accurate one.

Accuracy of the fast backend, against a brute-force ray tracer through an analytic 3D atmosphere:

- The fast backend converges to the exact depth as the grid is refined, with the right phase slope.
- Test atmosphere: 16 × N × 60 levels, 700 K day-night contrast, phase 0, with the brute force run through the same
  gridded field. With the default blend (`kappa_blend='state'`) the depth error is +5.9 / +4.9 / +4.4 / +4.3 ppm at
  32 / 64 / 128 / 256 longitudes. Almost all of it is the level spacing: +5.15 ppm for an isothermal planet on those
  levels, and about a quarter of that at 120 levels.
- `kappa_blend='linear'` gives +23 / +11 / +9 / +8.5 ppm, because it overweights the denser column.
- `kappa_blend='log'` is as accurate on smooth fields. It collapses toward the lower cell where κ drops steeply
  between neighbours (a condensation front): −43 to −183 ppm on synthetic fronts at 16 latitudes, against −6 to −11 ppm
  for `'state'`.
- On the tutorial GCM, `'state'` and `'log'` differ by a median 0.03 ppm (R = 1000; 2.6 ppm at most). With Doppler at
  R = 10⁶ they differ by a median 0.2–0.3 ppm, and by up to 16–28 ppm in line cores. There `'state'` matches
  raystrike's Doppler signal (0.11 ppm rms, against 0.46 ppm for `'log'`).
- Emission's `'limb'` rays blend ln κ. Cloud extinction, which can be zero, is blended linearly.
- Reading only the tangent row, as raystrike and the C code do, cannot tell a hot equator from hot poles. This is a
  systematic error of ~1–2% of a scale height (a few ppm on the tutorial GCM). Refining the grid does not remove it.
- With `latitude_drift=False`, the fast backend agrees with raystrike to a median 0.02 ppm (0.6 ppm at most) on the
  tutorial GCM at phase 0, and to 1–4 ppm on analytic 3D atmospheres away from phase 0. There raystrike's phase slope
  is also 18–20% too shallow (its level averaging and sub-ray sampling in longitude).
- Resolution: with the default blend the level spacing dominates. On the day-night analytic atmosphere above, the error
  is +3.0 ppm at 128 longitudes × 60 levels and +0.4 ppm at 120 levels. At phase 30 it is +2.1 / +3.8 / +4.3 ppm at
  32 / 64 / 128 longitudes. Refine levels first.
- Doppler velocities are projected at each ray crossing's own longitude, after blending the cells' winds. So even a
  single longitude column (a 2D or 1D-broadcast atmosphere) gets the right shifts on both limbs. Columns no coarser than
  about 5° are still advised where the winds or temperatures vary in longitude. `lon_step` resamples coarser GCM grids.
- `shell='linear'` (default) is second order in the level spacing. `shell='c'` is the C code's first-order scheme. It
  sits ~130 ppm high at 60 levels on the tutorial grid and, like the C code, about z_top·dz/R*² above the bare core even
  for a transparent atmosphere.

An opaque gray deck (`clouds.gray_deck` with any κ whose half-chord optical depth across one level is ≳ 30, i.e. κ ≳
1e-5 /m on the tutorial grid) is a hard surface in the fast backend: its top is found
in each column between levels and interpolated between columns, and everything below its silhouette is opaque. Its
depth then moves smoothly with the deck (no level steps) and matches the exact silhouette of a 3D deck to ~1 ppm;
as extinction, the 0 / opaque field interpolated between columns put the deck at the highest neighbouring column's
top (+15 to +100 ppm, worse with more levels). Thinner decks and other clouds are extinction. With `lon_step`, cloud
functions of (T, P) are evaluated on the resampled columns. If the top of the grid is optically thick at some
wavelengths, the depth comes out low there and striker warns: extend the grid upward.

With `doppler=True`, the outer pixels of the opacity window, where shifts up to the speed bound would read beyond the
table, are dropped from the spectrum (`meta['doppler_edge_pixels_trimmed']`; ~20 pixels at each end at R = 10⁶ for
~6 km/s). The bound comes from each atmosphere's winds and rotation, so to compare Doppler spectra of different
atmospheres pixel by pixel, pass them all the same `vmax`. `TransmissionModel.depth_ppm` returns the edge pixels
untrimmed (unreliable).

The opacity tables that striker builds (`from_dat`, `from_pca`, `from_prt`) include Rayleigh scattering as absorption by default (`rayleigh=True`, recorded in their metadata), so adding
`clouds.power_law_haze(cross_section, gamma=-4, albedo=1)` for scattering would count Rayleigh twice.

## Precision and speed

Transmission and emission run in float32 by default (`dtype=np.float64` for a reference run), the emission two-stream
solve included when there are no clouds. That changes transit depths by ~0.01 ppm (more with more rays) and clear-sky
emission by ~1e-6 relative (measured on a GCM grid). With clouds the emission solve runs in float64 on a CPU: the
tridiagonal scattering solve in float32 lost 2-5% on some toy columns. On a GPU, columns with clouds run on float32
kernels: clouds that are gray and do not scatter (a `gray_deck` with albedo 0) leave no scattering solve (within 3e-7
of the float64 model on a GCM grid), and the others take another arithmetic for the same equations (within 7e-7; see
`docs/method_emission.rst`). Measured on the tutorial grid (48 × 96 × 60), R = 10⁶
window (2,598 wavelengths), against the original C codes (striker timed with a float64 clear-sky solve):

| | C code (-O2, 1 core) | striker, M1 Pro CPU | striker, H200 GPU |
|---|---|---|---|
| transmission | 34.7 s | 0.60 s (3.7 core-s) | 6 ms |
| transmission + Doppler | 70.7 s | 0.52 s (3.5 core-s) | 13 ms |
| emission (two-stream, clear) | 49.8 s | 2.8 s (9.5 core-s) | 0.30 s |
| emission + Doppler | 60.0 s | 5.7 s (22.9 core-s) | 0.23 s |

The transmission rows were timed with an older transmission engine and a linear κ blend; a
CPU check gave ~1.1–1.5 s for the first two rows on a busy machine, and the GPU rows have not been re-measured.
Transmission times are calls of a `TransmissionModel` with its geometry reused. A one-off `spectra.transmission`
call also builds the geometry and compiles: ~0.8–1.8 s on either device, ~0.25 s on the GPU once JAX's compilation
cache (on by default; `STRIKER_COMPILATION_CACHE=0` turns it off) holds the compiled code. Emission times are second
calls. For a clear (non-scattering) atmosphere, emission skips the two-stream tridiagonal solves, which cannot change
the result there; with `full_solve=True` (as the C code does) it runs at ~0.75× the C code's speed per core. With
clouds the full solve runs (on a GPU, gray clouds that do not scatter skip it: it cannot change the result there,
and clouds that scatter run a float32 kernel for the same equations).
The CPU times use ~4–6 cores.

Memory: both transmission backends keep to `max_memory_gb` (default 2 GB). In the fast backend that covers the ray
crossings' layout (~11 MB per phase at 48 × 96 × 60 in float32, independent of the longitude grid; it grows as
nlat × levels²) plus one wavelength batch. Emission sums each wavelength batch over the disc as it goes. Don't pass a large
fixed `chunk` on a full GCM grid at high resolution: each wavelength costs ~2 MB per array at 48 × 96 × 60.

## Things to know

- **Importing striker sets global JAX options.** It turns on 64-bit floats (`jax_enable_x64`) for the whole process
  (the opacity tables span ~30 decades; turning it off again afterwards is an error striker checks for) and turns on
  JAX's on-disk compilation cache (in `~/.cache/striker_jax`, capped at 2 GB, only programs that take over 0.1 s to
  compile), which also applies to other JAX code in the same process. If you have already set JAX's cache directory
  yourself, striker leaves it alone, and it keeps any cache size or minimum compile time you have set (it can only
  tell from the value: a minimum compile time set to exactly JAX's default, 1.0 s, is still changed to 0.1 s; set it
  after importing striker to keep it). `STRIKER_COMPILATION_CACHE=0` (or `false`, `off`, `no`, `none`, `disable`,
  `disabled`, or empty) turns the cache off, and `STRIKER_COMPILATION_CACHE_DIR` moves it; `striker.set_log_level('DEBUG')`
  shows what was set. Float64 mode is turned on even if you set `JAX_ENABLE_X64=0`.
- **Longitude 0 is the substellar point.** The readers check this (`gcm.check_substellar` warns if the hot spot is
  more than 90° away), and so do the spectra functions and the maps. All the spectra functions check the atmosphere
  (`Atmosphere.validate()`): ascending latitudes and longitudes, altitudes descending to 0, positive finite T and P.
- **Atmospheres are cloud-free unless you ask.** `read_rm` attaches the GCM's condensate clouds only with
  `clouds=True` (or `'auto'`); the spectra functions then use `atm.clouds` unless given `clouds=` themselves
  (`clouds=[]` for a clear spectrum of a cloudy atmosphere). `meta['clouds']` records what was used.
- **`with_temperature` needs a reference pressure.** It re-integrates each column hydrostatically so that the
  radius at `p_ref_bar` is `r_ref`. By default that is the GCM's own surface (`read_rm`: P0, 100 bar on the
  tutorial, at the planet radius RADEA, using the native levels below the grid kept in `meta['deep_columns']`) or
  the table's `p_ref_bar` (`read_tp_table`), so a temperature change gives the same atmosphere as re-reading a GCM
  run with that change (to ~2 ppm on the tutorial). The anchor is a modelling choice: anchoring at 10 instead of 1
  bar moves the tutorial's depth by ~200 ppm. In a retrieval, fix `p_ref_bar` and fit `r_ref`.
- **Level count.** The transit depth converges from above, roughly as the square of the level spacing: against 200
  levels the tutorial's bias is +17 / +4.6 / +2.0 / +0.4 ppm at 20 / 40 / 60 / 120 `n_levels` (a little more with
  `vary_gravity`), so 40–60 levels is plenty for ~2–6 ppm.
- **A `TransmissionModel` is tied to one grid** (latitudes, longitudes and altitude levels). `with_temperature`
  re-balances the columns hydrostatically, which changes the altitude levels, so a temperature sweep needs
  `spectra.transmission` (or a new model) for each atmosphere; the model raises an error if the grid differs.
- **Messages** go through Python's `logging`, on the `striker` logger: `striker.set_log_level('WARNING')` hides the
  informational ones, and `with striker.log.at_level('ERROR'): ...` silences warnings for a block (per thread and
  per asyncio task; striker's own internal quieting never changes a logger's level). If you configure logging
  yourself, striker's messages follow your handlers, and a root level above INFO (e.g.
  `logging.basicConfig(level=logging.WARNING)`) also hides striker's informational messages. With `verbose=False`
  the spectra functions log nothing below WARNING.
- **Plots** use the style in `striker/plotting/striker.mplstyle` (edit it, or point `plotting.set_style(...)` or
  `STRIKER_MPLSTYLE` at your own); `plotting.use_style()` applies it to all your figures. It turns on only a tight
  bounding box when saving and 10^x tick labels; the rest of the file is commented-out examples. Maps of an isobar
  leave blank (NaN, with a warning) the columns that don't reach it; `outside='clamp'` shows their nearest value.
- **Saved results** (`.save`) record input files relative to the working directory (or by name only, for files
  outside it), not as absolute paths.
- **What a transit depth includes.** One depth per phase, for the whole planet on the stellar disc: no limb darkening,
  and no ingress or egress (when only one limb covers the star; `TransmissionModel.limb_map` gives what you need to
  model them, see below). The orbit is edge-on (impact parameter 0): for b ≳ 0.9
  with pole–equator contrast the depth itself is off by a few ppm. `phase` is the orbital phase since mid-transit in
  degrees, 360 (t − t0) / P_orbit; a transit spans only a few degrees of it. It enters only as the angle the planet
  has turned (the east limb is at longitude 90 − phase), which takes the rotation as synchronous: for another rotation
  period or an eccentric orbit, pass the rotation angle 360 (t − t0) / P_rot. On the tutorial GCM the phase-0 spectrum differs from the transit-averaged one by < 1 ppm rms at R ~ 1000,
  so `phase=0` is fine for a transit-averaged spectrum there.
- **Gravity follows the GCM.** `read_rm` uses the GCM's constant gravity by default (as the RM GCM does);
  `vary_gravity=True` rebuilds the columns with g = GM/r² (mass from fort.7). For extended atmospheres the difference is
  large: on the tutorial HAT-P-12b grid (13% of the radius deep, which warns), the top rises from ~8,900 to ~11,100 km
  and the mean transit depth by ~570 ppm. `read_tp_table` takes `gravity=` (constant) or `mass=` (GM/r²).
- **Emission per column.** `emission(..., return_columns=True)` also returns every column's intensity and projected
  area and every limb ray's intensity and area (for eclipse mapping or your own disc integrals).
- **The GCM's top can be too low.** Strong line cores are often still optically thick at a GCM's top level, which
  clips them (the transmission backend warns). `atm.extend_top(scale_heights, kind='isothermal' | 'barotropic')` (or
  `read_rm(..., extend_top=5)`) adds hydrostatic levels above the top, each column at its top temperature; with
  'barotropic' the top winds are carried up, with 'isothermal' the gas above the top is at rest. On the tutorial GCM,
  5 scale heights raise the strongest line cores by up to ~900 ppm at R = 1000.
- **Emission geometry.** The disc's columns are solved below the bottom of the grid; each column's cells are taken where
  its line of sight crosses each level (as the C code does; `slant_sampling=False` uses the vertical column), and the
  columns are weighted by their exact projected areas. Fields are interpolated there, except clouds given as
  functions of (T, P) (`gray_deck`, `power_law_haze`, your own), which are evaluated on the sampled T and P, so a deck
  top stays at its pressure. Clouds given as arrays (the GCM's `BinnedCloud`s) can only be interpolated, which can
  lift a sharp cloud base by up to a level. The atmosphere above the bottom of the grid, seen edge-on at
  the limb, is integrated ray by ray along its chords (`emitting_radius='limb'`, default; pure absorption: clouds on
  the limb rays absorb and emit with their extinction, but their albedo and asymmetry are dropped, so a bright
  scattering cloud there emits like a dark absorber; this matters most near transit, phase 0, where the limb can be
  most of Fp/Fs). An opaque deck is modelled on the limb rays as very large extinction below its top. Against a
  brute-force ray tracer through extended 3D atmospheres this is within 0.6% at 48 × 96 × 60 (spreading the disc's
  flux over the τ = 2/3 radius was up to +11% too bright when T falls with height). `'tau=2/3'`, `'transit'` and
  `'top'` (or an array of radii) spread the disc-averaged flux over π R_emit² instead; reflected light always uses
  the τ = 2/3 radius. `emitting_radius_m` holds the radius the thermal flux is effectively spread over. The C codes
  output only the disc-averaged flux. The limb integral costs about two clear disc solves (tutorial GCM, R = 1000:
  ~3 s per spectrum on an M1, against ~1 s with `'top'`); with scattering clouds and reflected light the disc solve
  dominates (~11 s against ~8 s). Its cost grows steeply with the number of levels, so for long phase curves on
  fine vertical grids `'top'` or `'transit'` is much faster for quick looks.
- **Reflected light** lights each column at its own stellar zenith angle, with the full stellar flux (a Lambert-like
  phase curve; geometric albedo of a white deck within a few % of the exact value, as two-stream gets it).
  `stellar_angle='phase'` reproduces the C code's single angle for the whole disc, which leaves no reflected light
  from quadrature to transit. **Known limitation (inherited from the C code):** each column's scattering solve
  treats its slanted optical depth as vertical, so thin hazes reflect too much (up to ~2×) and thermal emission
  through scatterers has no limb darkening (disc flux +3% to +27% for w0 = 0.5-0.999).
- **Morning and evening limbs.** Every transmission spectrum also holds `depth_evening_ppm` (east limb, longitude
  90 − phase) and `depth_morning_ppm` (west limb, 270 − phase): each the depth the planet would have if that limb
  went all the way round, so `depth_ppm` is their mean. The morning limb leads at ingress. For ingress / egress
  light curves, `TransmissionModel.limb_map(atm)` gives every ray's transmittance on the sky (radii, position
  angles, areas; `LimbMap.depth_ppm()` reproduces the depth); integrate it over the star's disc as the planet
  crosses. Two semicircles (`sqrt` of the two limb depths as radii) are a cruder version.
- **Rayleigh scattering uses constant polarisabilities** (as the C code does): a pure λ⁻⁴ law, with no dispersion
  or King correction. Against the measured H₂ cross section it is ~14% low at 0.3 µm and ~4% low at 0.5 µm (+1–2%
  at 1–2 µm); N₂ is ~15% / 7% low at 0.3 / 0.5 µm. This matters for optical (e.g. STIS) slopes.
- **Outside the opacity table the lookups are clamped** to the table's edge in temperature, wavelength and above its
  highest pressure; a warning says how many cells are outside and how far. (The C code extrapolated linearly in T:
  tens of dex at 5000-10000 K.) Make the table cover the atmosphere. **Below the table's lowest pressure** the
  opacity is extrapolated as κ ∝ P (log κ with slope 1 in log P), since opacity per volume falls with the number
  density; that is right for lines and Rayleigh scattering, and CIA (∝ P²) is negligible at such pressures. This
  matters for grids extended upward (`extend_top`), which can reach far below the table's lowest pressure.
- **Doppler shifts are the planet's own.** `doppler=True` shifts each opacity lookup by the local wind and rotation
  velocity only. The orbital motion (K_p sin φ, ~±11 km/s across a hot-Jupiter transit, ten times the winds) and the
  systemic velocity are not included: apply them to the spectrum yourself. Reflected light carries no stellar lines
  (the star is a blackbody). Vertical winds are not read (the RM GCM output has none). Sub-pixel shifts interpolate
  ln κ linearly between pixels, which biases lines ≲ 1 pixel wide (equivalent widths by ~0.6% at σ = 1 px, 1.4%
  at 0.6 px): use a table that resolves the lines. Each level is shifted by its own velocity and the opacity is
  interpolated between levels, so an unresolved shear (a jump of several pixels between levels) smears a line
  into shifted copies: striker warns, and more levels resolve it.
- **The fast backend's crossing layout grows as levels².** Doubling `n_levels` roughly quadruples it (48 × 96 × 120:
  ~45 MB per phase; a 16 × 32 grid with 240 levels: ~60 MB). `max_memory_gb` counts it and the wavelength batches;
  a budget too small for it raises, and the error message says what to change.
