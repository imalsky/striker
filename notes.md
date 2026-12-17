# Striker notes

Methods tried, by topic: what was tried, the result, the commit and the verdict.

## Environment

### Mac, CPU: uv env with Python 3.12

- Tried: `uv venv --python 3.12 .venv` at the root, then `uv pip install -e ".[test,tables]"` from `striker/`, at
  striker `94e11dd` (branch `python-jax`). This resolved jax and jaxlib 0.12.1, numpy 2.5.5, pandas 3.1.2.
- Result: the full suite gives 676 passed, 55 skipped, 0 failed, in 146 s, with `JAX_PLATFORMS=cpu`. All 55 skips
  need `tutorials/tutorial_data/`, which is not in the repository.
- Verdict: worked. The 55 data tests and the tutorials remain unrun until the data is found.

## Inputs from the Counterparts project

### What `data/` holds

All four are opacity tables built by `OpacityTable.from_dat` from the Counterparts CHIMERA set
(the Counterparts project's `DATA/opacities_0p5_to_12um/`: H2O, CH4, CO, CO2, NH3, Na, K and the CIA file)
with the FastChem grid `DATA/chemistry_grid/fastchem_grid_allspecies_ions_lotemp_Z_0.0_C_to_O_0.55.dat`. The GCM
runs and the chemistry grid are read in place from the Counterparts project; no copy is kept here.

| folder | wavelengths | T x P nodes | size | use |
|---|---|---|---|---|
| `opacity_0p5-12um/table.npz` | 31783, 0.5-12 um | 49 x 28 | 137 MB | the production table of every timing |
| `opacity_0p5-12um_linear/table_c_linear_4x3.npz` | 31783 | 193 x 82 | 1.6 GB | C-code comparison D (kappa linear) |
| `opacity_1-5um_full/table.npz` | 16096, 1-5 um | 49 x 28 | 71 MB | transmission timing on the workstation |
| `opacity_1-5um_every10/table.npz` | 1609, 1-5 um, every 10th | 49 x 28 | 7 MB | the smoke run and comparisons A to C |

The `.dat` cuts these were built from are not kept; cut them again from the Counterparts files if a table must be
rebuilt.

### HAT-P-32b clear run with the Counterparts CHIMERA opacity set

- Tried: striker at `94e11dd` on inputs copied from the Counterparts project into `data/`:
  - GCM: the Counterparts project's `gcm_runs/hat_p_32b/clear/Planet_Run/` `fort.7`, `fort.26`, `fort.50`.
  - Chemistry: `DATA/chemistry_grid/fastchem_grid_allspecies_ions_lotemp_Z_0.0_C_to_O_0.55.dat` (the C pipeline's
    choice). Its pressures are Pa despite the `#P(bar)` label, as striker expects.
  - Opacity: `DATA/opacities_0p5_to_12um/` (H2O, CH4, CO, CO2, NH3, Na, K and CIA), cut to 1.0-5.0 um and every 10th
    wavelength: 1609 wavelengths at R ~ 1000 per pixel, the same grid in all eight files.
  - The CIA file has 15 pair columns, a layout striker does not know. `from_dat` needs `cia_columns`, with column 1
    H2-H2 and column 2 H2-He, as the C reader's verified mapping says.
  - Stellar radius 1.37 R_sun, from the Counterparts target list.
  - Script: `run_hat_p_32b_clear.py` (not kept), with `read_rm` and `transmission` at their defaults.
- Result:
  - The chemistry grid parses to 28 pressures x 49 temperatures.
  - The table builds in 0.7 s and the spectrum in 1.6 s, both on the Mac CPU.
  - Depth 26421 to 31904 ppm, median 28215. The 1.35-1.45 um water band is 1050 ppm above 1.1-1.2 um.
  - Warnings: fort.50 `|dp|` reaches 0.076; the grid is 17% of the radius deep, so `vary_gravity=True` is advised;
    the top is optically thick at 65 of 1609 wavelengths, so `extend_top` is advised.
- Verdict: worked as a smoke run. For the check against the C pipeline's archived spectrum, see "Comparison with the
  C code".

## Comparison with the C code

Both cases compare with the C ray-strike code's archived HAT-P-32b clear spectrum (the Counterparts
project's `generated/transmission_spectra/HAT-P-32b/clear/transmission.dat`, dated 2026-08-02, after the
pressure-unit fix). The comparison is at the 1609 table wavelengths, which are exact points of the C grid; neither run
has Doppler. The striker commit is `94e11dd`, the script `compare_c_code.py`, and the numbers were saved in
`hat_p_32b_clear_matched_to_c.npz` (neither is kept). "Shape" means striker - C after removing the mean offset.

### A: striker as-is (read_rm on fort.26)

- Tried: the smoke-run spectrum above (read_rm defaults, fast backend, linear shells).
- Result:
  - striker - C has a mean of +3389 ppm. The shape rms is 152 ppm, the largest 1540 ppm at 4.97 um, and the
    correlation 0.9958.
  - The offset is the radius anchor. striker's 1-bar radius in the antistellar-equator column is 1.516e8 m. The C
    code puts R_PLANET = 1.4188e8 m there. The 9720 km shift alone gives +3324 ppm at the C depths [E].
  - The shape difference peaks where the C spectrum reaches its ceiling of 26975 ppm. That ceiling is the top of its
    grid, R_PLANET + 14660 km; 68 of the 16096 C wavelengths in 1-5 um sit on it.
  - The shape difference is mostly the C atmosphere's top handling (entry C). It correlates 0.962 with the change
    from fixing it up to the GCM top, and subtracting that change leaves 55 ppm rms.
  - The two runs read different GCM snapshots. The C input was converted from `fort.2600`, not `fort.26`: the C file's
    held top temperatures equal `fort.2600`'s top level exactly, and differ from `fort.26`'s by 11 K median. The
    converter prefers `fort.2600` when it exists. The snapshots' top levels differ by 12 K rms, up to 45 K. Part of
    the 55 ppm residual is likely this [I].
- Verdict: the codes agree in shape. Absolute depths differ by the anchor choice, not by the RT.

### B: striker on the C code's own atmosphere and anchor

- Tried:
  - The C input `PLANET_MODELS/HAT-P-32b__clear_with_clouds_for_transmission.txt`, first nine columns; its cloud
    columns are all zero. It is dated 2026-08-03, after the spectrum. Its converter, `convert_fort_files.py`, last
    changed on 2026-06-03, so the base columns should be the ones the run read [I].
  - The geometry follows `rt_transmission_3D.c`. Only levels above the first 1-bar level of column
    [NLAT/2][NLON/2] are kept (k_ref = 34; that level is 1.03e5 Pa, the one above it 7.84e4 Pa). z = alt -
    alt[k_ref-1], with r_bottom = R_PLANET.
  - The C converter holds P constant above each column's own top. Its 12132 repeated pressures were lowered by 1e-9
    so striker accepts them.
- Result, as striker - C:

  | striker run | mean (ppm) | shape rms (ppm) | max shape (ppm) |
  |---|---|---|---|
  | raystrike, shell='c' | +57.1 | 11.3 | 57 |
  | fast, shell='c', no latitude drift | +57.1 | 11.3 | 57 |
  | fast, defaults | -152.7 | 18.3 | 75 |
  | raystrike, shell='c', P and T moved half a level up | -4.0 | 3.9 | 20 |

  - Geometry check: at the 4 wavelengths where the C spectrum sits on its ceiling, striker matches it to 0.06 ppm.
  - The +57 ppm offset: striker's raystrike gives each shell the geometric-mean P and mean T of its two bounding
    levels, as the original C code does. This C version uses the upper level's own values. Moving P and T half a
    level up undoes that averaging and removes the offset, to -4 ppm.
  - Fast defaults: 210 ppm below raystrike 'c'. That is the C code's first-order shells, about 1.5 level spacings too
    high, against striker's second-order shells.
  - Warnings: 898 of 1609 wavelengths are optically thick at the grid top, up to optical depth 703. Run A has 65. The
    cause is the C atmosphere's cut-off top, not its constant-pressure fill (entry C).
- Verdict: worked. Given the same atmosphere and scheme, striker reproduces the C code to 4 ppm rms. The remaining
  differences are in how each shell's state is sampled, and those are understood.

### C: the top of the C code's atmosphere

- Tried:
  - Read the Counterparts project's `transmission_pipeline/convert_fort_files.py`. It regrids each column onto one
    altitude grid with `np.interp`. The grid is the mean of the columns' hydrostatic altitudes, so its top is the mean
    column top. Two errors follow:
    - Fill: 2382 of 4608 columns end below the grid top. They hold their top P (1.17 Pa) and T up to it, for up to
      13 levels (5300 km).
    - Cut-off: the other 2226 columns end above the grid top. Their gas above it is missing, and their top level is
      at up to 33 Pa.
  - At the terminators, the morning limb (lon 270) is all filled, 5 levels on average. The evening limb (lon 90 +- 15)
    is half cut off, with up to 26 Pa at the grid top.
  - Four striker runs differ only in P and in where the grid stops. All use the same grid spacing and anchor and the
    C-matched scheme from B (raystrike, shell='c', half-level shift):
    - the file as-is;
    - the fill replaced by an isothermal fall-off at each column's top T, from its first unfilled level;
    - that, extended up to the GCM's own top: `extend_top`, then cut at the first level where some column reaches
      1.17 Pa. This is where `read_rm` puts its grid top, within one level (410 km);
    - that, extended 5 scale heights up. This adds gas above the GCM top, an assumption no pipeline makes by default.
  - The unfilled levels are hydrostatic (median -dlnP/dz RT/g = 1.000), so the fall-off continues them. It is
    approximate only in the one partial layer that holds each column's own top.
  - Script `c_top_fill.py`; numbers in `hat_p_32b_clear_c_top_fill.npz` (neither is kept).
- Result:

  | run | levels | thick-top wavelengths | top optical depth, max |
  |---|---|---|---|
  | as-is | 34 | 850 | 614 |
  | fill replaced | 34 | 850 | 614 |
  | fill replaced, up to the GCM top | 47 | 97 | 18 |
  | fill replaced, 5 scale heights up | 55 | 10 | 1.9 |

  - Thick top means the top rays absorb more than 10%, as in striker's warning. The check takes the worst chord over
    both limbs and all latitudes. So the unchanged count shows that the fill does not set it. It cannot show whether
    the filled morning limb is thick too.
  - With the GCM's own top, 97 wavelengths are thick. Run A, whose grid top is also the GCM top, has 65.
  - Changes in depth, run minus the run above it:

    | change | mean (ppm) | largest (ppm) | 5% strongest features (ppm) | wavelengths over 300 ppm |
    |---|---|---|---|---|
    | fill replaced | -9.8 | -175 at 2.80 um | -88 | 0 |
    | cut-off restored, up to the GCM top | +61.6 | +1430 at 4.97 um | +486 | 65 |
    | 5 scale heights above the GCM top | +5.4 | +382 at 4.97 um | +51 | 2 |

  - The converter's error is the first two rows together: the archived spectrum is low by 52 ppm on average, by up to
    1424 ppm, by 398 ppm on average in the 5% strongest features, and by more than 300 ppm at 46 wavelengths [I].
    This uses striker as a stand-in for the C code; on the as-is file the two agree to 4 ppm.
- Verdict: worked. The opaque top comes from the cut-off columns, not from the fill. The fill is a smaller error of
  the opposite sign. The archived line cores are too shallow, by up to about 1400 ppm for this planet. The converter
  does this to every run, since GCM columns always differ in height [I]; the size is measured for HAT-P-32b clear
  only. Caveats: the cut-off gas is restored as isothermal at each column's grid-top T; below the table's lowest
  pressure (0.1 Pa) kappa is taken to scale with P. The converter is now fixed and the C code confirms the
  sign and size on all 21 cases: entry D.

### D: all 21 cases over 0.5-12 um, and the converter fix

- Tried:
  - The scheme of B on all 21 Counterparts cases, clouds included, on the full 0.5-12 um table (31783
    wavelengths): fast backend, `shell='c'`, no latitude drift, float64, P and T moved half a level up.
  - Clouds: the C code gives shell k the cloud optical depth of level k alone. Each species goes in as two
    `BinnedCloud`s on alternating levels, with a zero table row on the levels in between, so striker's two-level
    mean returns the level's own tau/ds times its own Q_ext row.
  - Gas opacity: the C code interpolates kappa linearly in T and P (`interpol.c lint2D`); striker interpolates
    log kappa in T and log P, which is lower wherever kappa is convex between nodes. The table was resampled with the
    C rule onto a grid 4 x 3 times finer (193 T x 82 P, 1.65 GB; the workstation:
    `data/opacity_0p5-12um_linear/table_c_linear_4x3.npz`).
  - The driver and the table builder are tracked in the Counterparts repository (`striker_transmission.py`,
    `striker_opacity_table.py`, commit `aaa3b28`; its PIPELINE.md section 3.5). striker commit `94e11dd`, unchanged.
  - The converter was then fixed there (commit `b8ff4b3`): levels are added up to the highest column top, and
    above a column's own top ln P falls isothermally. All 21 atmospheres were converted again, and the C code
    and striker both ran on the new files.
- Result, striker minus C over 0.5-12 um:
  - With striker's own table, on the 21 old atmospheres: rms 4 to 20 ppm, up to -293 ppm at one wavelength
    (HATS-72b, 4.39 um). striker is always the lower one.
  - With the resampled table, on the 21 new atmospheres, against C runs of the same files: mean -3.6 to +0.3 ppm,
    rms 1.0 to 7.0, largest single wavelength 7 to 69 ppm, largest R=100 bin 3 to 33 ppm. The same on the old
    atmospheres (rms 0.9 to 7.2).
  - Per target, rms: HAT-P-32b 1.1 to 1.6, HATS-72b 1.4 to 2.8, Kepler-12b 1.0 to 7.0. The worst is Kepler-12b
    extended mixed silicates: striker is low in the CH4 bands, by 33 ppm in the R=100 bin at 3.33 um.
  - A table 8 x 3 times finer: HATS-72b clear 2.7 to 1.7 ppm rms, HAT-P-32b clear unchanged at 1.1, that
    Kepler-12b case 7.0 to 6.1.
  - Exact shell temperatures (level values solved from the bottom up so each pair mean is the level's own T):
    HATS-72b clear 2.7 to 1.5, HAT-P-32b clear 1.1 to 0.9. The level values swing by up to 2100 K, and go negative
    for the Kepler-12b case, which striker refuses.
  - Time on the workstation: striker 21 cases in 19 min, three at once on 12 threads each. The C code 15 to 57 min per case
    on one core; all 21 took 56 min of wall time with 18 at once.
  - The converter fix, C code new minus old archive (confirms entry C with the C code itself): mean +2 to +3 ppm
    for HATS-72b, +19 to +29 for Kepler-12b, +65 to +72 for HAT-P-32b; largest R=100 bin +38, +145 and +294 ppm.
    Wavelengths on the grid top: HAT-P-32b 216-223 before and 1-2 after, Kepler-12b 195-211 and 2-5, HATS-72b
    96-154 and 47-69.
- Verdict: worked as a cross-check of the C code, 10 to 20 times faster per case. Not used for the Counterparts
  archive: the CH4-band difference in the cold cloudy cases has no established cause [I: part is the
  temperature smoothing of the half-level shift, part the table], and the C code on all 21 cost one hour.
  The striker spectra of the 21 new atmospheres are on the workstation in `runs/c_matched/redo/`, the C runs in
  `runs/c_matched/c_gate/`, the per-case numbers in `runs/c_matched/c_redo/comparison.csv`.

### E: the Counterparts driver on striker's second-order scheme, and its cloud inputs

- Tried (striker `8291b85`, whose transmission path is that of `dd29c82`: `git diff --stat` of `fast_transit.py`,
  `atmosphere/`, `geometry.py`, `transmission.py`, `spectra.py` and `opacity/` is empty; Counterparts `6ef92d9`):
  the Counterparts driver calls striker with `shell='c'`, P and T moved half a level up, and each cloud species as
  two clouds on alternating levels, to copy the C code. Its check found that scheme 50 to 155 ppm high. Here:
  what `shell='linear'` needs as cloud input. No striker change was needed, and the driver was not edited from here.
- How a cloud enters: with `shell='linear'` a `BinnedCloud` field is the extinction on the levels, blended
  linearly between them, and each level takes its own table row (`fast_transit.cloud_pairs`). The file holds
  `tau_k = dP_k / g * X_k` (`add_clouds.py`: `dP_k = P_k - P_k-1` of the level pressures; `X_k` the extinction
  per unit mass from level k's state), and the C code spreads it over the slab between levels k-1 and k
  (`rt_transmission_3D.c`: `ds[j] = alt[j-1] - alt[j]`, kappa = `tau / ds[k]`). Three inputs
  (`runs/counterparts_scheme/cloud_inputs.py`): "level", `X_k` times the density at level k; "centred", `tau_k`
  over the layer centred on level k; "slab", `tau_k / ds_k` in the slab above level k, averaged onto the levels.
- Where the GCM has the cloud of a layer (read in `RM-GCM/`): layer J lies between the edges `p_pass(J-1)` and
  `p_pass(J)`, the means of neighbouring level pressures (`rradiation.f` 474), with mass `DPG(J)` between them
  (`rsetuprad_simple.f` 207). Its cloud state is taken at its lower edge: table index and particle size from
  `p_pass(J)`, condensation from `TT(J)`, the temperature interpolated to that edge (`ropprmulti.f` 210-211, 245;
  `rsetuprad_simple.f` 184). So the GCM puts a point's cloud in the layer above the point, as `add_clouds.py` and
  the C code do on the file's levels: the "slab" input copies the GCM's rule. It is not the GCM's exact
  placement (an independent review of the Counterparts change, lines re-read here): the GCM's edges are the
  midpoints of its full levels, and the file's levels are the full levels (`convert_fort_files.py` 88-95, the
  sigma mid-points). For a cloud base between grid points, a slab's base is on the full level above it and the
  GCM's on the edge above it: half a level above or below the GCM's. The "level" input fills the GCM's own
  layer, centred on a full level, but decides at its centre: its base is the GCM's or one level deeper. A first
  reading here took the state from the layer's centre and called `add_clouds.py` short of mass: that was wrong
  (found by a check in the Counterparts project). The 1.18 to 1.21 of the level input is the half layer it adds below the
  slab's base.
- Order of each input (`cloud_scheme_check.py`, analytic 1000 K atmosphere, gray gas plus a cloud of 3 times the
  gas extinction at every level, each input against the cloud its own reading describes; one scale height is
  327 ppm), striker minus a line-of-sight integration on 64 / 120 / 240 levels: driver's scheme
  +89 / +49 / +25 ppm; level +4.6 / +1.4 / +0.35; centred +6.5 / +1.9 / +0.5; slab +12.8 / +3.7 / +0.9. This
  test cannot say where a cloud edge belongs.
- Archived atmospheres (`real_case_check.py`, 31783 wavelengths, float64, no latitude drift), second-order minus
  the archive, mean: HAT-P-32b clear -154.4 ppm (the Counterparts check gave -154) and HATS-72b compact SiO2
  -50.5 (no column of that file has SiO2 above the 1 bar base). Cloudy, for level / centred / slab: HAT-P-32b
  extended SiO2 -151.7 / -159.7 / -110.3; HAT-P-32b compact mixed silicates -157.5 / -159.0 / -119.2; Kepler-12b
  extended Mg2SiO4 -72.7 / -80.4 / -21.1. Level minus centred: mean +1.6 to +8.0 ppm, at most +34 at one
  wavelength. Slab minus centred: mean +40 to +59 ppm, at most +107. Whole-column optical depth over the file's
  sum, median: level 1.18 to 1.21, centred 1.000, slab 1.000.
- Verdict: worked for the scheme; the first cloud recommendation was wrong. For the driver: `shell='linear'`, the
  file's own P and T, one `BinnedCloud` per species and `row(P_k)`. Half a level of cloud position is 40 to 60 ppm
  in the mean, the cloud mass 2 to 8 ppm. "slab" follows the GCM's rule, within half a level of the GCM's own
  layers, and needs no change of `add_clouds.py`. The owner chose slab. The driver was switched and the 21 spectra
  computed again on 2026-12-15 (Counterparts `473d7b3`, records corrected in `a0ca92d` after the review; its
  notes.md, "striker's second-order scheme with the slab cloud input"). `cloud_scheme_check.py` and
  `cloud_inputs.py` here import the driver of `6ef92d9` (`half_level_up`, `level_clouds`), which `473d7b3` removed.
- Checked again on 2026-12-16 (an independent review): slab kept. Over the 18 cloudy files
  the whole-column optical depth at Q = 1 over the file's is 0.9996 to 1.0024 for slab and 1.17 to 1.23 for
  level. It also measured an item the first review had left open: each slab took half its table factor from
  the neighbouring level's row, so the cloud column was 0.76 to 1.03 of the file's at the four wavelengths
  checked. Fixed in Counterparts `2202008` (each half slab keeps its own row; the column is then within 0.0025
  of the file's), and the 21 spectra computed again with striker `74eb9ef`: they move by at most 0.14 ppm,
  because the table is flat where the limb is still transparent (its notes.md, "Each slab's own table row in
  the spectra driver").

## Performance

### Transmission on the workstation: RTX 6000 Ada GPU against 16 CPU cores, float32 and float64

- Tried: `runs/transmission_timing/time_transmission.py` on the workstation (striker `94e11dd`, jax 0.12.1 with the CUDA 12
  plugin, driver 535, CUDA 12.2). It times calls of a `TransmissionModel` (fast backend, geometry and compile reused)
  on the HAT-P-32b
  clear run. On the workstation that folder also holds `fort.2600` and `fort.5000`, which `read_rm` read there; their `|dp|`
  (0.072) differs from `fort.50`'s (0.076), so it is another snapshot. Tables: the 1609-wavelength cut, and a
  full-resolution 1-5 um cut (16096 wavelengths). GPU 0 with `XLA_PYTHON_CLIENT_PREALLOCATE=false`; CPU cores 8-23.
- Result, median time per call:

  | table | GPU fp32 | GPU fp64 | CPU fp32 | CPU fp64 |
  |---|---|---|---|---|
  | 1609 wavelengths | 36 ms | 94 ms | 1343 ms | 2315 ms |
  | 16096 wavelengths | 94 ms | 748 ms | 12967 ms | 23676 ms |

  - fp32 and fp64 depths agree to 0.003 ppm at most.
  - One-time costs: model build 0.3-2.3 s and first call 0.6-1.3 s on the GPU; the full table builds in 17 s.
- Verdict: worked. Transmission runs mostly in fp32 by default (striker turns float64 on globally but picks float32
  where it is safe), so the Ada's slow fp64 costs 8x on the GPU only when fp64 is asked for. The emission two-stream
  solve always runs in fp64; it is timed in "Emission: time per spectrum and where it goes".

### Profiling on the workstation with Nsight Systems

- Tried: `nsys profile -t cuda,nvtx` (2024.4.1, a user install), exported to SQLite and read
  with `runs/profiles/nsys_summary.py`. The runs are `runs/profiles/profile_striker.py` on the production table
  (49 T x 28 P x 31783 wavelengths, 0.5-12 um, built from `DATA/opacities_0p5_to_12um`) and the HAT-P-32b clear run
  (48 x 96 x 60),
  striker `94e11dd`, jax 0.12.1, GPU 0 (RTX 6000 Ada), CPUs 8-15. Reports: `runs/profiles/`
  (660 MB).
- Result:
  - GPU tracing works, and XLA writes its own NVTX ranges: one `XlaModule:` range per run of a jitted function and
    one `Thunk:` range per compiled operation, with the JAX call path in its name
    (`jit(f)/while/body/jit(searchsorted)/...`). That maps kernels back to striker code with no XLA dump.
  - A host-side range ends before the GPU does, because XLA queues kernels and returns. Time a call from the start of
    its range to its last kernel.
  - Tracing slows a call that makes many launches: the default transmission call takes 154 ms untraced and 278 ms
    traced (about 32,000 launch and copy calls). Do not read idle time from such a trace; use untraced A/B timings.
  - Ranges written by the Python `nvtx` package (0.2.17) did not reach the profile.
  - CPU sampling fails: `perf_event_paranoid` is 4 and needs root. `cProfile` covers the Python side.
- Verdict: worked. What it found is in the next entries.

### Transmission: where a call's time goes

- Tried: untraced timings of a reused `TransmissionModel` (fp32, one phase, no Doppler, no clouds, the default
  `kappa_blend='state'`), each the median of 10 calls, with the nsys kernel records to attribute them. "Device" is the
  jitted call until its result is ready; a full call adds 17-29 ms of host work and 3-4 ms to fetch the result. The
  experiments are monkeypatches in `profile_striker.py`: `--compare-all-search` (table bracket with
  `searchsorted(method='compare_all')`), `--chunk` (wavelengths per batch) and `--ray-sums`.
- Result, the table search:
  - The default call takes 154, 158 and 198 ms on the device in three runs (174-225 ms in all). That scatter
    between runs limits every single-run number below.
  - With the `state` blend, `_state_gas_dtau` calls the opacity with no `prep`, so `TableOpacity.prepare` runs inside
    every wavelength batch (475 times per call), though it does not depend on wavelength. Its two `jnp.searchsorted`
    calls are scan loops. Per call they cause about half of the 20,433 kernel launches and all of the 11,876
    device-to-device copies (15.4 GB).
  - With `compare_all` the same batches take 106 ms in both of two runs (9,508 launches, one copy). The spectrum
    does not change.
- Result, the batch size (device time per call, peak GPU memory):

  | wavelengths x batches | default search | `compare_all` | peak memory |
  |---|---|---|---|
  | 67 x 475 (`max_memory_gb=2`, the default) | 154-198 ms | 106 ms | 0.6-0.75 GB |
  | 150 x 212 | | 83 ms | 0.58 GB |
  | 303 x 105 (`max_memory_gb=8`) | 125 ms | 116 ms | 0.58 GB |
  | 497 x 64 | | 107 ms | 0.67 GB |
  | 1136 x 28 (`max_memory_gb=30`) | 74 ms | 72 ms | 1.14 GB |
  | 1987 x 16 | | 96 ms | 1.77 GB |
  | 3973 x 8 | | 84 ms | 3.23 GB |
  | 7946 x 4 | | 76 ms | 6.16 GB |
  | 15892 x 2 | | 66 ms | 12.0 GB |
  | 31783 x 1 | 83 ms | 82 ms | 23.7 GB |

  - The time is not monotonic in the batch size. 1136 is the best point that keeps memory low.
  - The memory estimate is far too high for this case. `batch_bytes_per_wavelength` assumes 18 arrays of one value
    per crossing, 25 MB per wavelength. The measured working memory is 0.5-0.7 MB per wavelength (36 to 50 times
    less), the size of the one stored array below; about 0.6 GB is fixed. Only one phase with no Doppler and no
    clouds was measured.
  - Batches of 67 and 1136 give bit-identical spectra (0.0013 ppm from fp64 at most). A batch of 15892 shifts it by
    -0.10 ppm (0.16 ppm at most). Inferred cause: the fp32 disc sum becomes a matrix product there
    (`gemm_fusion_dot` appears in the profile only at that batch).
- Result, the two heavy kernels (with `compare_all`: 73% of kernel time at a batch of 67, 93-95% at 303 and above):
  - `input_reduce_fusion`: the lookup, the exp and the pair sum, written out as an array of 175,680 x batch values.
    It costs 2.06 us per wavelength at a batch of 67, 1.19 at 1136 and 1.06 at 15892.
  - `input_concatenate_fusion`: the two ray sums of `_ray_sums`, reading that array. It costs 0.30 us per wavelength
    at a batch of 67 (47 MB array), 1.62 at 303 (213 MB) and 0.85-0.90 at 1136 and above.
  - `--ray-sums floor` replaces both with one reduction that stores no array. It gives wrong spectra and is only a
    bound: 29-31 ms at batches of 1136 and 15892 (one kernel, 0.80 us per wavelength), 88 ms at 67.
  - `--ray-sums split` is exact (it looks up and sums each ray's crossings as its own block; within 0.003 ppm of
    the standard path at the same batch): 45 ms at 15892, but 74 ms at 1136, and the first call takes 24 s to
    compile.
  - `--ray-sums barrier` (90 ms at 1136) and `onepass` (114-139 ms, 23 GB at 15892) are slower than the standard
    path.
- Result, precision: fp32 and fp64 depths differ by 0.0013 ppm at most (rms 0.0002 ppm). fp64 takes 974-1000 ms on
  the device at its default batch (30 x 1060), 6.2 times fp32.
- Result, the host side of a call (`cProfile`, 10 calls): `Atmosphere.validate` 16.4 ms (`_check_hydrostatic`
  10.9 ms), `check_covers` 2.3 ms, `_inputs` 7.8 ms. One compiled program runs per call, and repeated calls do not
  recompile. Per call 0.9 MB goes to the device and 0.7 MB comes back.
- Verdict: worked as a bottleneck study; no fix is in the code yet. In order: the search inside the batch loop
  (154 to 106 ms), the batch size (to 72-74 ms at 1136, which `max_memory_gb=30` already gives with no code
  change), then the stored array between the two kernels (bound 29 ms, no cheap exact form found), then the host
  checks (17-29 ms per call).

### Transmission with Doppler shifts on

- Tried: the same timing with `doppler=True`, `rotation_period_days=2.15` (batch 54 x 589, pad 3), traced once with
  the default search and once with `compare_all`.
- Result: 713 ms on the device untraced; traced, 725 ms, and 645 ms with `compare_all`. One kernel,
  `loop_gather_fusion` in the batch loop, takes 497 ms, 78% of kernel time (843 us per batch).
- Verdict: worked for where the time is; the cause is inferred. By the code, that kernel is the per-row shifted read
  in `_doppler_rows`. Doppler costs 4.6 times the plain call with the default search.

### Emission: time per spectrum and where it goes

- Tried: `spectra.emission` at phase 180 on the same table and run (clear sky, fp32 lookups; the solve is always
  fp64), timed, traced with nsys and profiled with `cProfile`. Also `wavelength_batch=256` and `1024`, and the
  module constant `BLOCK` patched from 64 to 512 and 4096 (`--emission-block`).
- Result:
  - 4.0-7.9 s per call over 14 runs, 12.4-17.3 s for the first call in a process. That is 25 to 45 times a
    transmission call. The first seven runs took 6.0-7.9 s and the later ones 4.0-4.6 s, on the same code; the
    cause is not known (the workstation was shared, but cores 8-15 were idle). The stage numbers below are from the first
    traced run (7.9 s); a second trace at 4.6 s gave 45% GPU use in the limb stage and 32% in the column stage.
  - The limb stage (`_r_emit`, a transit model's `limb_emission`) takes 2.6 s of wall time with kernels running for
    0.64 s (25%): 475 batches driven from Python, 27,550 launches, 32.8 GB of device-to-device copies.
  - The column stage (`_solve`) takes 4.5 s with kernels running for 0.83 s (19%): 497 calls of `_block_kernel`,
    one per 64 wavelengths (`BLOCK = 64` is fixed), 79,529 launches. Each block's intensities come back to the host
    for `_disc_sums` and go up again: 0.60 GB down and 1.17 GB up per spectrum. The layer loop runs 29,820
    iterations of 1-5 us kernels, and the same `searchsorted` scan loops run once per block.
  - Python: `_disc_sums` 2.15 s, device fetches 2.74 s, and 0.48 s to hash the table (`_table_fingerprint`) on every
    call.
  - `wavelength_batch` 256 and 1024 change nothing (7.6 and 7.4 s): it sets `lax.map`'s batch inside a block, not
    the block size.
  - `BLOCK = 512` gave 4.2 s per call (peak GPU memory 1.5 GB) and `BLOCK = 4096` gave 5.0 s (5.9 GB), one run
    each; at 4096 the host-side `_disc_sums` takes 1.66 s. The spectra of these two runs were not compared with
    the default.
  - A back-to-back repeat, 64 then 512 then 64 then 512, gave 4.18, 4.28, 4.10 and 4.28 s: a larger block does not
    help. The earlier 7 s to 4.2 s drop was the run-to-run change above, not the block size.
- Verdict: worked for where the time is. Measured: the GPU works for 20-45% of an emission call, and the block size
  makes no difference. Present on the host side, measured: the disc sums (1.1-2.1 s of a call), the device fetches
  (1.3-2.7 s), the 0.47 s table hash and 79,529 small launches. Which one dominates is not separated. Clear sky
  only (`_block_kernel`); cloudy emission uses `_point_kernel` and took 10.6 s in one run.

### Start-up costs and the compile cache

- Tried: stage timings of one process on the workstation, a `cProfile` of the model build, and two runs in a row with striker's
  on-disk compile cache on.
- Result:
  - Import 0.47-0.52 s, table load 0.95-1.4 s, `read_rm` 0.27-0.39 s, model build 2.0-2.8 s, first call
    0.76-0.97 s. A repeated call is 0.17-0.22 s. Building the table from the `.dat` files takes 29 s and saving it
    7 s, once.
  - Model build: 1.82 s of 2.96 s (under `cProfile`) is XLA compiling 61 one-operation programs, from `jnp` used
    eagerly in `level_geometry` and `_crossing_angle`.
  - One-shot `spectra.transmission` takes 0.87-0.90 s per call.
  - The compile cache did nothing as installed: JAX refuses to read entries without the `filelock` package
    (`Please install the filelock package to set jax_compilation_cache_max_size`), which striker does not depend on.
    With `filelock` 4.4.1 added to the workstation's env, a second process has a transmission first call of 0.46 s (from
    0.88 s; one run). Model build stays at 2.6 s. The emission first call shows no change beyond its scatter.
- Verdict: worked. For one spectrum from a cold start, start-up is 4.5-6 s against 0.2 s of computing. The model
  build is the largest part, and most of it is the one-operation compiles.

### Custom kernels: Pallas and CUDA through the FFI

- Tried: reading the JAX documentation (Pallas index, Pallas GPU quickstart, FFI page; JAX 0.12.1). No kernel was
  written.
- Result:
  - Pallas's GPU backend (Mosaic GPU) is documented for NVIDIA Hopper (H100) and Blackwell (B200) only, with
    matrix-product examples. The pages read do not mention Ada cards, autodiff or `vmap`. Not tested on the workstation.
  - `jax.ffi.ffi_call` runs a CUDA kernel from a C++ shared library built against jaxlib's headers. JAX does not
    differentiate through it: gradients and batching need their own rules.
- Verdict: not tried. The measurements above bound what a kernel could gain: the transmission lookup and ray sum
  (72 ms to at most 29 ms) and the Doppler shifted read (497 ms of 645 ms). Emission would not gain from one until
  its host loop is gone.
- Later (`d90938f`, hardened `284aa35`): a generic FFI launcher (`striker/rt/_ffi.py`, C++ handler
  `kernels/ffi_launch.cc`, built with g++ at first use) runs any NVRTC-compiled kernel inside jit, vmap and
  lax.map over vmap, on XLA's stream. Tests pass on the RTX 6000 Ada: results equal a plain call, nested vmap with
  mixed batching works (JAX 0.12.1; on 0.4.31 it did not).
- Emission kernels through it (`f6846f9`): limb_cuda.sums_ffi and column_cuda.flux_ffi, every per-call input an
  operand. Bitwise equal to the eager kernels (eager, jit, vmap with all inputs batched, lax.map over vmap) on three
  production captures. A compiled program cannot size shared memory from the rows a call uses, so the kernels take a
  static row budget (NaN over it). Per call, RTX 6000 Ada, 1372-row table: limb 39.5 ms (eager 38.9), columns
  18.8 ms (18.6) with a budget near the rows used (197-342); budgets above ~600 rows cost occupancy: all rows give
  107.7 and 35.8 ms. Moving the eager path onto the FFI is bitwise but needs the budget too: not done.
- Device bug fixed in the same commit: the kernels' supported() checked jax.default_backend(), not the arrays'
  devices (see the pure_callback entry below); a test shows the old rule accepted CPU arrays.

## Toward a 3D retrieval: what limits it

Goal: turn striker's post-processing into a 3D retrieval, for transmission and, ideally,
emission. These entries measure what one retrieval step costs today. Scripts:
`runs/retrieval_cost/retrieval_cost.py` and `runs/retrieval_cost/retr.sh`. Logs:
`runs/profiles/retrieval_*.log`. fp32, GPU 0, production table (31783 wavelengths), HAT-P-32b
clear run (48 x 96 x 60 = 276,480 cells) unless said otherwise; compile cache off
unless said otherwise. Not judged against oracle.md, which was empty then.

### One step as striker supports it today

- Tried: change the temperature field the supported way (`atm.with_temperature(T * s)`, which keeps each cell's
  pressure and rebuilds the altitude grid by hydrostatic balance), then compute a transmission and an emission
  spectrum, for s = 1.02 and 1.04.
- Result:
  - `with_temperature` takes 0.11-0.14 s. By its docstring it is NumPy.
  - It changes the altitude grid's values (top 25,049 km to 25,566 and 26,059 km; same shape).
  - A model built on the old atmosphere then refuses the new one: "the atmosphere's z grid differs from the model's".
    The crossing layout is laid out for one altitude grid, so this route needs a new `TransmissionModel` every step.
  - Per transmission step with the compile cache off: model build 0.25-0.27 s, first call 0.59-0.68 s, second call
    0.17-0.18 s, so about 1.1 s. With a warm cache (two runs, cloudy atmosphere, which does not change these costs)
    the new model's first call takes 0.26-0.27 s, so a step is about 0.8 s. The first call is therefore mostly
    compiling a new program for the new model.
  - Per emission step: 4.9-7.0 s on the first call after a new atmosphere, 4.0-4.3 s on repeats. The gap is
    consistent with striker's emission model cache (one entry, keyed on the grid) missing; not checked directly.
- Verdict: worked. On this route a step is mostly rebuilding, not physics: 4 to 6 times the 0.17 s of computing.

### Clouds are dropped when the temperature changes

- Tried: the same step on the cloudy run `compact_5_layers__Mg2SiO4` (read with `clouds=True` and the Mie tables in
  `cloudy_rt_code/transmission_code_master/SCATTERING_DATA`).
- Result:
  - Verified by printing: the clouds are `['Mg2SiO4']` before `with_temperature` and `[]` after. The code says why:
    `rebuild_hydrostatic` drops read_rm's per-cell cloud arrays, "since their placement follows the temperature"
    (`gcm.py:2166`); only clouds that are functions of (T, P) stay.
  - On the original atmosphere, one run: transmission 0.50-0.52 s per call (0.18 s clear) and emission 10.6 s (4.1 s
    clear; clouds put emission on `_point_kernel`). After the rebuild, clear-sky times.
  - Gradients through clouds were not run.
- Verdict: worked for finding the limit. A retrieval that changes T and keeps clouds needs a cloud model that is a
  function of (T, P) or of the new grid, not the GCM's fixed cloud arrays.
- Later (`c2a526b`): rm_cloud_tau and the conservative remap rewritten in JAX in place, so read_rm and the
  retrieval models share one copy; `striker.retrieval.RMClouds` gives each sample's clouds from its temperature.
  Forward outputs bitwise equal on 193 saved arrays. `jnp.cumsum` rounds differently from `np.cumsum` (3e-14
  relative); the remap sums level by level to stay bitwise. Not yet wired into the two retrieval models.

### Gradient through transmission

- Tried: the gradient of a chi-square of the depth with respect to the temperature field, and separately to the
  pressure field, at fixed altitudes: reverse mode batch by batch (`lax.scan` over wavelength batches, summing each
  batch's gradient), forward mode (`jvp`) along one direction, and plain `jax.grad` through `depth()`.
- Result (device time per call, median of 5; peak GPU memory):

  | batch | forward | one `jvp` | gradient in T | peak memory of the gradient |
  |---|---|---|---|---|
  | 67 x 475 | 162 ms | 245 ms | 362 ms (2.2x forward) | 0.67 GB |
  | 303 x 105 | 110 ms | 188 ms | 343 ms (3.1x) | 1.33 GB |
  | 1136 x 28 | 78 ms | 124 ms | 310 ms (4.0x) | 3.54 GB |
  | 1136 x 28, top extended 5 scale heights (60 to 80 levels) | 137 ms | 224 ms | 555 ms (4.1x) | 6.05 GB |

  - Each gradient covers all 276,480 values at once. The gradient in pressure (batch 1136) takes 421 ms.
  - Plain `jax.grad` through `depth()` fails: out of memory trying to allocate 125.8 GB on a 48 GB card. The batch loop
    must be differentiated batch by batch, which striker does not do.
  - Correct, along one direction each: the T gradient equals the forward-mode value (1.65192e6) and is within 0.02%
    of a finite difference (1.65221e6, fp32); the pressure gradient along ln P is 480,962 against a finite
    difference of 480,963. On the 1609-wavelength table on the Mac the fp32 and fp64 gradients agree (71483.4 and
    71483.5) and the plain gradient works.
  - Extending the top by 5 scale heights (needed: the top is opaque at 1659-1823 of 31783 wavelengths) raises the
    forward call by 76% (78 to 137 ms), the gradient by 79% and its memory by 1.7 times.
- Verdict: worked. The transmission core is differentiable in T and in P, and fast: 0.3-0.55 s for a full gradient.
  striker's own tests cover only fp64 on small grids; this is the first fp32 check on the production table. Doppler,
  clouds and several phases were not run.
- What follows for hydrostatic balance: `depth(T, P)` takes P at call time. A retrieval can therefore keep the altitude
  grid fixed and compute P from T inside JAX (hydrostatic integration down each column, anchored at a reference
  pressure), and differentiate through that. This needs no new model per step: a step is about 0.17 s, a gradient
  about 0.3-0.55 s. It needs a grid top tall enough for the hottest allowed state. No such function exists in striker
  (`with_temperature` goes the other way: fixed P, new altitudes). Proposed, not built.

### Gradient through emission

- Tried: `jax.value_and_grad` through one emission block kernel (`_block_kernel`: 64 wavelengths), with T feeding
  both the opacity lookup and the float64 solve.
- Result: it works. 8.4 ms against 1.9 ms forward per block; the slope matches a finite difference (6.65344e-4
  against 6.65343e-4) and is finite. Over about 497 blocks that is roughly 4.2 s of kernel time against 0.95 s forward
  (estimate: one block times 497).
- Not differentiable by reading the code (not run): `emission()` itself. Its limb stage (`limb_emission`, 475
  batches) and its column loop are driven from Python, with NumPy between the steps (`_disc_sums`, the host
  copies, the table hash).
- Verdict: worked for the kernel. A gradient of an emission spectrum needs the whole path (limb rays, blocks, disc
  sum) as one jitted function, which does not exist. The kernel is only part of a call: it runs for 20-45% of the
  4-8 s.

### Emission cost against the number of wavelengths

- Tried: `spectra.emission` (clear sky, fp32 lookups, fp64 solve, phase 180) on three tables of the same atmosphere,
  two runs each, 10 repeated calls per run.
- Result, time per call:

  | wavelengths | run 1 | run 2 | per wavelength |
  |---|---|---|---|
  | 1,609 (1-5 um, every 10th) | 305 ms | 364 ms | 0.19-0.23 ms |
  | 16,096 (1-5 um) | 2154 ms | 2420 ms | 0.13-0.15 ms |
  | 31,783 (0.5-12 um) | 4217 ms | 4163 ms | 0.13 ms |

  The cost is linear in the wavelengths with a fixed part of about 0.1 s. The first call in a process takes 7.8,
  10.1-10.3 and 12.4-13.3 s for the three tables.
- Verdict: worked. Emission cost is per wavelength, so the number of wavelengths is the largest single lever. Of the
  0.13 ms per wavelength, the traced kernels account for 0.044 ms (1.4 s of 31,783 wavelengths, one trace).

### Other forms of the two-stream solve

- Tried, in a scratch script (`runs/emission_fp32/two_stream_forms.py`, log
  `runs/profiles/two_stream_forms.log`), on the production table and the clear run's gas optical depths (2,352 columns
  x 60 layers per wavelength), GPU 0:
  - Clear sky. `thermal_pure_absorption` is the recursion `up = up * exp(-dtau) + source` up 60 layers, in float64.
    Its solution is `seed * exp(-tau_total) + sum_k source_k * exp(-tau_above_k)`, which needs no loop. Timed: the
    loop (`scan`), the closed form with `exp(-cumsum(dtau))` and with `cumprod(exp(-dtau))`, each in float64 and in
    float32. The float32 forms build the Planck scale in float64 per wavelength (`nu**3` overflows float32) and use a
    series for `1 - (1 + d) exp(-d)` below d = 0.1.
  - Scattering. The full `two_stream` (thermal only) with synthetic scattering (albedo uniform in 0-0.999 and
    asymmetry in 0-0.9 per cell, extinction = gas absorption / (1 - albedo)), with `_thomas_solve` swapped for
    parallel cyclic reduction, for `jax.lax.linalg.tridiagonal_solve` (cuSPARSE gtsv2) and for no solve at all
    (wrong answer; a bound).
- Result, clear sky, microseconds per wavelength (forward; gradient in T), for blocks of 64 / 512 / 2048 wavelengths:

  | form | forward | gradient |
  |---|---|---|
  | striker's block (scan, fp64) | 33.3 / 26.0 / 24.4 | 135 / 201 / 199 |
  | closed form, cumprod, fp64 | 31.8 / 27.8 / 26.6 | 130 / 129 / 115 |
  | closed form, cumsum, fp64 | 63.1 / 46.9 / 45.7 | 106 / 96 / 97 |
  | scan, fp32 | 13.3 / 7.9 / 7.1 | 67 / 145 / 147 |
  | closed form, cumprod, fp32 | 13.2 / 5.0 / 5.2 | 52 / 55 / 59 |
  | closed form, cumsum, fp32 | 7.6 / 4.7 / 3.8 | 27 / 29 / 37 |

  - Forward: in float64 removing the loop gains nothing (24.4 against 26.6), and a larger block gains 1.37 times
    (33.3 to 24.4). The forward cost is float64 arithmetic, not the loop or the launches. float32 gains 3.4 times
    with the loop kept (24.4 to 7.1), and the loop-free form a further 1.9 times (to 3.8). Over 31,783 wavelengths
    the column kernels take 0.77-1.06 s for striker's block and 0.12-0.24 s for the float32 closed form.
  - Gradient: the loop does cost here. The cumsum form in float64 is 1.3 times faster than striker's best (106
    against 135) with no change of precision, and in float32 5 times faster (27). The gradient of a scan gets slower
    per wavelength in larger blocks (135 to 201; 67 to 147 in float32), so the best gradient block is 64. Best
    against best over 31,783 wavelengths: 4.3 s for striker's block, 0.86 s for the float32 closed form.
  - float32 against striker's float64, three blocks of 64 wavelengths (start, middle and end of the table). Forward:
    at most 2.2e-6 relative per column and 7.3e-7 on the sum over columns per wavelength. Gradient of the summed
    intensity: at most 6.7e-5 per cell (cells above 1e-6 of the largest), and 3.4e-7 on the slope along T. The
    float64 closed forms agree with striker's to 2.4e-15, gradient included.
- Result, scattering, float64, microseconds per wavelength for blocks of 64 / 256:

  | tridiagonal solver | forward | gradient per block, ms |
  |---|---|---|
  | striker's Thomas scan | 136 / 124 | 51 / 238 |
  | cuSPARSE gtsv2 | 216 / 207 | 35 / 167 |
  | parallel cyclic reduction | 366 / 396 | 54 / 210 |
  | no solve (bound) | 82 / 76 | 16 / 56 |

  - striker's batched Thomas scan is the fastest forward solver of the three. The solve is 39% of the call (124
    against 76); the rest builds the system and the layer optics in float64. For the gradient cuSPARSE is 1.4 times
    faster than the scan.
  - cuSPARSE on the GPU and cyclic reduction differ from the Thomas scan by 2e-7 to 8e-7 relative. On the Mac CPU
    (LAPACK, 1609-wavelength table) the Thomas scan and JAX's solver agreed to 7.6e-12 and only cyclic reduction was
    off by 2e-7. So the two GPU alternatives are the less accurate ones on this system.
  - Not run: the scattering solve in float32. By the source, its growing exponentials are capped at exp(35), which
    float32 cannot carry with any accuracy beside terms of order 1.
- Verdict: worked. Clear sky: a float32 loop-free form is 4.4 to 6.4 times faster forward and 5 times faster for the
  gradient, and agrees to 7e-7; it is a numerics change, checked on 192 wavelengths of one atmosphere. Scattering: no
  other tridiagonal solver is faster forward, and the solve is at most 1.6 times of the call. A formulation that is
  safe in float32 (bounded layer reflection and transmission, no growing exponentials) is the untested candidate.
  These are kernel times of one block; a full emission call also has the host work and the limb stage.

### Clear-sky emission columns in float32 as one compiled program

- Tried, in a scratch script (`runs/emission_fp32/emission_fp32.py`, log `runs/profiles/emission_fp32.log`; the
  spectra file `emission_fp32_spectra.npz` is not kept): the thermal disc flux at all 31,783 wavelengths of the
  clear run, three ways.
  Reference: striker's `emission.solve` (float64 solve, 497 blocks of 64 driven from Python, disc sum on the host).
  Patched: the same driver with `_block_kernel` swapped for the float32 closed form above. Graph: one jitted
  function that loops over blocks on the device (`lax.map`), with the float32 closed form, the (T, P) bracket found
  once, and the disc sum inside, so only one number per wavelength comes back. The limb stage is striker's own in
  all three (it is float32 already, by its docstring).
- Result, median of 5 calls, GPU 0:

  | column stage | time | flux against reference | planet/star ratio against reference |
  |---|---|---|---|
  | reference | 2.17 s | | |
  | patched | 1.16 s | at most 5.0e-7 relative | at most 0.0008 ppm |
  | graph, blocks of 64 | 0.068 s | at most 5.7e-7 | at most 0.0017 ppm |
  | graph, blocks of 512 / 2048 | 0.101 / 0.105 s | the same | the same |

  - The ratio spans 2.1 to 7969 ppm. The median difference is 0.0001 ppm.
  - The two costs are about equal: float64 arithmetic about 1.0 s (2.17 to 1.16) and host work about 1.1 s (1.16 to
    0.07). The host work is, per block: launching the kernel from Python, copying 1.2 MB of intensities to the host,
    scattering them onto the full longitude grid in NumPy, sending that 2.4 MB back to the GPU for `disc_flux`, and
    fetching the sum.
  - The rest of a call is `setup`: 1.81 s per call (limb stage, table hash), unchanged here. A whole clear-sky call
    would go from about 4.0 s to about 1.9 s (sum of the two measured parts, not run as one call).
  - The reference is striker's default (float32 opacity lookup, float64 solve), not an all-float64 run.
  - Cold limit of the float32 form (`runs/emission_fp32/cold_grad.py`, first 64 wavelengths, from 0.5 um): with T
    scaled by 0.3 (coldest cell 419 K) intensity and gradient are finite. With T scaled by 0.1 (140 K) every intensity
    is 0
    and the gradient is NaN, while float64 stays finite: `expm1(h nu / k T)` overflows float32 above about 88.7,
    which at 0.5 um is below about 325 K. The Planck function written with `exp(-x)` would avoid it; not tried.
- Not run: the gradient of the graph form (plain `jax.grad` through 497 blocks may run out of memory, as it did for
  transmission), clouds, Doppler, other phases, other atmospheres.
- Verdict: worked for this hot atmosphere (coldest cell 1395 K). The column stage is 32 times faster and the
  spectrum matches to 0.002 ppm. After it, `setup` (limb stage, table hash) is 96% of a clear-sky call. The float32
  form as written fails for cells colder than about 325 K at the shortest wavelengths.

### The emission solve in float32 (striker change, branch isaac-dev)

- Why striker solved in float64: its docstring and README said float32 "loses ~40% accuracy (differences of Planck
  functions across thin layers)", measured on the tutorial grid at R = 1e6. Reproduced here in kind, not in size
  (`fp32_naive.py`, not kept; striker's own formulas in float32, 1609-wavelength table): up to 1.1% per column and
  4.7e-4 on the disc sum, worst at 1 um where 40% of layers have dtau < 1e-3. The 40% itself was not reproduced.
- Tried: the solve follows `dtype` (float32 by default). The thin-layer terms 1 - exp(-dtau) and 1 - (1 + dtau)
  exp(-dtau) use expm1 and a series below a dtype-dependent cut (`two_stream._thin_layer_terms`); the Planck function is
  `scale * exp(-x) / -expm1(-x)` with its frequency factors in float64; the full two-stream solve, its reflected-light
  system and the tridiagonal rows follow dtau's precision. Scripts: `runs/emission_fp32/fp32_compare.py`
  (`fp32_diff.py` and `fp32_rel.py` are not kept); results on the workstation in `runs/profiles/fp32/`.
- Result, old code (94e11dd) against new code, production table, GPU 0, one call each (timings scatter up to 25%):

  | case | fp32 new against fp64 old, per wavelength, max (99th pct) | old fp32 (lookup only) | time old -> new, fp32 |
  |---|---|---|---|
  | default | 1.1e-6 (6.9e-7) | 5.6e-7 | 4.0 -> 3.1 s |
  | top extended 5 scale heights | 1.3e-6 (8.3e-7) | 5.6e-7 | 5.7 -> 4.6 s |
  | T x 0.3 (cold) | 3.4e-6 (2.1e-6) | 2.3e-6 | 4.3 -> 3.4 s |
  | Doppler | 7.9e-5 (1.1e-5) | 7.9e-5 | 5.7 -> 5.0 s |
  | phase curve, 3 phases | 1.1e-6 (6.5e-7) | 6.5e-7 | 10.3 -> 7.4 s |
  | full_solve (tridiagonal, no scattering) | 1.1e-6 (6.9e-7) | 5.6e-7 | 7.3 -> 4.9 s |
  | cloudy, Mg2SiO4 compact (float32 scattering; dropped) | 9.3e-5 (3.8e-5) | 5.5e-7 | 10.4 -> 7.7 s |
  | cloudy, reflected light (dropped) | 9.2e-7 (6.0e-7) | 6.8e-7 | 18.5 -> 11.5 s (with thermal) |

  - The contribution function (by level, 60 x 318) differs by at most 5e-6 of its largest value.
  - float64 new against float64 old, per wavelength: at most 1.2e-13 (default), 3.5e-11 (phase curve), 3.2e-11
    (cold), 2.5e-11 (extended top); the contribution function by 5.5e-7 ppm of values up to 26 ppm, where layers at
    the DTAU_MIN floor were rounding noise in the old form (`runs/emission_fp32/fp64_rel.py`).
  - The clear-sky rows ran on an earlier revision of the patch; the final one changed only the cloudy path, the
    stellar Planck calls and docs. The final revision's default and cloudy cases were rerun: default unchanged,
    cloudy float32 equal to the old float32 to 5.8e-15 of the peak.
  - Gradient of the block kernel in T (1609 table, Mac): float32 against float64 at most 1.8e-5 per cell, 1.5e-8 on the
    slope along T, finite.
  - Toy column with albedo up to 0.99: the float32 full solve differs from float64 by 5e-3 (thermal) and 6.6e-4
    (reflected).
  - Tests (Mac CPU): before 676 passed, 55 skipped; after 678 passed, 55 skipped. The 55 need the tutorial data, which
    is on neither machine. Two tests changed: `test_planck_takes_float32` (a float32 temperature now gives a float32
    result, which underflows to 0 at h nu / k T = 160; the positive check moved to a float64 temperature) and
    `test_a_deck_below_the_grid_changes_nothing` (now in float64: it checks two solvers agree to 1e-7, below float32's
    rounding). Two added: a thin-layer column (old float32 form 1.9e-3 off, new 2.2e-7) and a finite Planck gradient
    at 140 K in float32.
  - The cloudy rows above are the float32 scattering solve, tried and then dropped. An independent review
    found float32 scattering errors of 3% (albedo 0.750001, the growing term's
    cancellation near lambda mu = 1, whose 1e-6 threshold ignores dtau), 4.7% (albedo 0.99, thin layers) and 36% (a
    column where running only the Thomas sweep in float64 brought it to 0.09%), and reflected light erased at the
    shortwave resonance lambda_sw^2 = 1 / mu_0^2 (1.2e-18 against 3.3e-11). Rerun here (script not kept):
    2.1% at albedo 0.750001 and 4.7% with four 1e-6 layers at albedo 0.99; the 36% and the reflected case were not.
    With the final rule (clouds keep a float64 solve) the cloudy spectrum in float32 matches the old one to 5.8e-15.
  - The review also found, not fixed (pre-existing, float64 too): the growing term's near-limit branch ignores the
    exp(35) cap, so its factor jumps from about 40 to 9.3e5 across the switch at dtau = 40; the limb stage's Planck
    uses float32 and 1 / expm1(x) even with dtype float64.
  - Timing again, back to back on the loaded workstation (load 16), default fp32: old 7.44-7.48 s, new 6.60-6.63 s per call.
- Verdict: worked for clear sky: float32 matches float64 at the lookup's 1e-6 level; 11-22% faster per call, since the
  host loop stays. Failed for scattering clouds, which keep the float64 solve. Commit 3dd42ab on isaac-dev, pushed
  to the fork (imalsky/striker); not merged upstream. The workstation's worktree had the same diff, uncommitted.

### Emission per call: single programs, table cache, GPU kernels (branch isaac-dev)

- Goal: a retrieval step (new temperature field on a fixed grid, `dataclasses.replace`), clear sky, phase 180,
  production table (31,783 wavelengths), one RTX 6000 Ada. Under 24 h for 1e5 steps needs <= 0.864 s per call.
  A later target is 0.1 s per call with the same results and no change to tests or resolution.
- Tried, as four commits on isaac-dev (pushed to the fork), each tested on the Mac (678 passed, 55 skipped):
  - 46e1920: the limb sweep and the column blocks each as one compiled program (`lax.map`, `lax.switch` by phase),
    the disc sum on the device (`_visible_flux`), the (T, P) bracket found once, the upward recursion unrolled.
  - b3a148d: the limb crossing rows re-ordered once per model (`_limb_row_order`) so the per-ray sums read
    contiguous blocks. Numerics change at float32 rounding: ray intensities up to 2e-7, spectra up to 3e-9.
  - ef91c9c: the table hashed once per call (SHA-256 in 8 MB parts on threads), the column solve's device table
    kept under that hash from a private snapshot, the thick-top warning computed on the device.
  - e932de7: the clear-sky column solve as one Pallas (Triton) kernel on the GPU (`striker/rt/column_kernel.py`).
  - 6352699 (not pushed): what does not depend on T kept between calls, each checked by an exact byte compare
    with a kept copy: the grid geometry and ray sampler with the sampled P on the device, the star flux, and the
    table fingerprint (byte compare on threads, ~7-15 ms, instead of SHA-256, ~55 ms). The limb `prepare` as one
    jit. Bitwise equal to e932de7 on 20 cases, 106 arrays (`runs/fast_emission/host/ref_cases.py`); in-place
    edits of P, z, lat, the table and changed arguments give the fresh-cache result bitwise (`stale_check.py`).
- Result, mean per call on the workstation (load about 16, GPU 0 sometimes shared with other jobs):

  | code | per call |
  |---|---|
  | 3dd42ab (start) | 6.63 s |
  | 46e1920 | 1.26-1.31 s |
  | b3a148d | 0.98-1.00 s |
  | ef91c9c | 0.848 s (30 calls) |
  | e932de7 | 0.689 s (20 calls); 0.68 s re-measured, GPU 0 idle |
  | 6352699 | 0.58-0.60 s (10 calls, GPU 0 idle): ~60 ms host, ~525 ms GPU stage (455 ms kernels) |
  | f81d6ca | 0.12-0.13 s (10 calls, GPU 0 idle): limb kernels 51 ms, columns 23 ms, host ~50 ms |
  | c7c71e5 | EmissionModel: 0.106-0.123 s, median 0.112 s (10 calls); bitwise equal to emission() |
  | c88b924 | EmissionModel: median 0.103 s (limb kernels 38 ms) |
  | 5156f13 | EmissionModel: 0.084-0.094 s, median 0.087 s; emission(): median 0.115 s (columns 18 ms) |

  - Same results: 9 configurations (default, extended top, Doppler, phase curve, contribution, cold, full_solve,
    cloudy, cloudy reflected) at ef91c9c against 3dd42ab, both dtypes: at most 3.7e-9 relative on spectra above
    1e-6 of their peak (contribution 1.1e-7 relative, 2e-13 of its peak); cloudy reflected 7e-16. Script
    `runs/emission_fp32/fp32_compare.py`; the files `base_3dd42ab.npz` and `fast2.npz` are not kept (their logs are in
    `runs/profiles/fast_emission/`).
  - Column kernel (`runs/fast_emission/check_columns.py`): intensities bitwise equal to the XLA path at four
    temperature fields and phases 180 and 100; spectra 9e-16 (float64 sum order). Column stage 0.17 s -> 0.03 s.
  - Where a call goes at e932de7 (`cProfile`, one call 0.72 s): limb sweep 0.45 s (GPU-bound, XLA), table hash
    0.064 s, other host work about 0.2 s (ray sampler, path lengths, `validate`, limb `prepare`, about 100 eager
    JAX ops, device fetches).
- Prototypes, not in striker (`runs/fast_emission/`):
  - `proto_limb_pallas.py`: the limb sweep as a Pallas kernel, sequential prefix sums per ray pair. Kernel 87 ms
    plus 44 ms of XLA ln kappa per call; spectrum within 3.3e-9 of the XLA path. With both prototypes in: 0.379 s
    per call (run with `max_memory_gb=30`; not re-timed at the 2 GB default).
  - The same kernel looking up the 4 table corners per crossing itself (no ln kappa array, `LIMB_FUSED=1`):
    166 ms, slower: about 1.3e11 crossing-wavelengths per second, a tenth of the arithmetic roofline. Gathers or
    transcendental calls (libdevice `expm1`, `pow`) are the suspects; not separated.
- Floors (estimates, checked by an independent review): columns 4.5e9 cell-wavelengths, about 4-10 ms of special
  functions; limb 1.1e10 crossing-wavelengths, about 8 ms of special functions and 36-45 ms of L2 gathers unless
  per-latitude opacities are shared. So 0.1 s is not ruled out; it needs a limb kernel near 50 ms and host work
  near 10 ms. fp16 is out: its 9.8e-4 rounding and 6.5e4 range cannot hold kappa or tau to 1e-6.
- Limb kernel experiments, standalone on one captured call (`runs/fast_emission/limb/`, `capture.py` saves the
  XLA sweep's inputs and result; times are the kernel alone, max rel vs XLA's limb sums):
  - Pallas (Triton) tiled kernels (`tiled.py`): plateau 125-145 ms, 5e-8. Stubbing the transcendentals and the
    gathers left 68 ms; Triton cannot stage the used table rows in shared memory. Verdict: failed, too slow.
  - CUDA (NVRTC through the driver API, ctypes), one thread per crossing-wavelength block (`limb.cu`): 170-200 ms,
    7e-8. SASS: ~230 instructions per crossing-wavelength, 27 global loads per crossing. Verdict: failed.
  - CUDA, one lane per ray pair, 16 wavelengths per lane in registers, the used table rows (290 of 1372 at T)
    staged in shared memory, each crossing's bilinear corners merged into one weighted sum of rows (4.8 rows
    on average), the rest of a ray skipped once its transmission is exactly 0 (`limb2.cu`): 46.6 ms, 1.4e-7.
    Its transmission as a running product of 1 + expm1(-dtau) was wrong (found in review): in float32 that is
    exactly 0 from dtau ~ 17 on, hiding hot gas behind an opaque crossing (65% off on a crafted layout). A
    product of exp(-dtau) drifted by +1.9e-7 (mean, vs float64). Kept: tau carried, transmission exp(-tau).
    Ablations (of the product version): Planck term 14 ms, expm1 5 ms, exp 1 ms; all three stubbed 19.8 ms.
    Planck by reciprocal or by exp - 1 above x = 0.5: no faster (47-50 ms).
    Verdict: worked; in striker as `striker/rt/limb_cuda.py` and `striker/rt/kernels/limb_emission.cu`.
- f81d6ca: those kernels (tau carried, 51 ms) as Transit3D.limb_emission's path on a GPU (float32, log blend, no
  clouds, deck, Doppler or returned rays); the merged rows are built on the device each call. Checks:
  - Inside emission(), six T fields (T, 0.5T, 0.8T, 1.3T, noisy, isothermal 1500 K) x phases 180/100/30 against
    the XLA path: limb sums <= 3.4e-7, fp_fs_ppm <= 9.5e-8, emitting_radius_m <= 8.5e-8 (wavelengths whose sums
    are above 1e-6 of the peak); the CUDA result repeats bitwise (`limb/check_limb.py`).
  - Against a float64 NumPy limb sum at 512 wavelengths (`limb/ref64.py`): at 0.5T phase 30 XLA float32 is off
    by up to 2.8e-7, CUDA by 9.8e-8; at T phase 180 4.6e-8 and 4.0e-8.
  - `tests/test_limb_cuda.py` (GPU only): CUDA vs XLA on an analytic grid with a non-gray table (fails at a 1e-3
    change in the transmission update); CUDA vs a float64 `_limb_kernel` on a layout with opaque cold crossings
    in front of hot ones (fails with the 1 + expm1 product: 0.65).
- c88b924: one lane per ray (not per pair); a warp's lanes share the ray level and side (f-major), so they step
  through the same crossing places. A ray stops once b_max x transmission < 2^-26 x its float32 sum at all 16
  wavelengths (b_max: B at the call's largest T, floored at FLT_MIN): later terms are under a quarter ulp, so the
  sums are bitwise those of a build without the stop (checked on two captures). Planck and 1 - exp(-d) by Taylor
  series below 1, Planck reciprocal with one Newton step, B = 0 above x = 88.72 as XLA. 51 -> 38 ms; vs float64
  at 992 wavelengths 7.8e-8 (XLA 2.8e-7); in emission() limb sums <= 3.2e-7 and fp_fs_ppm <= 1.0e-7 of XLA.
  Reviewed (independent): the skip bound holds; it fixed the x > 88.7 and subnormal-B cases.
  - Tried and dropped: per-wavelength values in shared memory (no change), `__launch_bounds__` for more blocks
    (46-71 ms, slower), batched slot loads (no change), 32 wavelengths per lane (54-86 ms, spills), 64-thread
    blocks (55 ms). Ablations without the stop: 49 ms; stencils from L1 instead of L2 40 ms; tail without
    transcendentals 33.5 ms. `--use_fast_math`: 42 ms before these changes, approximate exp, not adopted.
- f64178a: the driver, NVRTC and buffers moved to `striker/rt/_cuda.py`; cubin byte-equal, sums bitwise equal.
- 5156f13: the column solve and disc sum as CUDA kernels (`column_cuda.py`, `kernels/column_emission.cu`), the
  Pallas kernel kept as fallback. One lane per column, 16 wavelengths, used table rows (114-180) in shared memory.
  1 - e^-d and (1 - (1 + d) e^-d)/d by series below d = 1. 23 -> 18 ms. Against a float64 NumPy solve of the
  same float32 inputs (`columns/proto.py`): 5.5e-8 and 6.9e-8 on two captures (Pallas 3.6e-7, 4.0e-7: its
  `absorbed - d e` cancels above its series cut). Spectra vs Pallas path <= 3.9e-7 at 8 cases (`check_cols.py`).
  - Tried: series and branches as arithmetic selects (25 ms, slower: uniform branches skip work); 8 or 32
    wavelengths per lane (no change). Ablation: loads and bilinear only 5.1 ms; the rest is arithmetic.
- Early start in EmissionModel (`_Early` in emission.py): from the second call on, the limb runs on a thread
  (`_r_emit` with the last call's arguments) and the column kernels launch with the last call's Setup arrays,
  both before setup's checks; setup and `_solve` take them only if the arguments and arrays are the same objects
  (or equal) and the sampled T is bitwise equal. The CUDA kernels moved to a non-blocking stream of their own:
  on the legacy default stream every JAX sync in the checks (e.g. `_warn_thick_top`) waited for them.
  Per call (10 calls, median): columns early on the legacy stream 0.082 s; own stream 0.081 s; with the limb
  early too 0.072 s (0.068-0.074). Output bitwise equal to emission() (`host/time_model.py`); both early
  paths are taken from the second call on (checked by counting `_r_emit` calls per thread). Commits 9b087ff,
  e4b8ba6, f04680a. An independent review found a possible deadlock in the column workspace pool (a lock also
  taken by its finalizer), a Setup <-> _Early cycle that held a dropped model's device arrays until a full
  collection, and unused early work whose inputs were freed while kernels could read them; all fixed in
  f04680a, with output still bitwise equal.
- be97ba4: setup reuses the early start's ray samples of T and their device copies (one sampling, ~3 ms, and no
  device compare of T_solve): 0.066-0.067 s per call (median of 10, twice), bitwise equal to emission().
  Not done: `_check_hydrostatic` (7.4 ms, of which np.percentile 4.7 ms on 210k values; np.sort is 1.5 ms but an
  exact replacement would copy numpy's interpolation) - left, it only decides a warning.
- Verdict: 0.066 s per EmissionModel call at be97ba4; emission() alone ~0.10 s. GPU per call ~48 ms (limb 33, columns 12.5);
  the rest is host work (`validate` 13 ms, `_check_hydrostatic` 8 of it; ray sampling; `_inputs`) that the GPU
  now partly overlaps. 0.07 s needs a few ms more off the host path or the limb kernel.

### Per-call geometry for retrievals: tran3d.py ported, now striker.retrieval.Transmission3D (branch isaac-dev)

- Tried: ported a collaborator's tran3d.py retrieval model (Transit3DLive, columns_on_levels, PCAOpacity,
  GridOpacity) into `striker/rt/live_transit.py` and `striker/opacity/providers.py`, with the same names and
  signatures, at `94ce18d` and `fb9afbb`. Uses striker's G (6.67430e-11; tran3d.py has 6.674e-11). Moved at
  `1832742` to `striker.retrieval` (Transmission3D, AtmosphereState, on_altitude_levels), in SI units with Pa:
  float64 equal to the old module to 2e-15-4e-15, float32 within 2.1e-6 of the peak.
- Bugs found in the port (the original may share them; not checked again): (1) `level_area` (rho) averaged the padded wavelengths of
  the last batch: 5.6e-2 of the peak between batch sizes 128 and 300; fixed `37db52c`. (2) The pair superset was
  built from one evenly spaced atmosphere at zmax_ratio; lower or uneven atmospheres reached pairs outside it, which
  were dropped silently: depths off by up to 2.9e-3 relative (3 deg columns, 6 levels, top at zmax_ratio / 20).
  Fixed `293dfca` with the analytic reach (every level but the bottom up to phi_max); 4-6 % more pairs.
- Hydrostatics (`414cb73`): the port's own integration (ln P linear in z) replaced by the forward gcm routines made
  traceable (ln P linear in 1/r, exact for isothermal layers). Forward bitwise unchanged (150 gcm arrays); retrieval
  pressures move by up to 3e-5; an isothermal column is now exact to 1e-11 (was 1.7e-6 off).
- Doppler definition (`c28974e`, measured): Transmission3D projects each wind at its column's longitude, Transit3D
  at each crossing's. The exact-Doppler depths converge to Transit3D's at second order in the longitude step
  (RMS 0.591, 0.138, 0.0343 ppm at 10, 5, 2.5 deg; 2e-4 of the 174 ppm Doppler signal at 2.5 deg). Not a bug: the
  dense path-weight matrix merges a pair's crossings, so it cannot shift per crossing.
- Gradients (`c28974e`): Transmission3D needed no change; reverse-mode gradients in T, ln P, altitude, winds and
  PCA abundances match central differences. A base pressure exactly on a table node is a kink (14 % FD mismatch
  at every step), not a bug.
- Result: with G patched to tran3d.py's, bitwise equal to the original on synthetic PCA tables, under jit and
  lax.map over vmap, float32 and float64, all four Doppler modes, GridOpacity with and without P nodes, PCAOpacity
  with and without tonly, lat_weights, gray deck on and off, on JAX 0.12.1 and 0.4.31 (runs/tran3d_port/compare.py;
  compare2.py is not kept). With striker's G, absorbing areas move by 5.1e-5 relative. `pip install -e .` into a
  jax 0.4.31 / numpy 1.26 env changes neither. Second-order Doppler is within 0.18% of the exact-shift signal on the
  test table.
- Speed (RTX 6000 Ada, synthetic: 13 PCA species, 20000 wavelengths, 4 lat x 144 lon x 60 levels, 5 nodes, second
  order, precision highest, batch 2): 53.6 ms per sample. 5400 pairs; the path-weight matrix W is 4.4% nonzero
  (120 of 2700 pairs per ray on average), and a ray at level j reaches pairs at levels <= j only (57% of (ray, pair)).
- Stage timing at model3d.py's defaults (4 lat, 2.5 deg lon, 40 levels, 5 nodes, zmax 0.6, chunk 4096; 4760 pairs;
  20000 synthetic wavelengths, 13 PCA species, GridOpacity; RTX 6000 Ada; ms per sample, runs/tran3d_port/bench2.py):
  tran3d.py original, second order 44.0; port: second 44.2, first 36.0, exact 32.1, off 9.8; off with a flat
  opacity 4.3 (so the opacity grid costs ~5.5). Precision 'high' or 'default' instead of 'highest': 41. Batch 4-16:
  no change. Nsight, second order: 60% of GPU time is element-wise passes over (batch, nlat x npair, chunk) arrays
  (the shifted ln kappa per reference, K0 g1 and K0 (g2 + g1^2)); the matrix products are ~35%. Memory-bound.
- Verdict: worked for the port. On this GPU 'exact' is faster than 'first' or 'second'. Speed work is open.
- JAX 0.4.31 / numpy 1.26 suite at `be97ba4`: 6 fail, 675 pass. Four use np.trapezoid in tests or their helper
  (numpy 1.26 lacks it). The two limb-deck tests (now in test_limb_emission.py) assert bitwise equality and differ by 2e-7
  relative; they fail the same way on upstream `94e11dd` in that env. None is in the ported code.
- Clouds (`4dec725`): Transmission3D takes RMClouds; their extinction adds to the gas on each chord, unshifted and
  linear in kappa, as the forward Transit3D does. Bitwise equal to Transit3D (shell 'linear', kappa_blend 'linear',
  no drift) fed the same clouds through BinnedCloud and clouds.prepare, on the test table; the clouds change the
  depth by 0.3-0.9 %. Gradients through RMClouds.state match central differences. Not run in float32 or on a GPU.
  Same commit fixes a crash: Doppler 'exact' with wind and rotation off gave a scalar speed that did not broadcast.
- Settings and inputs (`1e35098`): one DopplerSettings for both models, checked when built (period 0 had raised
  ZeroDivisionError, a negative period was accepted, vmax = inf raised OverflowError); providers checked for dtype,
  nw and pad (a wrong wavelength count was accepted); the abundance row count is checked (an extra row was ignored).
  Default Doppler mode is now 'off'. Outputs bitwise unchanged (65 retrieval, 333 forward arrays).
- Independent review at `4dec725`, fixes in the next commit:
  descending latitudes were accepted by Transmission3D and gave negative band areas (depth off 18.7 % on an
  asymmetric state); lat_weights were only shape-checked (raw Gauss-Legendre weights sum to 2, not pi);
  PCAOpacity's cross-section sum underflowed to 0 in float32 in transparent windows, giving ln kappa = -inf, NaN
  gradients and a NaN Emission3D limb. Fixed by flooring the sum at finfo(dtype).tiny: bitwise neutral elsewhere
  (69 retrieval arrays); on the reviewer's case the float32 limb at that wavelength is 1.07e-2 ppm against 9.1e-7
  ppm in float64, on a 2800 ppm total. A float64 state on a float32 Transmission3D ran the lookup in float64 (now
  cast). The ln-uniform grid check was stricter than the forward tolerance and ran with Doppler off. The gray
  deck's gradient in cloud_top_pa is exactly 0 (step on whole cells): documented, not changed. Checked sound by
  the reviewer: the row budget, the custom_vjp wiring, the Doppler pad margin (bitwise with vmax at max|v|).
- Constructors regrouped (`144563f`): Grid and Starlight shared by both models, precision from the provider,
  Emission3D split by job (disc, limb, kernels, Doppler). Bitwise equal to the previous commit (114 arrays through
  the tests' helpers, 397 more on CPU, 239 on a GPU). On a GPU, two runs of the same retrieval gradients differ by
  up to 9.7e-6 unless XLA_FLAGS=--xla_gpu_deterministic_ops=true: GPU bitwise comparisons need that flag.
- Second independent review at `144563f`: one bug, introduced by the float32 cast of `11dbdbe`. A float64 state
  with a top level below ~1e-45 Pa became P = 0 in a float32 Transmission3D: NaN gradients in 'off' and 'exact',
  NaN depths in 'first' and 'second'. Fixed by flooring P at P_FLOOR as Emission3D does; the test fails without
  it. Doppler 'exact' in Emission3D, the limb pad fix and the regrouping were checked sound.
- Since `ed8095f` striker requires JAX >= 0.12.1, < 0.13, so the 0.4.31 checks above can no longer be rerun (the
  0.4.31 environments were deleted).

### Emission3D: 3D emission rebuilt per call in pure JAX (branch isaac-dev, `5b38431`, `5d6b581`, `5078dd9`)

- Tried: `striker.retrieval.Emission3D`, the disc of spectra.emission(slant_sampling=False) and the limb of
  Transit3D.limb_emission run on per-call geometry, from shared traceable cores of the forward code
  (fast_transit.crossing_rows, limb_sweep, emission.thermal_intensity, cell_widths). Gradient-safe forms
  (sqrt_pos, arccos_le1, arcsin_le1 in rt/geometry.py) give the same values as the clipped ones.
- Result: forward outputs bitwise equal on 101 saved arrays. Against spectra.emission(slant_sampling=False),
  float64: disc 5e-16, limb 7e-9 of the peak (the forward limb weights come from another XLA program). Gray
  atmosphere: error against pi (B0 + 2 B1 / 3) falls from 2e-4 (8 levels) to 8e-6 (64). Reverse-mode gradients in
  T, ln P, altitude and PCA abundances match central differences (1e-8 to 5e-5); before the gradient-safe forms the
  limb's altitude gradient had 10 NaNs. The optical-depth clip at DTAU_MAX = 30 gave a one-sided gradient;
  since `01def95` only the exponentials are clipped (a kink of size exp(-30)).
- Verdict: worked, plain-JAX path.
- Reflected light and RM clouds (`93a9423`): the disc runs the forward float64 two-stream with scattering, the limb
  adds the clouds' extinction, and reflected light is spread over the limb rays' tau = 2/3 radius. Against
  spectra.emission(slant_sampling=False), float64, three phases: thermal disc with clouds 2e-15, reflected light
  5.5e-9, limb 4e-8 of the peak, fp/fs 1.9e-7. Those hold with the forward radius blend set to the ln-kappa blend
  that Emission3D uses (the limb kernel's, and the one that works with PCA providers); with the forward default
  'state' blend the reflected light differs by 1.7e-6 on the test table (table-dependent, not measured on real
  tables). Gradients through RMClouds.state match central differences. Forward outputs bitwise equal (85 cloudy and
  reflected arrays, 183 earlier ones). Since `1e35098` reflected light is its own field, reflected_ppm.
- CUDA kernel path (column_cuda.flux_ffi and limb_cuda.sums_ffi in a call; float32, TableOpacity on a GPU, no
  clouds, deck or abundances): agrees with the JAX path to 2e-7 (disc) and 5e-7 (limb) relative on a small grid,
  4e-7 on the production case; jit, vmap and lax.map over vmap bitwise equal to single calls. Gradient by
  jax.custom_vjp whose backward is jax.vjp of the JAX path: equal to the JAX path's to 3e-6 of the largest gradient;
  forward mode raises TypeError. The plain-JAX outputs stay bitwise equal (16 arrays). Row budget from
  temperature_range: temperature nodes bracketing the range times all pressure nodes (the pressure has no range).
- Speed (HAT-P-32b clear, 48x96x60, 31783 wavelengths, one phase, float32, RTX 6000 Ada, median of 10, machine load
  ~60): EmissionModel 72.5 ms; Emission3D JAX path 1152 ms; kernel path 83 ms with the 700-2800 K budget (644 of
  1372 rows), 146 ms with every row, 60.5 ms with a 340-row budget (the rows a call actually touches are ~300).
  vmap of 4: 82 ms per sample, no gain, since the kernels run in turn. Compile 1.6 s (kernel) against 6.3 s (JAX).
  Verdict: worked. The budget no longer sets the speed: since `8291b85` each launch is sized for the rows the call
  uses, and a call takes 60 ms with any budget (see "The kernels' shared memory").
- Doppler 'exact' in Emission3D: ported from the forward emission code (disc: line_of_sight_velocity on the disc
  viewing angles; limb: fast_transit.los_velocity per crossing cell at the crossing's longitude). Against
  spectra.emission(slant_sampling=False, doppler=True), float64, three phases: disc 1.1e-13 relative, limb 6.6e-8 of
  the peak; with clouds and reflected light the limb is 1.6e-7 of the peak. Zero winds with no rotation is bitwise
  the Doppler-off result. The disc interpolates the shifted opacity linearly in wavelength (as the forward disc);
  a plain pixel fraction would differ from the forward disc by 5e-8 to 1e-7. Doppler takes the plain-JAX path.
- Forward bug found by that port, fixed: Transit3D.limb_emission with Doppler. The limb kernel's last sub-batch
  read nb * sub - n pixels past the chunk's Doppler padding; lax.dynamic_slice clamped those slices back, which
  moved that batch's real wavelengths. Reproduced on a table whose opacity changes at every pixel: up to 12 %
  against the one-batch result (runs/inverse_api/limb_pad/repro.py); 1e-3 of the peak on the Doppler port's
  test table. Only runs whose limb budget splits a chunk into sub-batches were hit. Fixed by edge-padding the
  gas ln kappa by nb * sub - n; forward goldens bitwise unchanged (101 + 183 + 150 + 85 arrays), the sub-batched
  result now equals the one-batch result to 1e-12.
- Emission3D against EmissionModel on that case: totals differ by up to 10.5 % at phase 180. EmissionModel uses
  slant sampling; Emission3D does not. On the same case (forward spectra.emission, 318 wavelengths at stride 100,
  phase 180) slant sampling on against off changes fp/fs by up to 8.0 %, median 2.8 %
  (runs/inverse_api/slant/slant_effect.py). So most of the gap is slant sampling (inferred; the residual was not
  isolated). Slant sampling is on the todo list.

### Slant sampling of the disc columns in Emission3D (`c9ae06c`)

- Tried: `Emission3D(slant_sampling=True)`, the new default, as in the forward code. Each visible column's cells
  are taken where its line of sight crosses each level of the call (`emission_disc.Disc.samples`, the forward
  sampler's angles and brackets on levels that change per call). Temperature and winds are blended bilinearly,
  pressure in ln P, the opacity is looked up on the blended state, a gray deck is placed by the blended pressure,
  a CloudState's extinction is blended and its Mie rows are the nearest cell's. Per-cell abundances are blended
  in the ln mixing ratio (the forward code has none). Both paths sample: plain JAX (one lookup per phase inside
  the phase loop) and the CUDA kernels (a second `prepare` on the sampled cells). The limb is unchanged.
- `rt.flux.disk_viewing_angles`: its arccos had no finite slope at the base of a column on the terminator, so
  the gradient with respect to altitude and r_planet was NaN. The angle there does not depend on the radii, so
  its gradient is now 0. Values bitwise equal to the old code on 4,106,592 inputs, eager and jit
  (`runs/emission_campaign/angles_check.py`). Slant sampling refuses a grid with a latitude row beyond 89.9 deg:
  a ray from a pole has no finite gradient.
- Result:
  - Against the default `spectra.emission`, float64, phases 0, 70 and 180, on a temperature field with a term
    odd in longitude: disc 4e-16, clear and with a gray deck (forward `gray_deck` with kappa = 1 / m). With
    Doppler shifts, and with RM clouds and reflected light: inside the same 1e-12 tolerance as with
    slant_sampling=False. float32: inside 1e-5. On that field slant on against off moves the disc by 5.6 %,
    0.8 % and 2.1 %.
  - Gradients of the disc (temperature, ln pressure, an altitude scale, the planet radius) match central
    differences to 1e-5 on a grid with a column on the terminator and a padded column. The test fails with the
    old viewing-angle code (NaN).
  - GPU: the kernel path equals the JAX path to float32 rounding (2e-6 tolerance), under vmap, and in the
    gradients of a chi-square.
  - HAT-P-32b clear, float32, phase 180, all in turn in one process on cores 56-63
    (`runs/emission_campaign/slant_time.py`, `slant_time_worktree.log`, run on the tree that became `c9ae06c`):
    Emission3D with slant sampling against the default EmissionModel: 1.1e-6 at most (it was 1.05e-1 without).
    EmissionModel slant on against off: up to 12 %. Median per call over three rounds: EmissionModel 78.6 to
    80.6 ms (slant on) and 80.1 to 81.4 ms (off); Emission3D 82.9 to 84.5 ms (on) and 82.6 to 83.8 ms (off);
    four phases 327 to 332 ms either way (the phases run one after another). Gradient in T: 8.2 s (on), 8.5 s
    (off), finite.
  - Memory estimate: with a 900-row table on 16 x 48 x 40 and 8 x 96 x 20 grids (clear and Doppler, 1 and 3
    phases, both dtypes) the compiled program's slope per wavelength with slant on is never above slant off, and
    at most 0.38 of `_memory_per_wavelength`. With more than one phase XLA also keeps the batch's slice of the
    table as a temporary (one value per table row and wavelength: 624 kB per wavelength for a 156104-row test
    table). The estimate does not count it; it is under 0.3 % of the disc part on the production case.
  - Review fixes (`25f006f`), from one independent review of the result: per-cell abundances of any shape are
    sampled on the rays (a per-latitude array had kept the grid's values: 0.28 % error), a test that the blend is
    of the ln mixing ratio, a cloudy slant gradient test, `slant_sampling` must be a bool. The review found the
    sampler equal to the forward one for every field, and slant off bitwise unchanged on CPU. Its mutations were
    caught by the tests, except the tie rule of the nearest Mie row (no test).
  - Proofs at `c9ae06c` against `dd29c82` (`runs/emission_campaign/proofs_c9ae06c/`): the test list is the old
    1115 tests plus 6 new; CPU suite 1020 passed, 101 skipped; GPU files 71 passed, 1 skipped; 795 golden arrays
    bitwise equal; kernel captures 60 CUDA and 135 Pallas arrays bitwise equal (they call with slant off). The
    suites at `25f006f` ran with the next change (the row-count read-back).
  - Records: `runs/emission_campaign/angles_check_25f006f.log`, `memory_slope_25f006f.log`.
- Verdict: worked. Emission3D now matches the default forward model (1.1e-6 on HAT-P-32b) at no cost in time.

### The kernels' shared memory: a pressure range (failed) and the row count read back (`8291b85`)

- Background: a kernel block stages the table rows a call uses in shared memory, and the GPU runs fewer blocks at
  once when each asks for more. A jit program sized the memory for a budget (`max_table_rows`), not for the call.
- Tried first: a smaller budget from a pressure range. Failed. On HAT-P-32b the state touches 295 rows (288 to 308
  over temperature scales 0.95 to 1.04; the sampled disc cells 174 to 188), but they span 23 temperature and 23
  pressure nodes of the 49 x 28 table, so a rectangular budget is 529 rows. Median per call against the budget
  (`runs/emission_campaign/budget_sweep_c9ae06c.log`): 300 to 340 rows 60 to 62 ms (300 gave NaN at 1 of 10
  states), 400 and 450 rows 65 ms, 529, 600 and 644 rows 83 ms. A 529-row budget gains nothing.
- Then: the FFI launcher reads the row count back from the device (`_ffi.launch`, `shared_count`; the handler
  copies the count on XLA's stream, waits, and launches each batch element with max(count x bytes per row, least)
  bytes, at most the budget's). `max_table_rows` stays as the limit: a call over it gives NaN. The handler must not
  be recorded in a CUDA graph (it declares no trait).
- Result (`runs/emission_campaign/readback_time_worktree.log`, the tree that became `8291b85`; one process, cores
  56-63, GPU 1, load average 23 to 28): Emission3D one phase 59.7 to 60.4 ms with the 644-row budget and 59.2 to
  61.9 ms with every row (it was 83 and 146 ms); four phases 240 to 249 ms (330); vmap and lax.map of four states
  240 to 251 ms; EmissionModel 71.7 to 79.8 ms in the same process. Outputs bitwise equal between the budgets,
  between vmap and lax.map, and between a vmap element and the single call. Against EmissionModel 1.1e-6.
  Gradient 8.3 s (unchanged: it is the JAX path).
- Where the 60 ms goes (`kernel_split_worktree.log`): disc columns 17.9 ms, limb 40.2 ms, both 58.4 ms. The
  kernels run one after another on the GPU and there is no host work between them. So EmissionModel's early
  start (limb on a thread, columns launched before the checks end) has nothing to give Emission3D: not built.
- Tests: a test kernel reports its own dynamic shared memory (`%dynamic_smem_size`), so the size of every launch
  is checked exactly: per batch element, with a count shared by the batch, with two batch dimensions, at the least
  and at the most. The count is written by a slow kernel (15 ms) just before the launch. The emission kernels
  against the eager ones on calls that use 4, 722 and all 900 rows of a table; the sizes `flux_ffi` and `sums_ffi`
  ask for against the eager kernels' for every row count.
- One independent review of the result: sound, no required change. Its mutations: reading the count of the wrong
  batch element and reading on another stream were caught; dropping the least size was caught only by the size
  test (a result cannot show an undersized launch, and compute-sanitizer does not see it either); dropping the
  explicit wait on the stream was not caught, because the driver's copy to pageable memory already waits. The
  wait stays: the API does not promise that. Its HEAD-against-change comparison: 16 limb and column outputs
  bitwise equal.
- Proofs at `8291b85` against `dd29c82` (`runs/emission_campaign/proofs_8291b85/`): test IDs, 1 removed and 12
  added (7 from the slant commits, 5 here); CPU suite 1021 passed, 105 skipped; goldens `GOLDENS-PASS`; GPU suite
  75 passed, 1 skipped; kernel captures 60 + 135 arrays compared, 0 differ.
- Verdict: worked. Emission3D is now faster than EmissionModel on the clear case, with no setting to tune.

### The gray deck on Emission3D's kernel path (`dbf2cc4`)

- Tried: a call with `cloud_top_pa` took the plain JAX path. Now the column kernel adds a gray kappa per cell
  (`(gas + gray) * path`, then the same clips) and `limb_pack` carries a gray optical depth per crossing (the
  cells' kappa weighted by their path lengths, formed in JAX), added to the gas's before the 1e30 clip. A runtime
  flag (`has_gray`) keeps a call without a deck on its old arithmetic. The deck joins the limb's skip bound, so a
  NaN top still reaches the sums. The gradient is the JAX path's, as before, so a deck call on a kernel model is now
  reverse mode only.
- Result (`runs/emission_campaign/kernel_cases_deck_worktree.log`, HAT-P-32b, deck at 0.1 bar, float32, GPU 1):
  Emission3D with the deck 59.6 ms per call (1402 ms before); clear 59.7 ms (unchanged); EmissionModel with a deck
  7295 ms (not touched). Kernel against JAX path with a deck: within `PATH_RTOL`, slant on and off, vmap, and
  the chi-square gradients (`tests/test_retrieval_emission_gpu.py`).
- Review (independent): sound with changes. Its runs: decks with tau near 1
  agree to 7e-8; tops above, below and on a cell's pressure 2e-8 to 7e-8; a NaN top gives NaN on both paths;
  three mutants (limb ignores the deck, deck moved one crossing, slant branch uses the grid's deck) each fail the
  new test; 60 kernel captures bitwise equal to `8291b85`. Adopted: the stale docs sentence, shape checks of the
  gray argument, a NaN-top case.
- Proofs at `dbf2cc4` against `8291b85`: test IDs 0 removed, 3 added; CPU suite 1021 passed, 108 skipped; goldens
  `GOLDENS-PASS` (795 arrays); GPU suite 78 passed, 1 skipped; kernel captures 60 + 135 compared, 0 differ
  (`runs/emission_campaign/proofs_dbf2cc4/`).
- Verdict: worked.

### Doppler shifts on Emission3D's kernel path (`bb5109d`, with `d917d9e`)

- Tried: a model with `DopplerSettings('exact')` took the plain JAX path. Now the column kernel has a shifted
  variant (`column_partial_shifted`): a staged table row holds 16 + 2 pad wavelengths, a cell's tile offsets
  carry pad + its whole-pixel shift, and each wavelength blends two neighbouring pixels of the bilinear log10
  kappa by the cell's wavelength-linear weight (17 lookups per cell, not 32). The limb kernels take a pixel and a
  fraction per crossing cell: a slot is a table row at one pixel (key row x (2 pad + 1) + pixel), 32 slots a
  crossing in place of 16, and `limb_partial` itself only stages wider rows. `pad = 0` keeps every unshifted call
  on its old arithmetic. Emission3D passes the winds through its custom gradient, so the gradient (the winds' too)
  and `doppler_over_vmax` are the JAX path's.
- Found on the way (`d917d9e`): `fast_transit.doppler_rows` and `_row_slices` gave a shift below the padding a
  negative slice start, which `lax.dynamic_slice` takes from the row's end: a red shift past the padding read the
  row's last pixels (up to 1.2e-2 in the disc and 2.1e-2 in the limb on the test grid with winds 8 times too
  fast). Both now clip the start; shifts inside the padding are unchanged. Only speeds counted in
  `doppler_over_vmax` were affected.
- Result (`runs/emission_campaign/kernel_cases_doppler_worktree.log`, HAT-P-32b, winds and rotation, pad 4,
  float32, GPU 1, median of 5 calls): Emission3D with Doppler 78.8 ms per call (2040 ms on the JAX path at
  `dd29c82`); clear 59.0 ms and gray deck 60.7 ms (unchanged); EmissionModel with Doppler 2496 ms (not touched).
  Kernel against JAX path on the test grid: 1.4e-7 at most in the disc and the limb, with winds inside the
  padding and 8 times faster (clipped on both sides), slant on and off, with a deck, vmap, the count above vmax
  and the chi-square gradients (`tests/test_retrieval_emission_gpu.py`). Whole-pixel shifts against the kernels'
  own calls on a table moved by hand: `tests/test_ffi_emission_kernels.py`.
- At production scale (`runs/emission_campaign/kernel_vs_jax_worktree.log`, HAT-P-32b, phases 0, 90 and 180,
  budget 644 rows): kernel against JAX path at most 3.1e-7 in the disc, 2.9e-8 in the limb and 2.7e-7 in Fp/Fs
  (largest difference over the largest value of each output), for the clear model, the deck at 0.1 bar and
  Doppler shifts (pad 4, largest wind 9.3 km/s, none above vmax).
- Limit: the wider rows cut the rows that fit a block's shared memory from 1488 to 1011 at pad 4, the production
  grid's with the default vmax (1099 at pad 3, 872 at pad 6; read from the device). The production table's 1372
  rows then need a `temperature_range`; without one the model logs why and runs the JAX path.
- Review (one independent reviewer, of `207bd2c`, `d917d9e` and `bb5109d`): sound with changes. Adopted in
  `57cf8a0`, `e7eb803` and `4035340`: (1) with several wavelength sub-batches the JAX limb clipped a shift past
  the padding only in the first and last batch, so kernel and JAX limbs differed by up to 1.0e-2 above vmax
  (reviewer's run: chunk 40 in 5 batches of 8); `_limb_kernel` now clips each cell's pixel, and a test compares
  1, 3 and 4 batches with a hand clip. Shifts inside the padding are unchanged. (2) The tests could not tell the
  disc's wavelength-linear blend weight from the pixel fraction (they agree to dlnlam / 8); a test on a coarse
  grid (dlnlam 3e-3) now fails by 1.4e-5 against a tolerance of 2e-6 when the kernel is given the fraction. (3)
  No test checked the value of a gray term that is not opaque; one now compares a gray kappa per cell with a
  table of that kappa, in both kernels. (4) `bb5109d` removed the constant `kStride` that `tests/test_package.py`
  read: the CPU suite failed there (1 test) until the fix. The reviewer checked the unshifted path bit for bit
  (44 arrays), the indexing, slot counts and shared-memory sizes, and NaN winds.
- Proofs at `bb5109d` against `5684242` (`runs/emission_campaign/proofs_bb5109d/`): test IDs 1 removed (the
  test that a Doppler model takes the JAX path), 5 added; CPU suite 1 failed (the `kStride` test above), 1021
  passed, 111 skipped; `GOLDENS-PASS`; GPU files 81 passed, 1 skipped; kernel captures 60 + 135, 0 differ.
- Proofs at `4035340` against `bb5109d` (`runs/emission_campaign/proofs_4035340/`): test IDs 0 removed, 3 added;
  CPU suite 1023 passed, 113 skipped; `GOLDENS-PASS`; GPU files 83 passed, 1 skipped; kernel captures 86 (26 new:
  the gray and Doppler cases) + 135, 0 differ.
- Verdict: worked.

### The retrieval deck's kappa: 1 / m against the forward code's 1e6 / m (`207bd2c`)

- Tried: `retrieval/clouds.py` gave the gray deck kappa = 1 / m; the forward `gray_deck` defaults to
  `clouds.OPAQUE_KAPPA` = 1e6 / m. Both measured on HAT-P-32b (float32, deck tops 0.1 bar and 10 mbar, phases 0,
  90, 180; `runs/deck_kappa/`).
- Result, kappa 1e6 against 1 (`production_74684d8.log`): Emission3D disc at most 1.1e-6, limb at most 2.1e-3,
  Fp/Fs at most 8.5e-4 (phase 0, top 10 mbar; the limb is up to 67 % of Fp/Fs there); Transmission3D depth equal.
  Against the forward model with its default deck (`against_forward_74684d8.log`): disc 1e-6 to 2e-6 with either
  kappa; Fp/Fs up to 2.0e-2 (0.1 bar) and 4.1e-2 (10 mbar) at phase 0, 5.6e-3 at phase 90 and 9e-4 at phase 180,
  the same for both kappas to 2 %. On the float64 test atmosphere the disc equals the forward default deck to
  1e-16 with 1e6 and to 2.5e-7 with 1.
- Verdict: worked. The retrieval deck now uses `OPAQUE_KAPPA`, in Emission3D and in Transmission3D (one
  function, `retrieval/clouds.gray_deck_kappa`). The value was never the difference that matters:
  that is the limb, where the forward code makes the deck a surface at its interpolated top and the retrieval
  models blend extinction on whole cells (todo.md).
- Reference: the change moves the six Emission3D deck arrays of the golden set `regroup_head_numC.npz`
  (`e_float{32,64}_deck_{0,1,2}`: up to 2.5e-3, 2.1e-7 and 9.3e-3 relative); the other 108 arrays of the set and the
  five other sets are bit for bit equal at `207bd2c` (`runs/emission_campaign/proofs_207bd2c/golden_before_regen.log`).
  The set was saved again at `207bd2c`; the old file is beside that log.
- Proofs at `5684242` against `dbf2cc4` (`runs/emission_campaign/proofs_5684242/`; they cover `529af5e`,
  `74684d8`, `207bd2c` and the kernel refactor `5684242`): test IDs equal; CPU suite 1021 passed, 108 skipped;
  goldens `GOLDENS-PASS` with the new reference; GPU suite 78 passed, 1 skipped; kernel captures 60 + 135
  compared, 0 differ.

### Emission3D's gradient through adjoint kernels (`8d9f189`, `a925da6`, `c02eddd`, fixes `72b6831`, `c6b7f18`)

- Tried: reverse mode of the column and limb kernels by hand-written adjoint kernels, in place of `jax.vjp` of
  the plain JAX path. Each lane walks its column or ray twice more per wavelength tile and stores nothing per
  wavelength: float32 partial sums per group of tiles (32 column, 128 limb), reduced in float64. They sit behind
  `jax.custom_vjp` in `column_cuda.flux_ffi` and `limb_cuda.sums_ffi`, for every input but the table and the
  wavelengths; Emission3D's own custom gradient now calls them, with the deck and the Doppler shifts.
- Result, time (`runs/emission_campaign/grad_adjoint_time_c6b7f18.log`, HAT-P-32b 48x96x60, 31783 wavelengths,
  float32, GPU 1, cores 8-15, load 15, median of 5): gradient of Fp/Fs in T 338 ms clear (disc 101, limb 242),
  325 ms with a deck, 487 ms with Doppler (disc 108, limb 381); in every field 352, 340 and 499 ms. The forward
  calls take 60.6, 57.1 and 80.3 ms, so a gradient costs 5.6 to 6.1 calls. Before: 9.80 s clear on the JAX path
  at `4035340`; a launch with empty kernels, the floor of this design, took 59 ms (both in
  `grad_floor_4035340.log`). Peak GPU memory 1.38 GB clear and with a deck, 2.24 GB with Doppler.
- Result, accuracy against the float64 JAX path at production scale (`grad_adjoint_exact_c6b7f18.log`, phase 180,
  cotangent spectrum minus a hotter spectrum, and the same with random signs; largest error over the largest
  entry of each field): kernel at most 2.1e-5 (disc pressure, random signs) and 2.0e-5 (disc `vel_ew`), limb at
  most 1.4e-5 (`vel_ns`), temperature at most 5.8e-6. The float32 JAX path on the same cases: at most 1.9e-4
  (limb temperature with Doppler), 9.3e-5 clear. Kernel against the float32 JAX path
  (`grad_adjoint_time_compare_c6b7f18.log`): every field within 6.2e-6. The deck's `cloud_top_pa` gradient is 0
  on both paths (a whole-level deck), so that comparison tests nothing.
- Unit tests (`tests/test_ffi_emission_gradients.py`, against a float64 solve of the same arithmetic): column
  within 2.4e-5, limb within 4.0e-5 (thin-to-opaque rays; the other six cases 1e-6 to 1e-5).
- Review (one independent reviewer, of `4035340..c02eddd`): sound with changes. Adopted: (1) `72b6831`: the limb
  adjoint summed a bracket weight's cotangent as a difference of two table rows' absolute sums, which cancels
  on a table smooth in T and P (a table step of 1e-4: error 6.4e-4, over the test tolerance). A slot now sums
  mix x (row - the crossing's first row at the same pixel). The same table then gives 3.3e-6; production limb
  temperature went from 4.8e-6 / 9.8e-6 to 6.9e-7 / 5.3e-6 (`grad_adjoint_exact_old_limb_c6b7f18.log` holds the
  old kernel). Cost: limb gradient 225 to 242 ms clear, 334 to 381 ms with Doppler (old kernel's times:
  `grad_adjoint_time_worktree.log`). (2) `72b6831`: a crossing
  with no path took table rows it never read, so a call could go over its row budget for nothing; it takes none
  now. (3) `c6b7f18`: the column adjoint gave 0 x inf = NaN where a layer's depth overflows float32. (4) The docs
  now state measured accuracy, and the row limit of a block: 1487 at pad 0 and 1011 at pad 4, the smaller of the
  forward and adjoint kernels' (read from the device). Not adopted: the Doppler fraction's cotangent is still a
  difference of two absolute sums (equal to the float32 JAX path in the tests).
- Tried and not adopted: a compensated (two-sum) running depth in the limb adjoint (+3 % time; thin-to-opaque
  4e-5 to under 1e-6; `limb_emission_compensated.cu`); a one-entry cache of the reference row (no gain); the
  reference offset packed in 16 bits (380 to 375 ms); fewer registers in the column adjoint, `--maxrregcount`,
  other tiles per group (no gain).
- Limits: (1) on a table 1e-4 smooth with shifts of 55 to 60 pixels and a random-sign cotangent the gray and
  shift cotangents are off by 1.1e-4 to 1.3e-4 (scratch case; the float32 JAX path is at 2e-5 there): the forward
  ln dtau cancels (mix -57 against offset +58). With a one-signed cotangent the same case gives 1.4e-6 to
  3.7e-6. (2) The test model's wind gradients against the float32 JAX path vary from 4e-5 to 9.4e-5 between
  processes, because the JAX path's limb does not repeat bit for bit between processes; the kernel path does.
  The winds' test tolerance is 3e-4 for that reason; the other fields' went from 1e-4 to 2e-5 (measured 3.4e-6).
  (3) Read as correct but not reached by a test: the limb's temperature floor and dark branch, a column call
  without gray, a depth of 1e30 or more.
- Proofs at `2ff3273` against `4035340` (`runs/emission_campaign/proofs_2ff3273/`): test IDs 0 removed, 19 added
  (the gradient test file); CPU suite 1023 passed, 132 skipped; `GOLDENS-PASS`; GPU files 102 passed, 1 skipped;
  kernel captures 86 + 135, 0 differ (the forward kernels' bits are unchanged).
- Verdict: worked. A gradient costs about six forward calls, not one.

### Forward emission with Doppler shifts or an opaque deck on the kernels (`b76af78`..`b69956c`, `b8fa5a5`)

- Tried: the forward `EmissionModel` / `emission()` with Doppler shifts or a gray deck ran the 'point' kernel in
  the disc (per-wavelength lookup; float64 two-stream with clouds) and the XLA limb. Now the disc runs
  `column_cuda.flux_ffi` (the kernels Emission3D uses) for Doppler shifts and for clouds that are gray and do not
  scatter, and the limb runs `limb_cuda.sums_ffi` for Doppler shifts and for an opaque deck. No `.cu` file
  changed. The deck on the limb stays the forward code's hard surface: its depth goes in as the kernels' gray
  depth, and the surface temperature of a near-side crossing below the deck replaces the crossing's temperature
  between the two launches (`fast_transit.limb_surface`, built from the XLA kernel's own arithmetic, now in
  `_crossing_means` and `_deck_on_crossings`).
- Checked first (`runs/emission_campaign/forward_kernel_checks/deck_w0.py`): float64 `two_stream` with w0 = 0
  equals `thermal_pure_absorption` to 1.2e-15, and the reflected light of an albedo-0 deck is exactly 0. So the
  float32 kernels replace the float64 solve for such clouds.
- Result, time (`runs/emission_campaign/forward_split_2ff3273.log` and `forward_split_b69956c.log`, one script,
  HAT-P-32b 48 x 96 x 60, 31783 wavelengths, float32, phase 180, GPU 1, cores 24-27, median of 3 calls):
  Doppler 2999 ms to 113 ms (disc 2303 to 20, limb 630 to 61, rest 67 to 33); deck at 0.1 bar 7983 ms to 88 ms
  (disc 7406 to 20, limb 554 to 42); clear 78 ms to 76 ms (not changed). Both models in one process at
  `b69956c` (`kernel_cases_b69956c.log`, median of 5): EmissionModel clear 77.9 ms, deck 86.8 ms, Doppler
  111.9 ms; Emission3D 59.6, 56.9 and 80.0 ms. The same at `b8fa5a5` (`kernel_cases_b8fa5a5.log`): 76.8, 78.1
  and 114.8 ms; 58.2, 55.5 and 77.2 ms. No fallback was counted or warned about.
- Result, accuracy at production scale (`forward_kernel_accuracy_a024864.log`, phases 0, 90, 180; largest
  difference over the largest value): kernel paths against the float64 model at most 2.8e-7 in the disc, 2.9e-8
  in the limb and 1.6e-7 in Fp/Fs, with Doppler and with the deck. The float32 slow paths they replace were
  7.9e-8 from float64 with the deck, but 3.1e-5 to 4.9e-5 in the disc (1.1e-5 to 1.8e-5 in Fp/Fs) with Doppler:
  the 'point' kernel shifts float32 wavelengths. So a float32 Doppler spectrum on a GPU moved by up to 4.9e-5,
  toward float64. On the test grid: disc 4.9e-7, limb 9.6e-8, Fp/Fs 3.8e-7 at most
  (`tests/test_emission_kernel_features.py`, tolerance 2e-6).
- The rest of the call (`a024864`): the winds' line-of-sight speeds and the speed check are kept between calls
  with the same winds, the Doppler prepare and the deck depth are one jit each on the kernel path, and the deck's
  top is computed once. Left: about 26 to 33 ms of host work per call against 20 ms clear.
- Tests can fail (`forward_kernel_checks/test_mutants.py`): without the deck's surface temperature the limb of
  the test's 'deck' case is off by 6.0e-2, without its depth by 3.7e-2. A flipped shift sign gives 3e-3 to 6e-3
  and a halved speed 9e-4 to 1.9e-3 (reviewer's runs). Not reached by any test or by production: giving far-side
  crossings the surface too changes nothing (`limb_far_side_mutant_a024864.log`, decks at 0.1 bar and 3 mbar, 3
  phases: 2.8e-8 to 3.8e-8 both ways), because those crossings sit behind an opaque near side.
- Review (one independent reviewer, of `2ff3273..a024864`): sound with changes. Adopted in `2533381` and
  `b69956c`: (1) the disc's kernels shift by the grid's mean step, and a grid 0.008 pixel off ln-uniform (inside
  the old 0.01 tolerance) gave 6.9e-5 against float64 with no message; they now need 1e-5 pixel
  (`emission.KERNEL_LN_UNIFORM`; 3.5e-7 at 9e-6 pixel, measured) and warn when they decline. (2) A 30 km/s floor
  on the Doppler padding left 113 table rows at R = 1e6 and turned the kernels off there; the padding is now
  the fastest speed's, rounded up to a multiple of 4 pixels (`b8fa5a5`; a power of two at first, which the
  second review found to reach 64 pixels where 36 were needed; still 4 pixels on the production grid). (3) A gray kappa
  float32 cannot hold (times the longest path) keeps the float64 solve. The reviewer found the refactor of
  `_limb_kernel` bitwise on 30 CPU arrays and the three caches unable to return a stale result.
  Not adopted: `column_cuda` and `limb_cuda` repeat `_block_room` and `row_limit` (todo.md); a failed launcher
  build is tried again on every call. The reviewer's probes:
  `runs/emission_campaign/review_forward_kernels/`.
- Limits: clouds that scatter or are not gray keep the float64 solve (below); a cloud that is extinction on the
  limb keeps the XLA limb; `phase_curve`, contributions by anything but level, and returned columns are not
  changed; a call whose cells use more table rows than a block holds (1011 at pad 4) falls back with a warning;
  with Doppler one padded copy of the table is kept on the GPU. README's speed table was not re-measured.
- Proofs at `b69956c` against `2ff3273` (`runs/emission_campaign/proofs_b69956c/`): test IDs 0 removed, 7 added;
  CPU suite 1025 passed, 137 skipped; `GOLDENS-PASS`; GPU files 107 passed, 1 skipped; kernel captures 86 + 135
  compared, 0 differ. (A run at `a024864` was stopped for the review's fixes with `GOLDENS-PASS` in.)
- Verdict: worked.

### Emission with clouds that scatter: where the time goes, and Emission3D's batch (`c7fc6f5`, `b1b0852`)

- Tried: HAT-P-32b with the GCM's Mg2SiO4 clouds (`compact_5_layers__Mg2SiO4`, read with `clouds=True`), 31783
  wavelengths, float32 models, phase 180, no starlight; Emission3D given the forward atmosphere's clouds as its
  CloudState (`runs/emission_campaign/rm_clouds_time.py`, `rm_clouds_split.py`; cores 24-27 beside a CPU suite,
  rough timings).
- Result: EmissionModel 9.2 s a call (disc 7.9 to 8.1 s, limb 0.7 s). Emission3D 52.7 s a call (its limb alone
  0.65 s). The two spectra agree to 7.0e-8 of the largest Fp/Fs. Both discs solve in float64, which these cards
  run at about 1/64 of float32 speed; Emission3D's solve also takes one wavelength at a time, where the forward
  model takes up to 64.
- Tried next (`c7fc6f5`, `b1b0852`): Emission3D's cloudy solve takes a chunk's wavelengths together on a GPU
  (one at a time on a CPU, as before and as the forward code), and the chunk's memory estimate counts the
  solve's float64 arrays there: 28 per visible cell, 62 with starlight.
- Result (`rm_clouds_batch_b8fa5a5.log`, cores 24-27 idle, GPU 1 alone): Emission3D 52.7 s to 10.6 s a call
  (chunk 8 in place of 18; EmissionModel 9.0 s), and 21.6 s with starlight (chunk 5; EmissionModel 17.0 s; not
  timed before). Against the forward model 7.0e-8 and 8.1e-8 of the largest Fp/Fs. Compiled temporaries 0.21
  and 0.35 GB against the estimate's 0.47 and 0.49 GB (budget 0.5 GB). Whole chunks of 18 at once took 8.1 s,
  but 0.46 GB thermal and 1.22 GB with starlight, over the budget (`rm_clouds_split_b69956c.log`,
  `rm_clouds_memory.py`, `rm_clouds_chunk_batch.py`; run by hand, no log kept).
  CPU results are not changed.
- Review (one independent reviewer, of `a024864..c7fc6f5`): sound with changes. Adopted in `b1b0852` and
  `b8fa5a5`: (1) the forward code's count of 54 arrays with starlight was 2 to 10 % low (grids from 8 x 16 x 20
  to 4 x 768 x 8), so the estimate was not a bound on grids with many longitudes; Emission3D has its own counts
  (largest measured 25.5 and 59.4), and the memory test has such a grid (8 x 384 x 10: fails on GPU 1 with 54,
  7.29 MB against 7.04 MB, and without the term at all). (2) A `chunk` given by hand set the solve's batch with
  no cap (an estimated 4.3 GB at chunk 64); the batch is now what fits the chunk's budget. (3) The batch follows
  the device where new arrays land, decided when the model is built, not `jax.default_backend()`. (4) Doc
  statements corrected. The reviewer found CPU programs and outputs identical between `a024864` and `c7fc6f5`,
  and the batched GPU solve within 1.1e-18 (Fp/Fs) and 4.1e-15 (gradient) of batch 1. Not caused by this change
  and left: the estimate does not bound a gradient's temporaries (1.6 to 2.2 times; todo.md). The reviewer's
  probes: `runs/emission_campaign/review_cloud_batch/`. The breaks of the memory tests are in
  `rm_clouds_memory_breaks/` (pytest plugins): `zero_arrays.py` applied at `c7fc6f5` only, `old_count.py` and
  `no_cap.py` at `cd6e568`.
- The cap had no test at `b1b0852`. `cd6e568` adds one: with a budget that holds one wavelength of the solve,
  the temporaries' growth with a chunk given by hand has no solve term (fails on GPU 1 without the cap: 7.29 MB
  against 0.37 MB), and the spectrum equals the default budget's to 1e-12. Passed on GPU 1 and on CPU; the full
  suites were not rerun for this test-only commit.
- Proofs at `b8fa5a5` against `b69956c` (`runs/emission_campaign/proofs_b8fa5a5/`): test IDs unchanged; CPU
  suite 1025 passed, 137 skipped; `GOLDENS-PASS`; GPU files 121 passed, 1 skipped (the suite now runs
  `tests/test_retrieval_emission_clouds.py` on the GPU too, 14 tests); kernel captures 86 + 135, 0 differ.
- Gradient in the temperature field with these clouds held fixed (`rm_clouds_grad_c7fc6f5.log`, one rough
  timing): 51.2 s a call at chunk 8, 0.85 GB of compiled temporaries, finite.
- Not changed: the clear thermal solve of the plain JAX path keeps a batch of 1 (the entry below).
- Verdict: worked, five times faster, but not parity: Emission3D is 17 % slower than the forward model with these
  clouds and 27 % slower with starlight (smaller chunks). The kernels do not cover clouds that scatter: the
  float64 disc, with that solve, is 86 % of the forward call. Superseded for float32 models on a GPU by the
  kernels of "Clouds that scatter on float32 kernels" below: 97 ms and 83 ms a call. float64 models and CPUs
  still run this path.

### Every emission case against 0.1 s a call (`cd6e568` to `31f8423`)

- Tried: one script that times each emission case of both models and records the path it took
  (`runs/emission_100ms/cases.py`). HAT-P-32b 48 x 96 x 60, 31783 wavelengths, float32 unless noted, one phase,
  GPU 1 alone. At `cd6e568` (`cases_cd6e568.log`, cores 24-27): median of 5 calls. At `cb42d55`
  (`cases_worktree.log`, run on the working tree that became `cb42d55`, cores 56-63, load 70): 25 calls in a
  row after 2 warm-up calls, median of the last 20. The card slows by about a third after 0.1 s of work without
  a pause (its power cap), so calls in a row are what a retrieval sees; 5 calls read low. Calls over 2 s: 2
  calls. Numbers below are `cb42d55` in ms, with `cd6e568` in brackets where the path changed.
- EmissionModel, under 0.1 s: clear 66 (phase 0: 69, phase 90: 68, no slant sampling 70, `emitting_radius='top'`
  27); opaque deck 71; Doppler 93 [111]; deck and Doppler 89 [115]; a gray absorbing cloud that is not opaque
  70 [749].
- EmissionModel, at the limit: Mg2SiO4 clouds at phase 180: 97 [8580], and 100 without delta-Eddington. A
  second run reads 100 and 101 (below).
- EmissionModel, over 0.1 s, on the kernels: Mg2SiO4 clouds at phase 90: 106, at phase 0: 114; with Doppler
  129 [10166], 148 at phase 0; a deck with albedo 0.5: 108 [6789]; a power-law haze 132 (albedo 0) to 202
  (albedo 1) [7350 to 7572].
- EmissionModel, over 0.1 s, not on the kernels: clouds with reflected light 497 [16031] (the `'tau=2/3'`
  radius, an XLA pass); `emitting_radius='tau=2/3'` 368 and `'transit'` 194 (the transmission model);
  `full_solve` 2179; `return_columns` 3834; float64 2283.
- Whole analyses: `phase_curve` of 12 phases 1343 clear (112 a phase) and 1833 with the clouds (153 a phase);
  `emission_contribution` by level with stride 1, clear, 1351.
- Emission3D, under 0.1 s: clear 63, deck 60, Doppler 80, deck and Doppler 76, no slant sampling 63, Mg2SiO4
  clouds 83 [10622], clouds and a deck 93; three phases in one call 196 (65 a phase), 269 with the clouds (90 a
  phase).
- Emission3D, over 0.1 s: clouds with Doppler 106; clouds with starlight 1581 [21039] (the radius on the JAX
  path); float64 7248; gradients 340 to 365 (clear, deck) and 498 to 515 (Doppler); the gradient with clouds
  40 s (JAX path, `rm_clouds_grad_worktree.log`, a rough timing; 51 s at `c7fc6f5`).
- Worst case for clouds (`worst_case.py`, `worst_case_worktree.log`, load 30): two clouds through 25 to 41 of
  the 60 layers of every column: 147 ms at phase 180, 139 at phase 0. The scattering kernel's time grows with
  the cloudy cells, about 40 ps per cloudy cell and wavelength.
- Second run of the rows near the limit, at the head `4c64aa5` (`cases_4c64aa5.log`, cores 44-51, load 70):
  EmissionModel clear 67, clouds 100 (phase 90: 106, phase 0: 116, no delta-Eddington 101), deck with albedo
  0.5: 107, Doppler 92, deck and Doppler 90; Emission3D clear 61, clouds 81, clouds and a deck 91, clouds and
  Doppler 104, Doppler 81. The two runs agree to 3 ms.
- The whole matrix again at `c05b68c` (`cases_c05b68c.log`, cores 44-47 and 52-55, GPU 1 alone, load 50), after
  the three entries on the early scattering columns, the host work and the radius kernel, ms:
  - EmissionModel under 0.1 s: clear 64.6 (phase 0: 65.9, phase 90: 65.3, no slant sampling 65.2, `'top'`
    24.1); deck 61.5; Doppler 84.6; deck and Doppler 80.7; thin gray cloud 64.3; Mg2SiO4 clouds 80.5 (phase 90:
    87.8, without delta-Eddington 80.6).
  - EmissionModel at the limit: Mg2SiO4 clouds at phase 0: 100.4; a deck with albedo 0.5: 99.9.
  - EmissionModel over 0.1 s: clouds with Doppler 112.7 (phase 0: 129.9); haze 119.3 (albedo 0) and 189.9
    (albedo 1); reflected light 491; `'tau=2/3'` 376; `'transit'` 198; `full_solve` 2217; `return_columns`
    3727; float64 2264.
  - Emission3D under 0.1 s: clear 61.3; deck 59.3; Doppler 80.2; deck and Doppler 75.4; no slant sampling
    62.5; Mg2SiO4 clouds 82.2, with a deck 92.7; three phases 190 (63 a phase), 266 with the clouds (89 a
    phase).
  - Emission3D at the limit: Mg2SiO4 clouds with starlight 98.7 [1581] (the runs differ by about 2 ms).
  - Emission3D over 0.1 s: clouds with Doppler 105.6 (starlight with Doppler was not timed); gradients 338 to 370 (clear, deck) and 500 to 523
    (Doppler); float64 7259.
  - Whole analyses: `phase_curve` of 12 phases 1363 clear and 1785 with the clouds; `emission_contribution`
    1383.
- Cases not timed before, at `e05d82a` (`cases_untimed_e05d82a.log`, `run_untimed.sh`, cores idle, ms):
  - EmissionModel: clouds with reflected light and Doppler 2298; clouds with `'tau=2/3'` 1285; clouds and an
    opaque deck 411 (best call 152). All three are changed by the two entries on the forward radii below.
  - `emission_contribution`, clear, a whole call: by latitude 4612, by longitude 4592, by level with stride 10:
    5932 (the stride-10 call takes the point kernel).
  - Emission3D: clear at phase 0: 59.3; clouds at phase 0: 93.8, at phase 90: 84.8; clouds with starlight and
    Doppler 126.1; clouds with starlight at three phases 309 (103 a phase); a vmap of 4 states 245 clear
    (61 a state) and 318 with the clouds (80 a state); `lax.map` of 4 states 247; the gradient with clouds
    39.6 s.
  - In turn in one process, as oracle.md's criterion 4 asks (`runs/cleanup_c91d93d/time_models.py`): EmissionModel
    73.7, Emission3D 64.9, Emission3D's gradient 356.6, peak GPU memory 1.74 GB.
- The whole matrix and those cases again at `31f8423` (`cases_31f8423.log`, `run_all_tree.sh`, GPU 1 alone,
  cores 50-55 its own, load average 64 from other jobs), after the two entries on the forward radii, ms:
  - EmissionModel under 0.1 s (13): clear 63.8 (phase 0: 62.8, phase 90: 64.5, no slant sampling 64.3, `'top'`
    19.9, `'tau=2/3'` 79.8 [376]); deck 62.2; Doppler 84.2; deck and Doppler 82.7; thin gray cloud 63.8; Mg2SiO4
    clouds 80.3 (phase 90: 88.5, without delta-Eddington 82.1).
  - EmissionModel at the limit, 97 to 103 (5): clouds at phase 0: 100.2; clouds with reflected light 103.0
    [491]; clouds with `'tau=2/3'` 100.1 [1285]; a deck with albedo 0.5: 100.4; clouds and an opaque deck 101.2
    [411].
  - EmissionModel over (9): clouds with Doppler 112.6 (phase 0: 129.0); haze 122.5 (albedo 0) and 189.8
    (albedo 1); reflected light with Doppler 139.6 [2298]; `'transit'` 192.1; `full_solve` 2096;
    `return_columns` 2793; float64 2283.
  - Emission3D under (9): clear 61.8 (phase 0: 62.4, no slant sampling 62.4); deck 59.0; Doppler 80.3; deck and
    Doppler 75.3; Mg2SiO4 clouds 81.8 (phase 90: 88.3), with a deck 91.2.
  - Emission3D at the limit (2): clouds at phase 0: 97.3; clouds with starlight 98.2.
  - Emission3D over (9): clouds with Doppler 105.0; clouds with starlight and Doppler 130.0; float64 7257;
    gradients 346 (clear), 334 (deck), 495 (Doppler), 367 and 515 in every field, 38.9 s with clouds.
  - More than one phase or state in a call: Emission3D three phases 188 (63 a phase), 263 with the clouds (88),
    322 with clouds and starlight (107); a vmap of 4 states 262 (65 a state), `lax.map` 263, 335 with the
    clouds (84).
  - Whole analyses: `phase_curve` of 12 phases 1271 clear (106 a phase) and 1737 with the clouds (145);
    `emission_contribution` 1354 by level, 1795 by latitude and 1778 by longitude [4612 and 4592 at `e05d82a`],
    3422 by level with stride 10 [5932].
  - In turn in one process: EmissionModel 68.2, Emission3D 67.3, its gradient 366.5, peak GPU memory 1.74 GB.
  - Of the 47 cases of one call, one state and one phase: 22 under, 7 at the limit, 18 over.
- `return_columns` (`return_columns_floor.py`, `return_columns_floor_31f8423.log`): a clear call returns 1.90 GB
  of host float32 arrays (the columns' thermal and reflected spectra, 0.59 GB each, and the limb rays', 0.73
  GB). Moving that much alone took 921 ms from the device to the host and 420 ms for one host copy (load
  average 83). So a call that returns these host arrays is over 0.1 s on this machine by its output alone.
- float64 (`fp64_exp_rate.py`, `fp64_exp_rate.log`): the card does 2.96e10 float64 exponentials a second
  (sum of exp over 6.7e7 values, one fused XLA program). One per visible cell and wavelength of the disc
  (4.49e9: the layer's transmission) takes 151 ms; a call needs at least two (the opacity is one more). So a
  float64 call that visits every visible cell is over 0.1 s on this card. Not a proof: a kernel that skips
  the opaque depth, or a cheaper exponential, is not ruled out. float64 speed is no longer a goal (the owner's
  decision, 2026-12-16): no float64 kernel is to be written.
- After `f187a82` and `1bd7343` (the entries "The radii with an opaque deck from the limb kernels' walk" and
  "Limb blocks of 256 rays with Doppler shifts"), with the two deck radius cases added and float64 left out:
  of 47 single-call cases 23 are under 0.1 s, 9 at the limit (97 to 103 ms) and 15 over. Moved: a deck with
  `'tau=2/3'` 364 to 85 ms; clouds with Doppler shifts to the limit in both models (113 to 100 and 105 to 97).
  Only the cases of those two entries were timed again.
- Not timed: wavelength subsets, `abundances`, the PCA and Grid providers, rows over the block limit, an
  off-grid table (`data/` holds no production input for the three middle ones). Emission3D has no haze and no
  scattering deck. Each case of the matrix ran in its own process.
- Verdict: a record. Over 0.1 s by the option's own terms, on this machine: `return_columns` (its output),
  and float64 if every visible cell is visited. Every other case over 0.1 s is a measured cost with its cause
  above, not a proven need: `full_solve` without clouds runs its tridiagonal solve in the call's precision on
  the XLA `'point'` kernel, and no kernel was written for it. Open ways on are in todo.md.

### A lower bound on the gradient's time: backward passes that rerun the forward kernels (`cd6e568`)

- Tried: `runs/emission_100ms/grad_rerun_floor.py`. Emission3D's gradient of a chi-square in T, with the
  reverse mode of `column_cuda.flux_ffi` and `limb_cuda.sums_ffi` replaced by (a) nothing and (b) one more
  launch of the same forward kernels on the same operands. A reverse sweep that keeps no tape of the cells must
  recompute, at every cell and wavelength, at least the opacity and the transmission the forward kernels
  compute, and its cotangent (the residual) is not known before the forward spectrum is finished. So (b) bounds
  such an adjoint from below.
- Result (`grad_rerun_floor_cd6e568.log`, GPU 1, cores 24-27, load 70, median and min of 7): clear: forward
  58.2 ms, (a) 59.2 ms, (b) 100.7 ms (min 94.5), the package's adjoint kernels 333 ms. Doppler: forward 77.4,
  (a) 80.7, (b) 138.4 (min 133.5), adjoint 482.
- Verdict: a measured bound, not a proof. It holds for these forward kernels: with Doppler shifts a tape-free
  gradient built on them is over 0.1 s on this card at this size (134 ms). The clear bound sits on the limit
  (95 to 101 ms), and our adjoints cost 6.5 forward kernel passes, so the clear gradient is over 0.1 s unless
  the forward kernels themselves get faster. The earlier 59 ms "floor" was (a): it proved nothing.

### A two-stream solve that is safe in float32: one sweep up the column (prototype, `cd6e568`)

- Why: the scattering solve is float64 (`two_stream`), because its float32 run lost up to 36 % ("The emission
  solve in float32"). That solve is what makes clouds that scatter take 9 to 21 s a call.
- Tried: `runs/emission_100ms/adding.py`, numpy, any precision. The same equations (Toon et al. 1989,
  hemispheric mean, two_stream's clips, bottom boundary and source-function intensity at mu = 1) in other
  arithmetic. A layer is its reflection R, transmission T and absorption A = (1 - Gamma)(1 - t) / (1 + Gamma t),
  t = exp(-lambda dtau); its inputs are w0 and 1 - w0 separately (a kernel forms them as k_sca / k and
  k_abs / k), so lambda = 2 sqrt((1 - w0)(1 - w0 g)) keeps its digits at w0 -> 1 and the scattering source its
  digits at w0 -> 0. The thermal sources are pi (B_top A + Delta B s+-). The emergent intensity's source is
  S = w0 (1 + g) F+ + w0 (1 - g) F- + 2 pi (1 - w0) B with the total fluxes (an identity of two_stream's source
  terms: its G exp(lambda tau) + H exp(-lambda tau) is (2 - y1) f+ + y2 f-), integrated over a layer from the
  four boundary fluxes with weights that have no singularity at lambda mu = 1. The interface relation
  F+ = rho F- + sigma and the intensity seen from above, I = U F- + V, go up the column together: one sweep,
  five numbers per wavelength (rho, 1 - rho, sigma, U, V), no tridiagonal system, and only positive terms but
  for the sign of a layer's Delta B. The reflected light is the same sweep with (rho, 1 - rho, sigma): a layer's
  sources of the direct beam are integrals of the beam with the slab's positive Green's functions,
  E(dtau - s) / E(dtau) and 2 Gamma sinh(lambda s) / E(dtau), E(u) = exp(lambda u) - Gamma^2 exp(-lambda u), so
  lambda mu_0 = 1 is not singular either.
- Three things a float32 run needs beyond the formulas (each cost 5e-3 to 2e-5 until fixed): the Planck
  function over a per-wavelength scale (B_nu in SI is 1e-30 at 0.5 um and 500 K, and products underflow); a
  layer with w0 = 0 kept exactly clear through the delta-Eddington scaling (else it takes the 1e6 clip, not
  30); 1 - g^2 as (1 - g)(1 + g).
- Independent reference: `decimal_toon.py`, a port of two_stream's own tridiagonal system and Thomas sweep to
  400-digit decimal arithmetic, thermal and reflected, with two_stream's exp(35) cap and series at
  lambda mu = 1, or with a cap of exp(200) and no series (the Toon solution itself).
- Result, layer functions (`check_layer.py`, `check_layer.log`, against 100-digit closed forms over lambda 2e-6
  to 2 and dtau 1e-8 to 1e6): float32 R, T, A, s+-, and the flux weights within 5.6e-6; the Planck-ramp weights
  within 3.2e-5 (they carry a few per cent of a layer's source).
- Result, columns (`arbiter.py`, `arbiter_cd6e568.log`: seven families of 2000 random 60-layer columns at 0.5,
  2 and 10 um, with and without delta-Eddington; the 10 columns of each where the solvers differ most or taken
  blindly, solved in 400 digits; error over the exact intensity, and over the column's largest B):
  the sweep in float32 at most 6.3e-6 (both measures; 3.6e-6 without the family of 60 equal layers of 1e-6,
  where each layer's exp rounds the same way); the sweep in float64 at most 6.5e-8 (its series' truncation);
  float64 two_stream exact to 1e-11 on smooth columns but off by up to 5.6e+02 of the intensity (1.3e-5 of the
  largest B) on columns with temperatures in no order, 3.3e-3 at 10 um; its exp(35) cap changes the intensity
  by up to 17 times where the intensity is under 1e-11 of the largest B.
- Result, reflected light (`arbiter_reflected.py`, `arbiter_reflected_cd6e568.log`, flux over the incident
  factor): the sweep in float32 at most 2.9e-6 with delta-Eddington and 1.2e-5 without (there y3 can be
  negative and terms cancel); float64 two_stream at most 8.7e-7, 1.1e-7 at lambda mu_0 = 1.
- Result, production (`production_columns.py`, `production_columns_cd6e568.log`: the Mg2SiO4 run's visible
  columns, 97 of the 31783 wavelengths, the co-albedo formed from float32 tables as a kernel would): against
  the float64 `scattering_solve`, a column differs by at most 1.8e-6 (99th percentile 1.0e-6) and the disc sum
  by 1.3e-7 at phase 180; 1.6e-6 and 2.4e-7 at phase 0. The direct float32 solve was 9.3e-5 there.
- Cloud cover of that run (`cloudy_fraction.py`): 33 % of the visible columns have cloud at phase 180, 48 % at
  90, 93 % at 0, in 5 to 7 of their 60 layers; 3 to 9 % of the visible cells.
- Verdict: the prototype works. The CUDA kernel of the sweep and the clouds in the limb kernel are the next
  entry.
- For the owner: float64 `two_stream` is not exact on hard columns (above). On smooth and on production columns
  it agrees with the exact solve to 1e-9 or better, so no result of ours is known to be affected.

### Clouds that scatter on float32 kernels: disc, limb and Emission3D (`af9374b`..`cb42d55`, fixes `56c0ee4`..`4c64aa5`)

- Tried: the sweep of the entry above as a CUDA kernel (`rt/kernels/column_scatter.cu`, launched by
  `rt/scatter_cuda.py`), cloud extinction in the limb kernel (`limb_partial_clouds`), and both wired into
  forward emission (`31db199`) and Emission3D (`cb42d55`). float32 models with a float32 table on a GPU take
  them; float64 models, CPUs and `full_solve` keep `two_stream`.
- The disc kernel: one lane per column, 16 wavelengths a block, the used table rows in shared memory as the
  clear kernel. A lane walks its column from the bottom in three parts: below its deepest cloud layer the clear
  step, the full step through its cloud layers, the clear step above. The full step for every layer took 2.9
  times as long on clear columns. Two more things set the time (`kernel_production*_worktree.log`, production
  cloudy disc, thermal, phases 180 / 90 / 0): columns sorted by their cloud layers, so that a warp's lanes
  stay together, 80 / 83 ms to 42 / 52 / 65 ms; 4 wavelengths at a time in place of 16 (125 registers a
  thread, not 231, so more blocks fit), to 34 / 39 / 48 ms.
- The limb kernel: a crossing adds field x table[row, wavelength] of its clouds, weighted by path length. The
  kernel without clouds compiles to the same PTX as before (the reviewer's comparison).
- Host: `clouds.prepare` took 0.2 s a call to interpolate and stack a Mie table; it now reuses both
  (`af9374b`, cache by contents, 2 GB at most). The device copies of the cloud tables are kept while the
  tables are the same read-only arrays.
- Result, accuracy. The kernel given layers, against two_stream's system in 400 digits
  (`tests/toon_reference.py`): thermal within 6.3e-6 over 2000 columns a kind, starlight within 1.5e-6 of the
  incident flux (`kernel_layers*_worktree.log`); the reviewer measured 6.8e-6 on one more column. The forward
  model on production (`forward_scatter_check_early_worktree.log`), against its float64 path: thermal flux
  within 5.2e-7 to 6.8e-7 at phases 180, 90 and 0, Fp/Fs within 7e-4 ppm of 5469 to 8032 ppm, reflected flux
  within 6.7e-8 of its largest value. With Doppler shifts 7.3e-5 to 4.3e-4: that is the shifted lookup's gap,
  which the clear Doppler kernel has too (8.5e-5 to 3.3e-4, `doppler_checks_worktree.log`); the shifted
  scattering kernel with no cloud equals the clear shifted kernel to 1.4e-7. Emission3D on the kernels
  against its JAX path on the test grid: Fp/Fs 1e-7, disc 1.3e-7, limb 1.7e-8, reflected 3.7e-7; the gradient
  in T equals the JAX path's to 7e-8 (it is the JAX path's).
- Result, time: the entry "Every emission case against 0.1 s a call". Mg2SiO4 clouds: EmissionModel 97 / 106 /
  114 ms at phases 180 / 90 / 0 (9.0 s before), Emission3D 83 ms (10.6 s before). A call is GPU-bound: the
  limb kernel about 42 ms and the disc kernel 34 to 48 ms run one after the other, plus about 10 ms of host.
- The gradient with clouds stays on the JAX path: 40 s and 0.85 GB at production size
  (`rm_clouds_grad_worktree.log`), as before (51 s, 0.85 GB). The limb kernel refuses a gradient of a call
  with clouds, also in the cloud fields alone (their weights reach the kernel as integer bits; a silent 0
  before the review).
- Reflected light is not on the kernels' time scale: it needs the `'tau=2/3'` radius, an XLA pass of 0.45 s
  (forward) and 1.4 s (Emission3D). The limb kernel's own optical depths cannot serve: a ray stops once it is
  opaque, and the radius needs the full depth of the two rays around 2/3.
- Starting the scattering columns before the model's setup, as `a0c14ee` does for the clear and Doppler
  columns, was first dropped (90.7 to 85.8 ms at phase 180 in one comparison on shared cores) and then done:
  see "The scattering columns start before the model's setup". (`a0c14ee` itself: Doppler 97 to 90 ms, deck
  and Doppler 95 to 89 ms, `ab_early_launch.log`.)
- Tests: `tests/test_scatter_cuda.py` (seven kinds of columns against the 400-digit solve, with and without
  delta-Eddington; columns that do not scatter against the clear solve; a grazing star; NaN inputs),
  `tests/test_emission_kernel_features.py` (the forward model against float64 at 2e-6: two clouds, starlight,
  other options, Doppler, a thin cloud in the middle), `tests/test_retrieval_emission_gpu.py` (Emission3D's
  kernel path against its JAX path, four cases). Breaks in a scratch copy that the tests catch: the
  asymmetry's weighting, the limb's cloud depth 1 % low, the sign of the beam's asymmetry term, the beam's
  attenuation above the cloud, the sources below the cloud swapped.
- Reviews (one independent reviewer each). Forward change: no error found in the kernel's arithmetic
  (probes against the 400-digit solve on every clip and branch edge). Adopted: (1) the limb's gradient in the
  cloud fields was a silent 0: it now raises, and traced cloud fields do not reach the kernels; (2) no test
  reached the parts below and above the cloud (two breaks passed all tests): the thin-cloud case; (3) NaN
  starlight for a star's cosine under 1e-37: a star under 1e-30 counts as set (`kMuMin`); (4) the
  interpolation cache held 8 clouds, fewer than the RM GCM's 13 species: bounded by bytes; (5) two caches by
  identity did not require read-only arrays. Left: the kernels do not check table rows against the table
  (`clouds.prepare` does).
  Emission3D's wiring and those fixes (second reviewer): sound; kernel and JAX paths within 6.5e-7 in ten
  option combinations, the gradient equal to the JAX path's in every input, also under vmap; the new limb
  operand changes no bit of 114 clear, gray and Doppler sums and gradients. Adopted (`56c0ee4`, `afc0cd1`):
  (1) the test's deck sat under the photosphere, so dropping the deck from the cloudy disc passed: the deck is
  now inside the clouds, and the cases cover an incident fraction per column and Doppler with starlight (the
  three breaks, deck dropped, incident fraction set to 1, shifts left out of the radius, now fail); (2)
  `prepare` returned old tables for a spectrum array changed in place (it compared the caller's array with
  itself): it keeps a copy, and identity counts only for a read-only array that owns its data; (3) a float64
  cloud table at call time raised on the kernel path: cast; (4) a traced cloud table takes the XLA limb; (5)
  `clear_model_cache` empties the cloud caches; (6) stale doc text; (7) forward mode (`jax.jvp`,
  `jax.jacfwd`) raised on a cloudy model on the kernel path, where it had worked while such a model always
  ran the JAX path: the path's gradient terms are now a `jax.custom_jvp` of the JAX path in place of a
  `custom_vjp`, differentiated only in the inputs that have a tangent (`4c64aa5`). Forward and reverse mode
  then equal the JAX path's in every input (the reviewer's CPU probe, rerun: differences of 0 to 1e-9), and
  the production gradient keeps its cost (39.7 s and 0.84 GB against 40.3 s and 0.85 GB, rough timings;
  `rm_clouds_grad_jvp_worktree.log`).
  Left for todo.md: Emission3D builds its (species x rows, wavelengths, 4) optics table in every call, 99 MB
  a species.
- Proofs at `afc0cd1` against `cd6e568` (`runs/emission_campaign/proofs_afc0cd1/`): no test ID removed, 22
  added; CPU suite 1027 passed, 158 skipped; `GOLDENS-PASS`; GPU files 143 passed, 1 skipped; kernel captures
  86 + 135, 0 differ. `4c64aa5` on top (`proofs_4c64aa5/`): the syntax trees differ only in `_jax_terms`, its
  import and the test; the same test IDs; on CPU the retrieval emission files and the cloud inputs 72 passed,
  21 skipped; on GPU the forward and retrieval emission files 112 passed.
  The reviewers' probes are in `runs/emission_100ms/review_scatter/` and `review_e3/`.
- Verdict: worked. Clouds that scatter cost a call 1.3 to 1.7 times the clear call, in place of over 100
  times. Not under 0.1 s in every case: see the table entry and todo.md.

### Where a cloudy forward call's time goes, and a stop at the opaque depth in the disc (measured, not done)

- Tried: `runs/emission_100ms/disc_split.py`, `call_timeline.py` and `limb_cloud_cost.py` on an export of
  `918b9a2` (`run_split.sh`, `split_918b9a2.log`; GPU 1 alone, cores 12-18 and 44-47, 25
  calls in a row, median of the last 20). The disc and limb launches of a warm `EmissionModel` call are
  repeated alone, the call's steps are timed on the host's clock, and the disc's cells are counted by the part
  of the scattering kernel that walks them.
- Result, ms (whole call / disc alone / limb alone, each "alone" with its host work): clear 67 / 19 / 40;
  Mg2SiO4 clouds at phase 180: 97 / 34 / 47, phase 90: 106 / 40 / 47, phase 0: 116 / 51 / 49; a deck with
  albedo 0.5: 108 / 55 / 41; a haze with albedo 1 in every layer: 199 / 126 / 60.
- The limb: clouds cost it 5 ms, not 12: 48.6 to 49.2 ms with the clouds, 46.9 to 47.2 with cloud fields of 0
  (the same kernel), 43.9 to 44.2 on the clear `LimbKernel`.
- The host: in every cloudy call the limb's kernel is done 58 to 68 ms after the call starts, and the
  scattering columns are launched 9 to 11 ms later (the rest of `setup`, then `_kernel_columns` and the start
  of `_scatter_columns`). The GPU is idle for those 9 to 11 ms. The clear call has no such gap: its columns
  start before the setup.
- The disc's cells: at phase 180, 72 % are in columns without clouds, 6 % under the clouds, 3 % cloud layers
  and 19 % above the clouds; at phase 0: 3 %, 27 %, 11 % and 59 %; the deck: 32 % cloud layers (all the layers
  under its top) and 68 % above.
- A stop at the opaque depth: a clear layer was counted as skipped when the gas optical depth of the clear
  layers above it (from the top, or from the cloud base) is over 18 at all 4 wavelengths of a lane's chunk,
  with a warp of 32 lanes walking as long as its longest lane. That skips 23 % of the clear-to-the-bottom
  layer steps at phase 180, 29 % at phase 90 and 50 % at phase 0 (18 % in the clear kernel, which holds 16
  wavelengths a lane). With a cloud step at 2.9 clear steps, that is at most 6 ms at phase 180, 7 ms at phase
  90, 6 ms at phase 0, 3 ms clear and nothing for the haze. It is an upper bound: a fixed depth of 18 is too
  small a test at short wavelengths, where the deep Planck function is orders of magnitude over the top's,
  and the walk must become top-down (a sum of T_k S_k) to stop at all.
- Verdict: the stop is not worth a numerics change on both disc kernels: it cannot bring a case that is over
  0.1 s under it. The idle GPU time is the larger and cheaper gain (next entry). todo.md's "12 ms in the limb"
  was wrong.

### The scattering columns start before the model's setup (`37c9298`)

- Why: the split above. In a cloudy `EmissionModel` call the GPU was idle for 9 to 11 ms between the limb's
  kernel and the launch of the scattering columns.
- Tried: `_Early` launches the scattering columns at the start of a call with the last call's arrays
  (`_ScatterLaunch`), as it does the clear, gray and Doppler columns. `_scatter_columns` takes them if the
  table, the winds, the star and the options are the cached ones and the clouds on the cells are bitwise the
  last call's; a cloud that follows the temperature turns the early start off. Less host work after the limb:
  the clouds' device copies are made at the first start only, the cloud comparison no longer copies the
  arrays, and `_gray_absorbers` reads the longest path from the device only for gray absorbers.
- Also tried, no gain, not kept: launching the columns before the limb's thread starts (the 5 ms of
  `_Early.start` are the temperature's sampling and its copy to the device, not the threads' contention:
  clear 67.2 ms, clouds 88.9 ms, as without it).
- Result (`runs/emission_100ms/ab_early_scatter.log`: `918b9a2` then the new code, one process each, GPU 1
  alone, cores 12-18 and 44-47, 25 calls in a row, median of the last 20, ms): Mg2SiO4
  clouds at phase 180: 99.7 to 89.2; phase 90: 104.7 to 94.8; phase 0: 115.9 to 109.3; without
  delta-Eddington 99.7 to 87.5; with Doppler 131.9 to 119.9, and at phase 0: 151.0 to 138.8; a deck with
  albedo 0.5: 110.5 to 105.2; a haze with albedo 1: 206.3 to 201.0; with albedo 0: 133.8 to 139.4. A haze
  follows the temperature, so its columns do not start early and it cannot gain. Repeated on other cores
  (`ab_haze_repeat_37c9298.log`, 21-27 and 44-51): albedo 0 126.8 to 127.9 and 126.4 to 129.7, albedo 1 200.4 to
  198.4. So the commit costs such a call 1 to 3 ms (inferred: the comparison of the launch and a second copy of
  the disc weights at each call), not the 5.6 ms of the first run. The next commit removes that comparison. Unchanged
  within 0.7 ms: clear 68, deck 69, Doppler 92, deck and Doppler 91, a thin gray cloud 70, reflected light
  505. A first comparison of the same code read 90.0 and 95.1 at phases 180 and 90.
- What is left of a cloudy call at phase 180 (`call_timeline.py` on the new code, 88.6 ms): the columns are
  launched 6 ms after the call starts (sampling the temperature, its copy to the device, the launch); the
  scattering kernel and then the limb's fill the GPU until 80.6 ms; 8 ms of host work follow (the end of
  `setup`, `_kernel_columns`, the comparison of the launch, Fp/Fs, the result).
- Tests: `test_a_model_starts_its_kernel_columns_before_its_setup` now also covers a cloud that scatters,
  with starlight and with Doppler shifts (launched before the setup from the second call on, and bitwise
  `emission()`'s thermal flux, reflected flux and Fp/Fs), and clouds that follow the temperature (launched
  again, then no early start). A break in a scratch copy (`same_clouds` always true) fails it.
- Proofs against `918b9a2` (`runs/emission_campaign/proofs_37c9298/`): the same 1185 test IDs; CPU suite 1027
  passed, 158 skipped; saved outputs bitwise equal; GPU suite 143 passed, 1 skipped; kernel captures 0 of 221
  differ. The forward model files the GPU suite does not list (`test_emission_model.py`,
  `test_emission_model_cache.py`, `test_limb_emission.py`) on GPU 1: 58 passed.
- Verdict: worked. Three cases moved under 0.1 s (clouds at phases 180 and 90, and without
  delta-Eddington). Phase 0 is 9 ms over.

### A model's host work runs beside its kernels (`e82fbb4`..`e67518f`, fix `7ae3223`)

- Why: after `37c9298` a cloudy `EmissionModel` call still had 8 ms of host work after its last kernel, and the
  main thread froze for tens of ms inside small device operations.
- Measured first (`runs/emission_100ms/device_wait.py`, `device_wait_37c9298.log`): beside a running limb kernel
  a host-to-device copy waited 31.8 ms (1.09 ms on an idle device), a compiled function's dispatch 0.42 ms, a
  read of a finished array 0.05 ms, and `float(jnp.max(x))` of a device array 0.85 ms. In real calls a device
  comparison of two float64 scalars (`st.solid == last['solid']`) waited 35 ms. So the rule: between the early
  start and the end of the kernels the main thread does not copy to the device and does not run device
  operations.
- Tried, all kept:
  - `setup` no longer waits for the limb: `Setup.finish()` collects it (and runs the thick-top check) at the
    end of `_spectrum`, so the columns' host part runs while the limb's kernel does.
  - The thick-top check is one device copy and one compiled function in the table's precision, in log10
    (`_top_log10_optical_depth`); it was float64 with several copies.
  - Memos by object identity for the scalars read from device arrays (the longest path, the fastest wind) and
    for the visible disc's device arrays; `clear_model_cache()` drops them.
  - `_Early.columns` compares objects before values, and returns at once for clouds that follow the temperature.
  - `_on` skips `np.interp` when the wavelengths are the setup's own (bitwise the same at its own nodes).
- Result (`ab_b5e7f4c.log`: `37c9298` then `b5e7f4c`, one process each, GPU 1 alone, cores 21-27 and 44-51, 25
  calls in a row, median of the last 20, ms): clear 66.3 to 64.9; deck 67.5 to 61.5; Doppler 90.4 to 85.9; deck
  and Doppler 89.7 to 84.6; thin gray cloud 70.3 to 64.2; Mg2SiO4 clouds at phase 180: 89.8 to 81.1, phase 90:
  93.8 to 88.8, phase 0: 107.5 to 101.7; without delta-Eddington 89.5 to 84.0; deck with albedo 0.5: 103.3 to
  99.6; clouds with Doppler 119.6 to 114.6, at phase 0: 139.5 to 131.1; haze with albedo 0: 131.9 to 127.7,
  albedo 1: 199.3 to 192.8; reflected light 493.9 to 458.8 (within its run scatter: another pair read +17.5).
  The first step alone made the clear case 1.2 ms slower (`ab_host_tail.log`); the float32 thick-top check
  removed that.
- What is left of a cloudy call at phase 0 (`timeline_host_tail.py`, `timeline_host_tail_b5e7f4c.log`; before:
  `timeline_host_tail_rm0_37c9298.log`): the scattering columns are launched at 5.6 ms, their result is ready
  at 49.2 ms, the limb's kernel ends at 96.7 ms and the call returns at 98.5 ms (was 94.7 and 103.6). The call
  is GPU-bound: 1.8 ms of host work follow the last kernel. A clear call: limb out at 59.4 ms, return at 62.5.
- Review (one independent reviewer, "sound with changes"). Adopted in `7ae3223`: a solve that failed and a
  limb that failed gave the limb's error even over a KeyboardInterrupt; now an interrupt is passed on as it
  is, and for other errors the limb's still comes first, as when the setup raised it (so `e82fbb4`'s message is
  wrong where it says a Doppler edge error comes before a limb error). The scalar memo keeps JAX arrays only (a
  host array can change in place). The reviewer's probes (`runs/emission_100ms/review_e67518f/`): the float32
  thick-top value is within 1.4e-4 dex of the float64 one on 20 random steep tables, with no disagreement on
  the 0.1 threshold (2e-5 on the gray table); `_on` is bitwise `np.interp` for every dtype that can arrive.
  Left as they are: the finished limb's arrays stay referenced until the model's next call; for clouds that
  follow the temperature `_Early.columns` returns before it updates its record of the last call (harmless for a
  fixed model); no test covers the two memos or their clearing, the early return of `e59995e`, or `e67518f`;
  the thick-top test checks the compiled function, not the warning's assembly (cells, threshold, the number in
  the message); the test's race check rests on a 0.3 s sleep, which a setup slower than that under load could
  outlast.
- Tests: `test_a_call_solves_its_columns_while_its_limb_runs` (pending at every solve; bitwise `emission()`;
  the thick-top warning; a limb that fails; a setup that fails with its limb still running; a solve that fails,
  with and without a failing limb; an interrupt). Shown to fail: without `6a24b51` (two limbs at once), and
  with the old `finally` clause (the limb's error replaces the interrupt).
  `test_thick_top_check_matches_the_gray_table` checks the value against sigma P / (k T) H in both precisions.
- Proofs: with the next entry's.
- Verdict: worked: 4 to 8 ms off each cloudy call. Mg2SiO4 clouds at phase 0 and a deck with albedo 0.5 are
  now at the limit (100.4 and 99.9 ms at `c05b68c`). What remains over 0.1 s with clouds is kernel time: the
  two kernels run one after the other.

### The reflected light's radius from the limb kernels' walk (`cb1a4c4`, tests `4cb2da8`)

- Why: with clouds and starlight Emission3D took 1.6 s a call, of which 1.5 s was the radius where the limb
  rays' optical depth is 2/3, on the plain-JAX path.
- Measured first (`runs/emission_100ms/limb_cloud_cost.py` on `37c9298` and on a copy whose walk goes on after
  a ray's emission is complete, `limb_no_stop_37c9298.log`, `limb_no_stop.diff`): following every ray to its
  end costs the limb 7 to 11 ms (47.5 to 58.7 ms with clouds at phase 180, 43.2 to 50.6 clear).
- Tried: `limb_block` has a `kChord` variant (`limb_partial_chord`, `limb_partial_clouds_chord`). A ray whose
  emission is complete goes on adding optical depths only, and each ray writes its whole depth to
  chord[(latitude x 2 + limb) x levels + level, wavelength] (float32). `limb_chord_radius` reduces that to the
  radius with `tau_radius`'s arithmetic (count of rays under 2/3, log-linear between the two rays, floor, core,
  mean of r^2 around the limb). `sums_ffi(radius=...)` returns (sums, radius); Emission3D's kernel path asks for
  it with starlight. Not chosen: reordering the lanes so a block holds whole (latitude, limb) columns and
  reduces in shared memory, with no buffer; a warp would then mix rays of very different lengths, about twice
  the walk (estimate).
- Result (`ab_chord_radius_wt.log`, the working tree that became `cb1a4c4` against `e67518f`, cores 20-27, ms):
  Emission3D with Mg2SiO4 clouds and starlight 1603 to 97.3; clouds without starlight 81.2 and 81.4; clear 60.5
  and 61.4. At production size with three phases (`radius_production.py`, `radius_production_wt.log`): disc and
  limb bitwise equal; the reflected light within 2.9e-9 of its peak (3.0e-9 with Doppler shifts), so the radius
  within 3.7e-9 (4.6e-9) where the reflected light is over 1e-6 of its peak. Memory: the kept depths are 4
  bytes per ray and wavelength of a phase, 0.73 GB at production size; the compiled program's temporaries went
  from 0.29 to 0.91 GB (0.44 to 1.01 GB with Doppler). A vmap over states holds one buffer per state, and no
  budget of the model counts it.
- Review (one independent reviewer, "sound with changes", no code defect; `runs/emission_100ms/review_cb1a4c4/`):
  the lane-to-(latitude, limb, level) map equals `ray_sums` for 1, 3 and 48 latitudes and 2, 3, 6, 7, 60 and 61
  levels; a port of the radius kernel is within 1.5e-9 of `tau_radius` on 26 edge cases (ties, zeros, NaN, inf,
  non-monotone); the old kernels compile to identical code. Adopted: the test now has clouds and Doppler shifts
  on rays that go on past their emission stop (`4cb2da8`), and the docs say the buffer is per state. Known and
  left: `tau_radius` jumps from its log branch to its linear one at an upper depth of exactly 0, and the
  kernel (exp(mix + ln path)) and the JAX path (path x exp(mix)) underflow float32 at different points, so a
  nearly gas-free ray right above an opaque one could move the radius by most of a level; a crossing depth of
  inf is clipped at 1e30 in the kernel only. Neither is reachable with real states (reviewer's judgement).
- Tests: `test_the_limb_walk_gives_the_radius_of_optical_depth_two_thirds` (6 and 7 levels) against a float64
  numpy reference at 1e-7: floors, a gray kappa, rays past their emission stop (gas, clouds, Doppler shifts,
  both), a thin table, the row budget, no reverse mode; the sums keep the bits of a call without the radius.
  Shown to fail in scratch copies, by about 6e-4 each: a walk that stops where the emission is complete, and
  one that loses the clouds after that point. `test_clouds_on_the_kernel_path_equal_the_jax_path` now refuses a
  trace of the JAX radius on the kernel path.
- Proofs, `cb1a4c4` against `37c9298` (`runs/emission_campaign/proofs_cb1a4c4/`): 1190 test IDs, 5 added, none
  removed; CPU suite 1030 passed, 160 skipped; saved outputs bitwise equal; GPU suite 145 passed, 1 skipped;
  kernel captures 0 of 221 differ; the forward model files on GPU 1 (`gpu_model_files.log`): 66 passed, 1
  skipped. `4cb2da8` and `c05b68c` after it change tests, docs and one kernel comment only; the two limb
  kernel test files passed on GPU 1 with them (29 passed).
- Verdict: worked: 1.6 s to 97 to 99 ms, which is at the 0.1 s limit, not clearly under it.

### The forward model's tau = 2/3 radii on the limb's 'log' blend (`74eb9ef`)

- Why: the forward `EmissionModel` took 0.49 s with reflected light and 0.38 s with
  `emitting_radius='tau=2/3'`; about 0.4 s of each was the radius
  (`runs/emission_100ms/timeline_host_tail_reflected.log`), an XLA pass of `Transit3D.tau` with the default
  `'state'` blend. The limb kernels' radius (entry above) uses the limb's `'log'` blend, as Emission3D's does.
- Measured first (`runs/emission_100ms/radius_blend.py`, `radius_blend_e67518f.log`, HAT-P-32b with the Mg2SiO4
  clouds): with the `'log'` blend the radius moves by up to 1.0e-4 (17 km; median 2.5e-6) at phases 0 and 180
  and 3.4e-5 at phase 90. Fp/Fs with starlight moves by up to 6.4e-4 ppm of 8032 ppm (1.7e-6 relative) at phase
  180 and 3.7e-7 ppm at phase 90.
- Decided: the clean and self-consistent choice. An independent review
  recommended `'log'` for both forward uses of the radius, and `'state'` kept for
  `'transit'`: one blend for the limb's sums and the radius they are scaled to.
- Done: `emission._limb_kappa_blend` gives `'log'` to methods `'limb'` and `'tau=2/3'` (and so to the reflected
  light's radius); `'transit'` keeps `fast_transit.DEFAULT_KAPPA_BLEND`. The module setting
  `emission.RADII_STATE_BLEND = True` gives the earlier radii. The retrieval tests that built a forward
  reference with the `'log'` blend by hand now compare with the forward default.
- Saved outputs (`runs/emission_100ms/radii_log/goldens_74eb9ef.log`, CPU, float64): with the setting on, all
  six sets (795 arrays) are bitwise equal to the earlier references. With the default, 11 of 85 arrays of
  `gr_h` and 41 of 162 of `golden_b` differ (`emitting_radius_m`, `fp`, `fp_fs_ppm` only), by at most 3.2e-9 of
  the array's peak: those grids are coarse and nearly uniform along a ray. The two references were remade at
  `74eb9ef`; the earlier ones are kept as `checks/golden/*_state_blend.npz`.
- Test: `test_the_radii_blend_the_gas_as_the_limb_unless_set` (the radii equal `_chunk_radius` of a
  transmission model with the `'log'` blend, of one with `'state'` under the setting, and the two differ by
  more than 3e-8: 4.3e-8 on that grid).
- Verdict: worked. It is a change of definition of 1e-4 at most in the radius, not a speed-up by itself.

### The forward model's radii from the limb kernels' walk (`197d2ff`, with `48365da`)

- Tried: `Transit3D.limb_emission(radius=True)` returns the radii of chord optical depth 2/3 beside the limb
  sums, from one launch of the chord kernels (`limb_cuda.sums_ffi(radius=...)`, the entry before the last);
  `emission._geometry_group` takes both. Three cases keep the XLA pass (`_radii_of_model`): an opaque deck,
  whose surface depth is in the kept chord; `RADII_STATE_BLEND`; no kernels (CPU, float64, a `'linear'` blend).
  Method `'tau=2/3'` drops the limb sums it does not use.
- Accuracy at production size (`runs/emission_100ms/forward_radius_production.py`,
  `forward_radius_production_wt.log`, phases 0, 90 and 180, clear and Mg2SiO4 clouds): the `'tau=2/3'` radius
  within 5.6e-9 of the XLA pass's and Fp/Fs within 8.4e-9; with reflected light, also with Doppler shifts, Fp/Fs
  within 1.1e-11 of its peak; the thermal flux bitwise equal in every case.
- Time on the working tree that became `197d2ff` (`fwd_radius_wt.log`, cores under a load average of 46 from
  other jobs, ms, against `e05d82a`): clear `'tau=2/3'` 76.1 (376); clouds `'tau=2/3'` 99.7 (1285); clouds
  with reflected light 103.0 (491); reflected light with Doppler shifts 137.2 (2298); clouds 79.9; clear 64.7.
- Found on the way (`deck_calls.py`, `early_probe.py`): clouds with an opaque deck took 411 ms in the median
  and 152 ms in the best call. `clouds._stacked` kept the stacked tables of one set of clouds, and such a call
  prepares two (the disc's clouds and deck; the limb's clouds without the deck, which the limb takes as a hard
  surface). So every call stacked both again and uploaded the scattering tables again (about 340 ms), and the
  early start's test that the gas is the same failed on every second call. `48365da` keeps two sets
  (`clouds._STACKED_SETS`); the case then takes 93 to 101 ms (7 calls of `deck_calls.py`). Still there: with a
  deck `_limb_areas` waits 25 to 43 ms on the device on the limb thread.
- Tests: `test_the_limb_walk_gives_the_radii_of_optical_depth_two_thirds` (clear, clouds, Doppler shifts with
  clouds, a deck; `'limb'` and `'tau=2/3'`): the radii within 1e-7 of the XLA pass, the XLA pass called only
  for the deck, the limb sums bitwise equal to a call without the radii.
  `test_prepare_keeps_the_tables_of_two_sets_of_clouds` fails with one set kept (shown once).
- Memory (`radius_memory_peak.py`, `radius_memory_peak_197d2ff_wt.log`, clouds with reflected light, the
  process's peak on the GPU): the walk keeps one phase's ray depths at a time, 0.73 GB at production size. 1
  phase: 1.59 GB with the walk, 0.90 with the XLA pass; 3 phases: 1.62 and 1.06; 12 phases (one group): 1.98
  and 1.25.
- Review (one independent reviewer, "sound with changes", no defect in the blend, the cache key or the two
  sets; its probes are in `runs/emission_100ms/review_radii/`). Adopted in `4b8147b` and `31f8423`: a walk the
  kernels could not launch was counted and warned about as the limb's XLA fallback, twice with clouds or
  Doppler: it now has its own count and warning; the walk kept its depths outside `max_memory_gb`: it now runs
  only where one phase's depths fit the budget beside the layout and the table (`Transit3D._chord_fits`), else
  the XLA pass gives the radii, with a warning; the decision is made before the limb's host work; five
  statements in the docs and docstrings that the change made wrong. Left: `'tau=2/3'` computes the limb sums in
  the walk and drops them; the two-set cache evicts first in, first out, and doubles the host memory held
  (about 1.9 GB a set for the 13 species of the RM GCM).
- Test added: `test_a_walk_that_fails_is_counted_as_the_radii_not_the_limb` (a launcher that fails; a budget
  that leaves half the depths' size).
- Proofs. `197d2ff` against `e05d82a` (`runs/emission_campaign/proofs_197d2ff/`): 10 test IDs added, none
  removed; CPU suite 1032 passed, 168 skipped; saved outputs `GOLDENS-PASS` against the references of
  `74eb9ef`; GPU suite 153 passed, 1 skipped; kernel captures 0 of 221 differ; the forward model files on GPU 1:
  67 passed, 1 skipped. At the head `31f8423` (`proofs_31f8423/`): the forward and limb kernel files on GPU 1
  116 passed, 1 skipped; saved outputs pass, and with `RADII_STATE_BLEND = True` in the export all six sets
  are bitwise equal to the earlier references (`radii_log/goldens_31f8423.log`); CPU suite 1032 passed, 169
  skipped; the whole GPU suite 154 passed, 1 skipped; against `197d2ff` one test ID added, none removed.
- The budget rule at the head (`radius_memory_peak_31f8423.log`): with the default 2 GB, groups of 12, 24 and
  48 phases and both groups of a 96-phase curve (85 and 11) take the walk; with `max_memory_gb=1.0` a group of
  12 declines with its warning (0.59 GB left for 0.73) and peaks at 1.25 GB in place of 1.97.
- Verdict: worked: the reflected light and `'tau=2/3'` no longer need an XLA pass, except with an opaque deck
  (the next entry removes that exception). Times at the head on cores of its own are in the table entry
  ("Every emission case against 0.1 s a call").

### The radii with an opaque deck from the limb kernels' walk (`f187a82`, with `8e20abb` and `5246c69`)

- Tried: two more variants of the limb kernel (`limb_partial_bare`, `limb_partial_clouds_bare`, the template
  flag `kBare`) keep each ray's optical depth without the heads' gray depth, which in the forward model is the
  deck's hard surface; the sums keep it. The deck's top at each phase's limb centres
  (`Transit3D.deck_radii`, the arithmetic `_radii_of_model` had) is the walk's floor per latitude and limb.
  `limb_emission(radius=True)` no longer declines a deck. `sums_ffi` refuses `radius` with both `gray` and
  `surface` (Emission3D passes `gray`, its deck's extinction, which stays in its chord).
- Time (`runs/emission_100ms/cases_deck_radius_wt.log` against `cases_deck_radius_31f8423.log`, ms): a deck at
  0.1 bar with `'tau=2/3'` 85.2 (364.3); Mg2SiO4 clouds over a deck with reflected light 137.4 (477.4); clouds
  over a deck 100.7; the deck alone 63.4. Five other cases, in turn with the pushed head, twice each: no
  change (clear 66.3 and 65.1 before, 65.9 and 66.4 after; clouds, Doppler, clear `'tau=2/3'` and clouds with
  reflected light within 4 ms either way).
- Accuracy at production size (`forward_radius_production_wt.log`, phases 0, 90 and 180): with a deck the
  `'tau=2/3'` radius within 5.6e-9 of the XLA pass's and Fp/Fs within 8.5e-9; clouds over a deck with reflected
  light, Fp/Fs within 4.1e-12 of its peak; the thermal flux bitwise equal.
- A defect of `f187a82`, found before the push and fixed in `8e20abb`: the two kernels were not in
  `_SHARED_KERNELS`, so a walk with a surface whose staged rows pass 48 KiB failed at launch
  (`cuLaunchKernel: invalid argument`). `test_ffi_launches_are_sized_by_the_rows_a_call_uses` now runs the
  walk with and without a surface and fails without the fix (shown once, 2 of 3 cases).
- Tests: the model-level radii test gains two deck cases and no longer expects the XLA pass for a deck: with
  the surface left in the kept depths the `'deck'` case fails by 4.2e-3 (shown once). The kernel-level radius
  test covers a surface against the float64 numpy reference, alone and with clouds and Doppler shifts, and
  the `gray` with `surface` error.
- Review (one independent reviewer, "sound with changes", no defect in the kernels or the Python; its probes
  are in `runs/emission_100ms/review_deck/`). By running: the four existing entry points compile to identical
  PTX; `deck_radii` is bitwise equal to the loop it replaced; a deck above the top, below the bottom, an odd
  count of levels and tables with no ray reaching 2/3 agree with the XLA pass to 9e-9; a kernel that drops the
  crossings under the surface fails by 1.4e-2 (the XLA reference also walks under the deck). Required and
  adopted in `5246c69`: the case with a deck, Doppler shifts and clouds could not see the deck (its 'cold'
  cloud lifts every radius above it); a case with the 'layer' cloud under the deck fails a kernel that keeps
  the surface for the cloudy variant by 4.2e-3. Left: with a NaN floor the kernel ignores the floor, the XLA
  pass returns NaN.
- Proofs. At `f187a82` (`runs/emission_campaign/proofs_f187a82/`): CPU suite 1032 passed, 171 skipped; saved
  outputs `GOLDENS-PASS`, and with `RADII_STATE_BLEND = True` all six sets bitwise equal to the earlier
  references (`deck_radii` is the same arithmetic). The GPU checks are those of the head, in the next entry.
- Verdict: worked. No emission radius needs an XLA pass on the kernels' path now, apart from
  `RADII_STATE_BLEND` and a walk over the memory budget.

### Limb blocks of 256 rays with Doppler shifts (`1bd7343`)

- Tried: the rays a block of the limb sums' kernels holds (`limb_cuda._THREADS`, 128). An Nsight trace had the
  limb with clouds and Doppler shifts at 70 ms against 46.5 without shifts, a block's staged rows taking 32.0
  KB of shared memory against 21.8.
- Measured at `31f8423` with the constant changed in an export (`runs/emission_100ms/`,
  `threads_per_block_31f8423.log`, `threads_256_ab_31f8423.log`: three runs each in turn, cores 56-61;
  `threads_384_512_31f8423.log`: two runs each; medians, ms, 128 then 256):
  - EmissionModel: Doppler 85.5 to 87.1, then 80.0 to 81.4; clouds with Doppler 112.1 to 116.8, then 99.3 to
    102.1; the same at phase 0, 129.4 to 132.8, then 119.6 to 121.4; clear 64.6 to 68.8, then 66.3 to 68.5; a
    deck 63.3 to 65.8, then 64.0 to 64.9; clouds 79.8 to 84.8, then 85.9 to 87.1.
  - Emission3D: Doppler 79.1 to 80.4, then 72.9 to 76.9; clouds with Doppler 103.5 to 104.6, then 95.3 to
    97.9; clear and clouds the same within 3 ms.
  - The gradient is slower with 256 (`limb_adjoint`): clear 337.8 to 341.8, then 394.8 to 397.7; Doppler 489.4
    to 491.9, then 560.7 to 564.4.
  - Other sizes with Doppler: 384 rays as slow as 128 (87.9 and 88.3; with clouds 114.3 and 115.7); 512 between
    (82.0 and 83.9; 105.1 and 109.5); single runs of 160 and 192 gave 79.7 and 85.9. So the gain is not a
    steady function of the block's size, and the cause was not found (occupancy alone would favour 384 and
    512 too).
  - The disc kernels (`column_cuda`, `scatter_cuda`) with 256 columns a block
    (`disc_threads_256_ab_31f8423.log`, two runs each): no gain in any of six cases (clear 65.0 and 63.8, then
    67.9 and 67.8; clouds with Doppler 109.3 and 112.5, then 114.4 and 114.4). Not adopted.
- Adopted: the sums' kernels keep their partial sums per 128 rays whatever the block's size (`kSumRays`; a
  block writes blockDim.x / 128 rows), so the size changes no bit of the result. A launch with Doppler shifts
  takes 256 rays a block (`_SHIFT_THREADS`); launches without shifts and `limb_adjoint` keep 128.
- Result on the tree that became `1bd7343` (`cases_block_size_wt.log`, cores 50-55, ms, against the matrix at
  `31f8423`): EmissionModel Doppler 79.7 (84.2), deck and Doppler 76.1 (82.7), clouds with Doppler 99.8
  (112.6), the same at phase 0 119.9 (129.0), reflected light with Doppler 127.6 (139.6); Emission3D Doppler
  74.6 (80.3), deck and Doppler 70.8 (75.3), clouds with Doppler 97.3 (105.0), with starlight too 120.0
  (130.0); gradients 350.7 clear and 489.3 with Doppler.
- Calls without shifts, whose kernels were compiled again (`block_size_controls_5246c69.log`, `8e20abb` and
  `5246c69` in turn, eight runs of five cases): no cost. The first four runs rose steadily in time order
  whichever commit ran (clear 63.9, 64.2, 65.0, 67.6: the card or the machine's load); in the last four, in
  reversed order, the two commits agree within 1 ms (clear 66.8 and 67.4 before, 67.5 and 67.2 after; clouds
  87.3 and 86.3, then 86.5 and 86.4; Emission3D clear 62.8 and 62.7, then 62.0 and 61.9; the clear gradient
  346.7 and 346.7, then 348.2 and 344.0).
- Tests: `test_the_limb_sums_do_not_depend_on_the_block_size` (540 rays, blocks of 128, 256 and 384 rays,
  with clouds and the radius walk: bitwise equal); it fails when the reduction reads one row a block (shown
  once). The 86 CUDA captures of a tree with every limb block at 256 rays are bitwise equal to those of
  `197d2ff`.
- Proofs at the head `5246c69` against `31f8423` (`runs/emission_campaign/proofs_5246c69/`, the four commits
  together): 5 test IDs added, none removed; CPU suite 1032 passed, 174 skipped; saved outputs `GOLDENS-PASS`;
  GPU suite 159 passed, 1 skipped; kernel captures 0 of 221 differ (86 CUDA, 135 Pallas); the forward model
  files on GPU 1: 67 passed, 1 skipped. The docs build gives the 4 known warnings. Pushed.
- Verdict: worked, 5 to 13 ms off every call with Doppler shifts, no result changed. Open: why 256 and not
  384 or 512.

### The limb kernel again: the transmission as a running product, and where a Doppler call's time goes

- Tried (`runs/emission_100ms/limb_running_product.log`, scratch copies of `limb_emission.cu` at `197d2ff`,
  the limb alone by `limb_cloud_cost.py`, GPU 1 alone, cores 8-11 shared with another job): the transmission
  carried as a product of exp(-d), which saves one of the four exponentials of a crossing and wavelength.
  Result: 45.6 to 43.2 ms with the clouds, 42.0 to 39.6 clear (2.4 ms, 5 %), the same in a second pair of
  runs; testing the stop after the crossing in place of before it gains nothing more
  (`limb_running_product.diff`: both, the second under `STOP_AFTER`). This form was tried
  when the kernel was written ("Emission per call"): it drifts by 1.9e-7 in the mean against float64.
- Verdict: not adopted: 2.4 ms for a change of every limb sum's bits and a known drift. The limb's 40 to 46 ms
  stay: the earlier ablations (stencil reads, 32 wavelengths a lane, launch bounds) found nothing larger.
- A Doppler call's steps (`call_timeline.py ... doppler`, `timeline_doppler_31f8423.log`, T scaled from call
  to call): with the Mg2SiO4 clouds the scattering columns are launched 5.7 ms after the call starts (the early
  start takes them), the limb's kernel is launched at 38 ms behind them, and it ends at 108.6 ms of a 109.9 ms
  call. Clear with Doppler: limb launched at 25 ms, done at 83.0 of 83.9 ms. So the GPU is busy from 6 ms on:
  the Doppler limb takes 53 to 58 ms (each table node at two pixels) against 42 to 46 without. No host gap is
  left to close in these calls.

### Where an Emission3D call with clouds spends its time (measured at `31f8423`)

- Tried (`runs/emission_100ms/e3_cloud_split/`: `split.py`, `analyze.py`, `kernels.py` and their logs; a CUDA
  trace by Nsight Systems, kernel times on the GPU's clock, median of the last 20 of 25 calls; wall times
  under the trace within 2.5 ms of `cases_31f8423.log`), ms, wall / limb kernels / disc kernel / XLA
  operations / GPU idle inside the call:
  clear 59.4 / 41.5 / 13.6 / 1.7 / 1.6; Mg2SiO4 clouds 80.9 / 47.2 / 27.7 / 2.2 / 2.4, at phase 0: 94.8 / 46.4 /
  42.6 / 2.0 / 2.5; clouds with Doppler 103.1 / 70.9 / 26.7 / 2.5 / 1.5; clouds, starlight and Doppler 128.0 /
  91.0 / 31.4 / 2.6 / 1.4. The two kernels are 92 to 97 % of a call; 1.3 to 2.1 ms more pass outside the GPU's
  span (dispatch and return).
- The limb with Doppler shifts takes 70 ms against 46.5: each table node is read at two pixels, and a block's
  shared memory grows from 21.8 to 32.0 KB (20.0 clear). Keeping the rays' depths for the radius adds 19 ms
  to the Doppler limb (89 against 70), against 7 to 11 without Doppler.
- The optics table built in every call (`emission_kernels.py`, the stack of extinction, albedo, co-albedo
  and asymmetry): 0.5 ms for one species. With the table built once and captured, the outputs of the four
  cloudy cases are bitwise the same and the calls 1 to 2 ms shorter, within the run scatter. Not done.
- Verdict: a record. No host or XLA work is left to remove beyond about 2 ms: the cases over 0.1 s are the
  limb kernel with Doppler shifts and the kept depths.

### Plain JAX path: the disc's wavelength batch and the chunk (measured, not adopted)

- Tried: `emission_disc.DISC_BATCH` (wavelengths the disc's thermal solve takes together; 1 today) and a larger
  wavelength chunk, on HAT-P-32b with the kernels off, slant sampling on, float32, phase 180
  (`runs/emission_campaign/disc_batch.py`, logs `disc_batch_*.log`). One run each, beside other jobs on the GPU.
- Result, forward / gradient in T, clear: batch 1, chunk 22: 1172 ms / 8614 ms. Batch 16, chunk 22: 779 / 3410.
  Batch 22, chunk 22: 855 / 2830. Batch 64, chunk 64: 990 / 6240. Batch 256, chunk 255: 886 / 7036 (peak memory
  5 GB against 1 GB). With Doppler: 2179 / 9508 at batch 1, 1211 / 6010 at batch 22. With a gray deck:
  1497 / 10928 at batch 1, 1252 / 5374 at batch 22.
- Verdict: inconclusive, not adopted. A batch near the chunk of 22 gives about 3 times on the gradient and 1.4
  times forward, and larger chunks are slower again. It does not reach the kernels' speed, so the gradient goes
  through adjoint kernels instead. The batch still matters for the calls the kernels do not cover; adopting it
  needs a CPU timing (the comment says 1 is right there) and new golden references.

### EmissionModel inside jit / vmap through jax.pure_callback (not done)

- Tried: wrapping an EmissionModel call (production HAT-P-32b clear, opacity_0p5-12um) in jax.pure_callback, called
  under jit and vmap on the GPU, JAX 0.12.1 (emission_jax/proto*.py, not kept). A plain GPU JAX function nested in a
  callback works.
- Result: (1) pure_callback needs JAX_PLATFORMS to list cpu, and runs the callback with the default device set to
  the CPU. striker then puts its arrays on the CPU while jax.default_backend() is still 'gpu', so the CUDA kernels get
  host pointers: CUDA_ERROR_ILLEGAL_ADDRESS. The same crash would follow any user call under jax.default_device(cpu)
  on a GPU machine: the kernels' supported() checks the backend, not the arrays' device. (2) With the callback body
  under jax.default_device(gpu), the first call hangs with the GPU idle (stopped after ~10 min): a deadlock.
- Verdict: failed; not easy. Doing it properly means XLA FFI custom calls for the two kernels (C++ handlers on
  XLA's stream) and the host-side setup and checks rewritten as traced JAX. The supported() device check is a small
  separate fix, not made.

### What is and is not NumPy in the geometry

- Read, not run: `geometry.py`'s functions (the raystrike path) are written to give finite gradients with respect to
  radii (`tests/test_geometry.py::test_geometry_gradients_are_finite`). The fast backend's crossing layout is
  assembled with NumPy index arrays and weights from `level_geometry` and `_crossing_rows` and stored as model
  arrays, so no gradient reaches the altitude grid through `Transit3D`. `with_temperature` is NumPy too. A gradient
  with respect to the altitude grid (hydrostatic with a changing grid) would need those layouts rebuilt in JAX.

### Composition and the opacity table

- Tried: reading `opacity/table.py`, `opacity/chimera.py` and `fast_transit.py`.
- Result: the table is `log10 kappa(T, P, wavelength)` with the equilibrium abundances (the `chem_file`) folded in when
  it is built (`from_dat`, `from_pca` and `from_prt` all take one). Metallicity and C/O are therefore not inputs to a
  call. Rebuilding the production table from the `.dat` files took 29 s plus 7 s to save (measured, once). The
  transmission model calls an opacity provider with keywords on the log blend (a pluggable path); emission's block
  kernel takes the table directly. No per-species path was found by reading signatures; not run.
- Verdict: a retrieval of composition needs a grid of tables or per-species opacities mixed on the device. Neither
  exists in striker.

### What would limit a 3D retrieval, in order

1. **Emission has no gradient path and costs 4-8 s per spectrum** (10.6 s cloudy, one run). The kernel
   differentiates; the driver does not. A float32 compiled column stage takes 0.07 s in place of 2.2 s for clear
   sky (scratch prototype, entry above); the limb stage (1.8 s with the table hash) is then what is left.
   Measured: the time, the GPU share (20-45%), the kernel gradient, and the column stage's split (about half
   float64 arithmetic, half host work).
2. **Hydrostatic balance is a missing JAX function, not a structural limit.** On the supported route
   (`with_temperature`) every step rebuilds the model (0.8-1.1 s against 0.17 s) and nothing differentiates. With a
   fixed altitude grid and P computed from T in JAX, transmission steps cost 0.17 s and gradients 0.3-0.55 s
   (measured separately; the combination is not built).
3. **Clouds do not follow a new T** (verified), and cloudy emission is 2.5 times slower.
4. **Composition is fixed in the table.**
5. **Transmission gradient memory and time**: 0.3-0.55 s and 3.5-6 GB at a batch of 1136, once the batch loop is
   differentiated by hand. Smaller than the items above.
6. **Per-step compute** (0.07-0.16 s forward): the kernel-level work in the earlier Performance entries. It matters
   after 1-4.

Example costs, on one GPU, for 10^5 forward steps: transmission with the rebuild route 0.8-1.1 s is 22-31 hours;
with fixed altitudes and P from T, 0.17 s is 5 hours; emission 4-8 s is 5-9 days. A gradient method with 10^3 steps
costs 0.3-0.55 s per step for the transmission core. The sampler, the number of parameters and the resolution are the
user's choices and are not set here.

## Bug hunts (branch isaac-dev, from `02449c0`)

### Read-and-probe bug hunts by slice, in rounds until a round finds nothing

- Tried: the code split into five slices (forward transmission; forward emission; retrieval package; inputs: GCM
  readers, clouds, tables; GPU kernels and FFI). Each round, each slice is read and probed with
  scripts on a copy at one commit; a second reviewer only reads. Every claim is reproduced before a fix; every fix
  gets a test that fails on the old code, and the five forward/retrieval golden sets (183, 150, 101, 85 and 114
  arrays) must stay bitwise equal unless the fix is a declared numerics change. Stop rule per slice: a round with
  no confirmed wrong-result, crash, NaN or bad-input bug.
- Result: 36 commits, `d659b21` to `4a189d9` (count of confirmed bugs not tallied; the ledger is in
  runs/bughunt/ledger.md). Not only the declared numerics change `614b31d` changes outputs: the default float64
  path stays bitwise on the five golden sets, but these change numbers for some inputs (each commit says so):
  - one longitude column, or a pole row with longitude noise, dropped or doubled an opaque deck in transmission
    (59 ppm missing, +461 ppm);
  - the limb kernel's zero padding gave NaN gradients when a chunk split unevenly (2444 of 2560 Emission3D limb
    gradients), and forward-mode derivatives of the limb were NaN everywhere (padding rows at T = 1 K overflow
    expm1);
  - Doppler 'first'/'second' reference phases were not periodic (40x error on nodes near 360 deg);
  - slant sampling lifted opaque decks (next entry);
  - raystrike took pressure products in float32 for float32 input (NaN below 1e-19 Pa);
  - `1c6afdc`: doppler_pad held a blueshift, not the larger redshift (3 pixels short at R = 1e5, 2000 km/s; NaN
    depths); it can grow by 1 pixel. `84c8552` does the same for the emission edge trim (4 pixels short);
  - `9d209eb`: extend_top with g = GM/r^2 (vary_gravity=True only) adds levels; the RM cloud remap of the bottom
    cell changes on non-uniform levels;
  - `4054efe`: the level builders and Transmission3D geometry run in float64 for float32 radius or altitude;
  - `90c8588`, `6edf8ae`: in the C velocity convention (raystrike, or convention='c') the line-of-sight speed reaches
    omega times the top shell's outer radius away from phase 0 (+6 % at phase 20, +22 % at 35 on thick tops), so
    shells c and mid refused valid input or under-trimmed edges; the bound, default vmax and trim now use that
    radius there, and the top level in the observer convention.
  The rest were inputs accepted silently (NaN or negative cloud tables, unsorted axes, a reference pressure above
  the column top, levels below altitude 0), crashes on valid input (tuples of radii, 0-d array counts, states
  without winds), GPU resource bugs (shared-memory size ignoring static shared memory; one idle workspace kept per
  shape) and wrong docs.
- A second reviewer round at `a7ce8bc` (all slices) made 9 claims: 7 reproduced and fixed (`d728714`,
  `4054efe`), 1 left as a todo (float32 wavelengths in forward emission, estimated, not run), 1 disproved at phase 0: that
  the Doppler speed bound needs the top shell's outer radius. At phase 0 the line-of-sight speed is the rotation
  rate times the impact parameter, within r_planet + max(z); but a later round found that away from phase 0, in the
  C velocity convention, it reaches the outer radius (+6 % at phase 20, +22 % at phase 35 on thick tops), so the
  claim was right in substance.
- Slices clean at: forward transmission round 5 (numerics; round 5 found only regressions of the newest save fix),
  forward emission round 5, retrieval round 5, inputs round 5 (`3154684`). GPU: rounds 3 to 6 (`3154684` to
  `68b45a4`) found NaN and gradient bugs, all fixed: the CUDA clips (fmaxf/fminf) and the Pallas clips (min/max)
  turned a NaN into a finite value, so a TableOpacity with zero opacity (-inf, not floored then) gave limb spectra
  up to 0.8 % off and disc 3e-4 off; the limb skip dropped a NaN or an infinite B behind an opaque crossing; the
  Pallas kernel indexed tables of 2**31 values with int32 (crash); the kernel path's gradient with respect to the
  table was silently 0 (`cf13421`, `599985c`, `2d513de`, `00c742a`, `68b45a4`). Finite outputs stayed bitwise
  equal (CUDA 60 arrays, Pallas 135, six golden sets). Round 6 found no wrong number, only messages and a list
  table (`1a91ad5`, `e943868`); round 7 (`e943868`) found none: GPU clean.
- Verdict: worked. Each round on a slice found fewer and smaller bugs. A fix can carry its own bug: the slant-cloud
  fix needed four rounds of its pointwise test (reverse order; every other column; each column alone; plus all
  cells shuffled, for reads along latitude or the ray); the atomic table save first lost symbolic links,
  permission bits and the overwrite=False promise (fixed as results.save does).

### Slant sampling and clouds given as functions (forward emission, `614b31d`, `4ca2823`, `c5d7856`, `afe31cb`)

- Tried: with slant_sampling=True, every cloud field was interpolated bilinearly between the four nearest columns,
  so a cell was cloudy if a neighbour was: a 0.05 bar deck sat at 0.040-0.047 bar, and its reflected light was 3-10
  times the slant-off value (12x24x30 day-night case, phases 110-180). Fix: clouds whose extinction or albedo /
  asymmetry factor is a function of (T, P) are evaluated on the ray-sampled T and P the gas uses. Array clouds
  (BinnedCloud) are still interpolated.
- Result: deck cells match the sampled pressure exactly (124-130 of 4680 cells wrong before); slant on / off
  reflected 1.08 / 1.01 / 0.88 at phases 110 / 150 / 180 (was 6.0 / 3.4 / 3.0). Slant-off and array-cloud outputs
  bitwise equal (633 arrays); slant-on function-cloud outputs change (decks up to 0.93 relative in reflected light,
  6e-4 in Fp/Fs; hazes up to 2.5e-2 reflected). Phase-curve steps of up to 63 % between 5-deg phases remain on that
  grid, from whole-level deck quantisation; they shrink to the slant-off size at 24x48x60.
- A function is now called on the sampled cells, not the grid, so it must be pointwise. Functions that fill by grid
  index or use statistics of their cells (mean, max) gave silently wrong clouds; each is now also evaluated on each
  visible column alone and on all cells in a fixed shuffled order, and refused if either differs. No valid function was refused in tests (float32 numpy and jnp,
  jit, 24x96x60 and 1x24x30 grids: difference exactly 0).
- Verdict: worked for the bias. Not measured: whether array clouds (RM condensates with sharp bases) lift the same
  way.

### Opaque layers and the bottom layer in the two-stream solve (forward emission, `01def95`, `d9f1e58`)

- Tried (Fix A): every thermal solve clipped a layer's optical depth to DTAU_MAX (30, or 1e6 where it scatters) and
  took the source slope b1 = Delta B / dtau from the clipped value, so an opaque layer emitted B_top + Delta B / 30.
  The slope now takes the layer's own depth, floored at DTAU_MIN and capped at DTAU_SLOPE_MAX = 1e30; the
  exponentials and thin-layer terms stay clipped. Same change in the JAX solves, the Pallas and the CUDA kernel.
- Result: an opaque layer against the analytic intensity: error 1.8e-4 (dtau 31) to 5.5e-3 (dtau 1e8, inf) falls
  to 1.6e-14; albedo 1e-9 against 0 on opaque layers 3.8e-3 to 5.3e-3 falls to 1.7e-10; one layer of dtau 100
  against ten of 10: 5.9e-3 falls to 5e-14; CUDA and Pallas on an opaque disc 2.4e-3 falls to float32 rounding.
  Saved outputs: 108 of 795 arrays move, only where a layer is above the clip (a control with the old cap is
  bitwise equal): Emission3D black deck 4.6e-3 to 6.3e-3; gray deck (albedo 0.7) Fp/Fs up to 4.3e-9; clear columns
  with deep opaque layers up to 1.8e-10. New references carry the suffix _numA.
- Tried (Fix C): two_stream damps the bottom layer's slope for the flux system; the upward-intensity source used
  the undamped slope. A hybrid (scattered part with the damped slope, the layer's own emission with the real one)
  against an independent integration of the flux equations: error +5.2e-2 falls to -7e-15 (the fully damped form
  -1.5e-3); a vanishing bottom layer at w0 0.9: 4.6e-2 falls to 9e-10. On a cloudy grid (w0 0.9) Fp/Fs moves 1e-5
  to 2.8e-4; no saved output moves (_numC equals _numA).
- Verdict: worked for both. Tests: tests/test_opaque_layers.py, tests/test_bottom_layer_slope.py.
- Tried (lower boundary, `79fee16`): the scattering solve's flux system saw the bottom at B of the bottom layer's
  top edge, the intensity seed at B of its bottom edge. The bottom row now adds the rest of the layer's Delta B
  (exactly 0 for dtau above about 37 in float64, 17 in float32).
- Result: an analytic conservative slab (w0 = 1): -34 % to -68 % falls to 1e-6 to 5e-5. Against the same column on
  a thick black layer at T_N: misses of 0.16 to 0.66 fall to 2e-8. Splitting the bottom layer k times: the old
  code converges at first order (-15 % unsplit), the new at second (+0.8 % unsplit, 1.6e-7 at k = 256). A cloudy
  column with a non-thick bottom layer rises up to 20 to 25 % at 1 um. Clear columns, the GPU kernels and the
  reflected light are bitwise unchanged; all 795 saved arrays are bitwise unchanged (their bottom layers are thick).
  What moves: cloudy forward emission and Emission3D with a cloud state where the bottom layer is not thick.
- Tried (NaN gradient, `e70f6aa`): delta_eddington_scale multiplied an infinite dtau by (1 - w f), giving NaN in
  d/dw0 and d/dg0. A guarded where: values bitwise unchanged on 432 arrays; the gradients at dtau = inf equal those
  at dtau 3e38 (float32) and 1e300 (float64) bit for bit.
- Not tested by design: the cpb/cmb choice of `01def95` reaches the top of the atmosphere only through the clip's
  exp(-30) leak (todo.md), so a test of it would lock that leak in.
- Verdict: worked for both; plan and results reviewed independently.

### Speed of the retrieval models at `e943868` (forward and gradient)

- Tried: Transmission3D, Emission3D (kernel and JAX paths) and the forward EmissionModel on HAT-P-32b clear,
  48x96x60 cells, 49x28 table, float32, one phase (emission 180, transmission 0), RTX 6000 Ada (GPU 1), median of 10
  calls; the gradient is of a chi-square with respect to the temperature field, all wavelengths at once. The full
  31783 wavelengths, and every 10th, 20th and 40th (runs/speed_e943868/time_models.py, run*.log).
- Result (ms per call; gradient peak GPU memory):

  | wavelengths | EmissionModel | Emission3D kernel | Emission3D JAX | E3D gradient | Transmission3D | T3D gradient |
  |---|---|---|---|---|---|---|
  | 31783 | 79.6 | 81.7 | 1127 | out of memory | 117.6 | out of memory (asks 104 GB) |
  | 7946 | | 24.4 | 357 | out of memory (134 GB) | 36.7 | 162 (29.7 GB) |
  | 3179 | | 12.0 | 137 | out of memory (54 GB) | 23.7 | 87.5 (16.0 GB) |
  | 1590 | | 7.9 | | 953 (29.3 GB) | 16.6 | 39.5 (3.7 GB) |
  | 795 | | 5.6 | | 480 (15.0 GB) | 14.7 | 26.1 (2.0 GB) |

  Compile: Emission3D kernel 1.8 s, JAX 5.8-6.8 s, its gradient 13-14 s; Transmission3D 5.2-5.7 s, gradient 5-6 s.
- Verdict: forward speed met (Emission3D's kernel path matches EmissionModel). Gradients are the limit: Emission3D's
  (jax.vjp of the JAX path, every chunk's residuals kept) needs about 18 GB per 1000 wavelengths on this grid and
  takes about 0.6 ms per wavelength, so on a 48 GB card it fits up to roughly 2500 wavelengths; Transmission3D's fits
  at 7946 but not at 31783 (before the fix in the next entry).

### Gradient memory: recompute each wavelength chunk (`fbcfa91`, `ff657e6`)

- Tried: jax.checkpoint on the body of every chunk loop (Disc.flux, fast_transit.limb_sweep,
  Limb.emitting_radius, Transmission3D), so the backward pass recomputes one chunk at a time.
- Result: at 31783 wavelengths on HAT-P-32b (float32, GPU 1, median of 5) Emission3D's gradient takes 8.7 s and
  0.76 GB, Transmission3D's 358 ms and 5.05 GB (both out of memory before). With several chunks it is also faster
  (Emission3D at 1590 wavelengths 856 -> 443 ms); one chunk costs 12 % more. Compiled temporaries from 2 to 8
  chunks: 3.08 and 2.50 times before, 1.00 after. The emitting radius alone looked flat to 8 chunks but grew past
  that (15.5 MB at 64 chunks against 6.4 MB); its checkpoint was needed. Forward outputs bitwise unchanged;
  Transmission3D's gradient bitwise unchanged with TableOpacity; Emission3D's moves at rounding (1.9e-14 of the
  max in float64). All 795 saved arrays bitwise unchanged.
- Side effect found: the recompute let XLA's algebraic simplifier form P k T (about 1e-40, 0 in float32) in the
  PCA and grid providers' number-density derivative, giving inf gradients at top pressures near 1e-20 Pa. Fixed
  with a custom derivative dP/P - dT/T (forward bitwise unchanged; it skips integer inputs' float0 tangents).
- Verdict: worked. Plan and results reviewed independently. Tests: the memory tests in
  test_retrieval_emission.py, test_retrieval_transmission.py and test_retrieval_emission_clouds.py, and the
  provider test in test_retrieval_state.py.

### Checks and speed at `c91d93d` (the baseline for the speed campaign)

- Tried: the full CPU suite, the GPU test files, the six golden sets and the model timings on one export of
  `c91d93d` (`runs/baseline_c91d93d/run.sh`, logs beside it). Timings: HAT-P-32b clear, 48x96x60 cells, 31783
  wavelengths, 49x28 table, float32, one phase, RTX 6000 Ada (GPU 1), median of 10 calls, gradient of a chi-square
  in the temperature field (`time_models.py`).
- Result:
  - CPU suite 1012 passed, 100 skipped (27 min); GPU files 69 passed, 1 skipped (7 min); 795 golden arrays bitwise
    equal. Of the CPU skips 54 need a GPU and 46 need the tutorial data. That data is not on the workstation: its download
    script holds placeholders until the Zenodo record is published, so these 46 tests do not run here.
  - Per call:

    | model | forward | gradient | gradient peak memory |
    |---|---|---|---|
    | EmissionModel | 76.9 ms | | |
    | Emission3D, kernel path | 81.5 ms | 8777 ms | 0.76 GB |
    | Emission3D, JAX path | 1414 ms (min 1095) | 9676 ms | 0.76 GB |
    | Transmission3D | 119.2 ms | 364.5 ms | 5.05 GB |

  - EmissionModel against its 0.066 s record at `be97ba4`: both commits timed in turn on GPU 1 with
    `runs/emission_regression/run.sh` (new T each call, median of 10): `be97ba4` 69 and 76 ms, `c91d93d` 77 and
    75 ms; one-shot emission() 101 and 121 ms against 122 and 128 ms. Load average 22.8, tests running on other
    cores.
  - Again at `dd29c82`, after the clean-up (`runs/cleanup_c91d93d/timing_dd29c82.log`, load average 28):
    EmissionModel 68.3 ms; Emission3D kernel path 81.6 ms forward, 8805 ms gradient, 0.76 GB; JAX path 1128 ms and
    9836 ms; Transmission3D 130.8 ms forward, 380.2 ms gradient, 5.05 GB. That run shared cores 8-15 with other
    jobs. Transmission3D at both commits in turn on idle cores 56-63 (`runs/cleanup_c91d93d/t3_ab.log`):
    `c91d93d` 117.9 and 121.3 ms forward, 350 and 356 ms gradient; `dd29c82` 119.4 and 121.8 ms, 354 and 354 ms.
    No change.
  - All three in turn in one process on cores 56-63, six rounds of 10 calls
    (`runs/emission_regression/budget_ab.py`): EmissionModel 80 to 84 ms (median; best call 73 to 80 ms),
    Emission3D with its 644-row budget 84 ms in every round, Emission3D with a 340-row budget 65 ms. Alone
    (`budget_check.py`) the 340-row model takes 62 to 64 ms per call and its ten outputs are bitwise equal to the
    644-row ones. Emission3D differs from EmissionModel by 9e-7 at most with slant_sampling=False, and by up to
    11 % (median 2.7 %) with the default slant sampling, which Emission3D does not have.
  - With Doppler shifts and with a gray deck at 0.1 bar, same case on the ln-uniform table, idle cores, median of
    5 calls (`runs/emission_campaign/baseline_cases.py`, log beside it): Doppler, EmissionModel 2559 ms and
    Emission3D 2040 ms; gray deck, EmissionModel 7342 ms and Emission3D 1402 ms; clear in the same run 66.6 ms and
    81.3 ms. Neither model has a kernel for these cases. RM clouds with scattering were not timed.
- Verdict: worked for the checks (oracle criteria 1, 2, 3 and 5 met, apart from the 46 tests that cannot run
  here; both gradients fit on one GPU). Criterion 4's 10 % limit is not settled: EmissionModel's time moves between
  66 and 84 ms with the load and the process (about half of its call is host work), while Emission3D stays at 82
  to 84 ms, so the measured ratio runs from 0 % to 19 %. The cause of Emission3D's extra time is its table-row
  budget: 644 rows from the temperature range against about 300 rows that a call touches. With a 340-row budget it
  is faster than EmissionModel in the same run.

### Final clean-up before the stopping point (`977adbd`..`c91d93d`)

- Tried: remove old code outright (five functions only tests called; the ignored bands and path_matrix arguments),
  one duplicated integer check merged, size-limit-ok reasons instead of module splits, the long module docstrings
  moved to docs pages (GPU, settings, transmission and emission methods, inputs), stale docs fixed, and the 22
  round-numbered test files regrouped into 14 topic files.
- Result: code equal apart from the intended removals (845 items equal, 11 changed, 6 removed; checked again by an
  independent reviewer). Tests: 1112 IDs with the same fixtures, the same resolved helpers and the same outcome per
  test as before (1012 passed, 100 skipped; the 7 removed IDs went with the removed functions). The six saved
  output sets bitwise equal; the CUDA (60) and Pallas (135) kernel captures bitwise equal; docs build with the same
  37 warnings. One README claim lost its only test (the crossing layout's size; todo.md).
- Proof tools kept in `checks/`: golden/run.sh, kernels/run.sh, ast/astdiff.py.
- Verdict: worked.

### Clean-up of code, docs and workspace before the speed campaign (`c91d93d`..`dd29c82`)

- Tried: an audit of the whole package in four slices, then only the edits that cannot change a result.
  - Code: the limb geometry helpers moved from rt/fast_transit.py to rt/geometry.py (fast_transit still exports
    them by name); the Doppler pixel-shift arithmetic of the two retrieval models shared in retrieval/doppler.py;
    unused arguments, aliases, one unused return value and the unused PCAOpacity.cs removed; two kernel fallback
    messages now give the count, the limit and the fix; Python requirement set to 3.12, which the pinned JAX needs.
  - Docs: every statement of the README and of 11 docs pages checked against the code (about 650 statements, about
    60 corrected); markup faults fixed.
  - Tests added: the Python copies of the kernel constants against the kernel files, the NumPy against the JAX
    Planck function, and the README's crossing-layout sizes on built models.
  - Workspace: one checkout (`striker/` on isaac-dev, the worktree removed, the editable install now points at it);
    the duplicate table `data/opacity_0p5-12um_full`, the 2.3 GB of .dat files in `data/opacity_1-5um_full` and
    leftover files in `runs/fast_emission` deleted; loose scripts in `runs/` moved into topic folders. The
    file list and checksums from before are in `runs/cleanup_c91d93d/manifest_before.sha256`.
- Result (`runs/cleanup_c91d93d/proofs.sh`, logs beside it; proofs at `7b849dd`, and `7b849dd`..`dd29c82` changes
  docs and docstrings only: 1932 of 1932 syntax trees equal):
  - Code against `c91d93d`, docstrings ignored: 1846 items equal, 70 changed, 10 removed, 11 added, 5 moved, all
    intended. An independent reviewer read the diff and found no change of a number, dtype, operation order,
    default or public name. It found one broken caller outside the repository
    (`runs/profiles/profile_striker.py`, repaired) and six wrong statements in docs and docstrings (corrected).
  - Six golden sets (795 arrays) bitwise equal, also when rerun from the single checkout. CUDA (60) and Pallas
    (135) kernel captures bitwise equal.
  - CPU suite 1015 passed, 100 skipped (22 min); GPU files 69 passed, 1 skipped (6 min). Test IDs: the 1112 of
    `c91d93d` plus the 3 new ones.
  - Docs build: 4 warnings against 37 at `c91d93d`. The 4 are the notebook pages, left out because the workstation has no
    pandoc. The notebooks were read against the code but not executed (no tutorial data).
- Found and not changed (they would change a result or a behaviour): todo.md, "Engineering" and "Science
  decisions".
- Verdict: worked. Oracle criteria 1, 2, 3 and 5 hold at `dd29c82`, apart from the 46 tests that need the tutorial
  data. Criterion 4 (speed) is as before the clean-up: see "Checks and speed at `c91d93d`".
