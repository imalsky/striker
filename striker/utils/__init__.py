"""Utilities: physical constants, logging, and spectral helpers.

    constants: physical constants (SI, as np.float64).
    log: striker's logging (set_level, at_level, warn_once).
    spectral: convolve_to_resolution, planck_nu (NumPy).
    interp: interp_columns, bracket_clamped, bilinear (NumPy / JAX).
    paths: portable_path, portable_meta (paths fit for shared metadata).
    checks: shared plausibility checks (rotation rate, ascending grids).
"""
