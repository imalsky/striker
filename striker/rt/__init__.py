"""Radiative transfer: the transmission and emission calculations.

The user-facing entry points are in striker.spectra; these modules hold the
machinery:

    transmission: transmission spectra (the API and both backends' drivers).
    emission: emission spectra and phase curves.
    fast_transit: the fast transmission backend (the ray crossings' layout,
        opacities looked up per crossing or per (column, level) pair).
    raystrike: the C-code-faithful transmission backend.
    two_stream: the two-stream emission solver (Toon et al. 1989).
    flux: disc integrals and transit depths.
    geometry: ray-strike path lengths and crossing angles.
    doppler: line-of-sight velocities and rotation.
    column_cuda: the clear-sky column solve as CUDA kernels (NVRTC).
    column_kernel: the same solve as a Pallas kernel, the fallback.
    limb_cuda: the fast backend's limb emission sums as CUDA kernels.
    _cuda: loading and launching CUDA modules (NVRTC, the driver API).
    _ffi: CUDA kernels as XLA custom calls, usable in jit and vmap.
"""
