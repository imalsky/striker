"""Inverse models for retrievals: pure JAX, jit- and vmap-able over samples.

    state: AtmosphereState and the hydrostatic level builders.
    geometry: the ray geometry rebuilt in every call.
    transmission: Transmission3D.
    results: the result tuples and depth_ppm.

See docs/retrievals.rst.
"""
from striker.retrieval.results import (Diagnostics, EmissionResult,
                                       TransmissionResult, depth_ppm)
from striker.retrieval.state import (AtmosphereState, floor_columns,
                                     from_atmosphere, level_altitudes,
                                     on_altitude_levels)
from striker.retrieval.transmission import DOPPLER_MODES, Transmission3D

__all__ = [
    'AtmosphereState', 'Diagnostics', 'DOPPLER_MODES', 'EmissionResult',
    'Transmission3D', 'TransmissionResult', 'depth_ppm', 'floor_columns',
    'from_atmosphere', 'level_altitudes', 'on_altitude_levels'
]
