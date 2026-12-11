"""Inverse models for retrievals: pure JAX, jit- and vmap-able over samples.

    state: AtmosphereState and the hydrostatic level builders.
    clouds: RMClouds, the condensate clouds of each sample's temperature.
    geometry: the ray geometry rebuilt in every call.
    transmission: Transmission3D.
    emission: Emission3D.
    results: the result tuples and depth_ppm.
    settings: DopplerSettings and the provider check shared by the models.

See docs/retrievals.rst.
"""
from striker.retrieval.clouds import CloudState, RMClouds
from striker.retrieval.emission import Emission3D
from striker.retrieval.results import (Diagnostics, EmissionResult,
                                       TransmissionResult, depth_ppm)
from striker.retrieval.settings import DOPPLER_MODES, DopplerSettings
from striker.retrieval.state import (AtmosphereState, floor_columns,
                                     from_atmosphere, level_altitudes,
                                     native_altitudes, on_altitude_levels)
from striker.retrieval.transmission import Transmission3D

__all__ = [
    'AtmosphereState', 'CloudState', 'Diagnostics', 'DOPPLER_MODES',
    'DopplerSettings', 'Emission3D', 'EmissionResult', 'RMClouds',
    'Transmission3D', 'TransmissionResult', 'depth_ppm', 'floor_columns',
    'from_atmosphere', 'level_altitudes', 'native_altitudes',
    'on_altitude_levels'
]
