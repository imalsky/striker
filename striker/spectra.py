"""striker's spectra, collected in one place.

Typical use:

    from striker import gcm, opacity, spectra
    atm = gcm.read_rm('HAT-P-12b-1xsol-clear')
    opac = opacity.OpacityTable.load('opacity_lowres_R1000.npz')
    # spec.wavelength_um, spec.depth_ppm
    spec = spectra.transmission(atm, opac, r_star=4.88e8)
    # em.fp_fs_ppm
    em = spectra.emission(atm, opac, r_star=4.88e8, t_star=4650.)

Contents:

  transmission, TransmissionModel, transmission_contribution
      from rt/transmission.py
  emission, EmissionModel, phase_curve, emission_contribution
      from rt/emission.py
  load
      any saved result (results.py)
  convolve_to_resolution
      a Gaussian instrument profile (from utils/spectral.py)
"""
from striker import results
from striker.rt import emission as emission_lib
from striker.rt import transmission as transmission_lib
from striker.utils import spectral

# The entry points, collected from the modules that implement them.
transmission = transmission_lib.transmission
TransmissionModel = transmission_lib.TransmissionModel
LimbMap = transmission_lib.LimbMap
transmission_contribution = transmission_lib.transmission_contribution
emission = emission_lib.emission
EmissionModel = emission_lib.EmissionModel
phase_curve = emission_lib.phase_curve
emission_contribution = emission_lib.emission_contribution
load = results.load
convolve_to_resolution = spectral.convolve_to_resolution
Spectrum = results.Spectrum
EmissionSpectrum = results.EmissionSpectrum
PhaseCurve = results.PhaseCurve
Contribution = results.Contribution

__all__ = [
    'transmission', 'TransmissionModel', 'LimbMap', 'transmission_contribution',
    'emission', 'EmissionModel', 'phase_curve', 'emission_contribution', 'load',
    'convolve_to_resolution', 'Spectrum', 'EmissionSpectrum', 'PhaseCurve',
    'Contribution'
]
