"""Physical constants, in SI units.

k_B, c and h are exact (2019 SI); the others are CODATA 2018 values.

They are NumPy float64 scalars, not Python floats, on purpose: JAX promotes a
float32 array combined with a float64 scalar to float64, but keeps float32 for
a Python float. The emission code relies on that promotion, e.g. the Planck
function's nu**3 (~3e43 at 1 um) overflows float32.
"""
import numpy as np

K_B = np.float64(1.380649e-23)  # Boltzmann constant [J / K]
C = np.float64(299792458.0)  # speed of light [m / s]
H = np.float64(6.62607015e-34)  # Planck constant [J s]
AMU = np.float64(1.66053906660e-27)  # atomic mass unit [kg]
G = np.float64(6.67430e-11)  # gravitational constant [m^3 / (kg s^2)]
R_GAS = np.float64(8.314462618)  # molar gas constant [J / (mol K)]
# Python floats, unlike the scalars above: they leave float32 arrays float32.
C_M_S = float(C)  # speed of light [m / s]
LN10 = float(np.log(10.0))  # ln 10: log10 -> ln

# Unit conversions and numerical floors (not physical constants).
PA_PER_BAR = np.float64(1e5)  # pascals per bar
# Floor before log10 of an opacity / abundance (log10 -> -300, not -inf).
TINY = 1e-300
LOG10_TINY = -300.0
# Largest log10 of an opacity [1/m] a table may hold. A cross section of
# 1e-10 m^2 (a 10 um grain) at 1e12 Pa and 300 K is 1e26 / m; 1e100 / m is
# beyond any gas, so a larger value is a slip (kappa given as log10 kappa
# twice, or in other units).
LOG10_KAPPA_MAX = 100.0
