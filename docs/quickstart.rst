Quickstart
==========

The example reads the tutorial data (see :doc:`installation`).

.. code-block:: python

   from striker import gcm, opacity, spectra

   atm = gcm.read_rm('tutorials/tutorial_data/HAT-P-12b-1xsol-clear')   # or gcm.read_tp_table(...)
   opac = opacity.OpacityTable.load('tutorials/tutorial_data/opacity_lowres_R1000.npz')

   spec = spectra.transmission(atm, opac, r_star=4.88e8)          # spec.wavelength_um, spec.depth_ppm
   em = spectra.emission(atm, opac, r_star=4.88e8, t_star=4650.)  # em.fp_fs_ppm (phase 180: dayside)

The entry points are in :mod:`striker.spectra`: ``transmission``,
``TransmissionModel`` (build once, call many times), ``emission``,
``EmissionModel`` (the same for emission), ``phase_curve``,
``transmission_contribution``, ``emission_contribution`` and ``load``.
Atmospheres come from :mod:`striker.atmosphere.gcm`, opacities from
:mod:`striker.opacity`, clouds from :mod:`striker.atmosphere.clouds` and
:mod:`striker.atmosphere.rm_clouds`, and quick-look plots from
:mod:`striker.plotting`. An atmosphere is cloud-free unless you ask for clouds
(``gcm.read_rm(..., clouds=True)``, or ``clouds=`` in the spectra functions).

Transmission backends
---------------------

Both backends trace the same rays through the 3D atmosphere (the C code's
``RAYSTRIKE == 1`` geometry):

* ``backend='fast'`` (default) lays out each ray crossing's surrounding cells
  and weights once per grid and phase. By default (``kappa_blend='state'``)
  each crossing blends those cells' T and ln P and looks the gas opacity up
  there, as the C code's ray strike does; ``kappa_blend='log'`` or
  ``'linear'`` look it up once per cell and blend the opacity instead. The
  optical depth is summed crossing by crossing. It handles many phases in
  one call, Doppler shifts, clouds, and leave-one-out contribution functions.
  It follows each ray's latitude as it drifts toward the equator away from its
  tangent point (``latitude_drift=True``, default).
* ``backend='raystrike'`` interpolates T and P and looks the opacity up at
  every ray crossing. It is the C-code-faithful backend: like the C code,
  each ray reads its tangent latitude row along its whole path.

The fast backend converges to a brute-force ray tracer as the grid is
refined. Reading only the tangent row leaves a systematic error of ~1-2% of
a scale height. With ``latitude_drift=False`` and ``convention='c'``, the two
backends trace the same rays and agree closely. README.md gives the measured
differences, and :doc:`method_transmission` the validation.

Limitations: no limb darkening, and Doppler shifts are the planet's winds
and rotation only (apply the orbital and systemic velocities yourself).
The depths are for the planet fully on the stellar disc; for ingress and
egress, ``TransmissionModel.limb_map`` gives each ray's transmittance and
position on the sky.

Conventions
-----------

* Longitude 0 is the substellar point; the east (evening) limb is at
  ``90 - phase`` and the west (morning) limb at ``270 - phase``.
* A ``TransmissionModel`` is tied to one grid (latitudes, longitudes and
  altitude levels).

See the tutorials for worked examples.
