striker.plotting
================

.. automodule:: striker.plotting
   :no-members:

The ``Atmosphere`` these functions take is the dataclass that
``spectra.transmission`` takes. Typical use::

    from striker import plotting
    # T and winds on the 1 mbar surface, limbs marked.
    plotting.map_at_pressure(atm, 1e-3)
    # Equatorial T-P profiles at the limbs, substellar and antistellar points.
    plotting.tp_profiles(atm)
    # log10 H2O mixing ratio on the 10 mbar surface, from a chemistry table.
    plotting.abundance_map(atm, 'chem.dat', 'H2O', pressure_bar=1e-2)
    # Radial velocity around the limb in transit (winds + rotation).
    plotting.limb_velocity(atm, phase=0)
    # A spectra.Contribution (leave-one-out contribution function).
    plotting.contribution(c)

Longitudes follow the GCM: the substellar point at 0, the east (evening) limb
at 90 - phase, and the west (morning) limb at 270 - phase, as in
``spectra.transmission``.

Style
-----

All these plots share one matplotlib style file,
``striker/plotting/striker.mplstyle`` (its path is ``plotting.STYLE``). Edit
that file to change how every striker figure looks. It starts with notes.
Its settings are grouped by section, and most are commented-out examples.
Each function that draws a figure does so inside the style, for the duration
of the call only. So the plots are styled even if you never ask for it, and
your global matplotlib settings are left unchanged. (``field_on_pressure``
and ``limb_velocities`` return arrays and draw nothing.) To use the style for
your own figures as well::

    plotting.use_style()           # for the rest of the session
    with plotting.style_context():  # or just for this block
        fig, ax = plt.subplots()

To use another style (a .mplstyle path or a matplotlib style name), call
``plotting.set_style(path_or_name)``, or set the environment variable
``STRIKER_MPLSTYLE`` before plotting. ``plotting.set_style(None)`` goes back to
the default. Settings read when a figure is saved (``savefig.*``) apply to
saves made after ``use_style()`` or inside ``style_context()``.

Functions
---------

.. autofunction:: striker.plotting.map_at_pressure
.. autofunction:: striker.plotting.tp_profiles
.. autofunction:: striker.plotting.field_on_pressure
.. autofunction:: striker.plotting.abundance_map
.. autofunction:: striker.plotting.limb_velocity
.. autofunction:: striker.plotting.limb_velocities
.. autofunction:: striker.plotting.contribution

Style functions
---------------

.. autofunction:: striker.plotting.set_style
.. autofunction:: striker.plotting.get_style
.. autofunction:: striker.plotting.use_style
.. autofunction:: striker.plotting.style_context
