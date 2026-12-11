striker
=======

Ray-striking radiative transfer for post-processing 3D GCMs. striker computes
transmission and emission spectra of exoplanet atmospheres that account for
the underlying 3D structure, including winds and rotation (Doppler shifts) and
clouds, with `JAX <https://docs.jax.dev>`_ on CPUs and GPUs. It began as a
port of the Kempton / Rauscher ray-strike C code, with a faster matrix
formulation of the transmission geometry.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart
   retrievals

.. toctree::
   :maxdepth: 1
   :caption: Tutorials

   tutorials/tutorial_transmission
   tutorials/tutorial_emission
   tutorials/tutorial_phase_curve
   tutorials/tutorial_clouds

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/index
   api/internals

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
