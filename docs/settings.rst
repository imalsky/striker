Settings and environment
========================

This page lists what striker changes in JAX at import, the environment
variables it reads, how it logs, and its memory budgets and caches.

Importing striker sets global JAX options
-----------------------------------------

Importing striker turns on 64-bit floats (``jax_enable_x64``) for the whole
process, because the opacity tables span ~30 decades. Float64 mode is turned
on even if ``JAX_ENABLE_X64=0`` is set.

Importing striker also turns on JAX's on-disk compilation cache, in
``~/.cache/striker_jax``. The cache is capped at 2 GB, and holds only
programs that take over 0.1 s to compile. It also applies to other JAX code in
the same process. If striker cannot create the cache directory, it runs
without the cache.

striker leaves alone a cache directory you have already set for JAX. When it
turns the cache on, it also leaves alone a cache size or minimum compile time
you have set. It can only tell from the value: a minimum compile time set to
exactly JAX's default, 1.0 s, is still changed to 0.1 s. Set it after
importing striker to keep it. ``striker.enable_compilation_cache(cache_dir)``
turns the cache on later, in ``cache_dir`` (default
``~/.cache/striker_jax``).

Environment variables
---------------------

``STRIKER_COMPILATION_CACHE``
   ``0``, ``false``, ``off``, ``no``, ``none``, ``disable``, ``disabled`` or
   empty turns the compilation cache off (any case).
``STRIKER_COMPILATION_CACHE_DIR``
   The directory of the compilation cache that striker turns on at import
   (default ``~/.cache/striker_jax``). ``enable_compilation_cache`` does not
   read it.
``STRIKER_FFI_CACHE_DIR``
   The cache of the compiled FFI launcher (default
   ``~/.cache/striker_ffi``; see :doc:`gpu`).
``STRIKER_CLOUD_DATA``
   The directory of the Mie tables that ``read_rm`` reads for condensate
   clouds, when ``cloud_data_dir`` is not given. Without either, it is
   ``cloud_scattering_data`` beside the run directory. ``read_rm`` reads
   the directory only when ``clouds`` is not ``False`` and the run has clouds.
``STRIKER_MPLSTYLE``
   A matplotlib style, as a path or a style name, for striker's plots. A style
   given to ``plotting.set_style`` comes first; the default is the shipped
   ``striker/plotting/striker.mplstyle``.
``JAX_PLATFORMS``
   JAX's own. On Apple silicon, run with ``JAX_PLATFORMS=cpu``: JAX's Metal
   backend has no float64, which the opacity tables need.

Logging
-------

striker reports through Python's standard ``logging`` module, on the logger
named ``'striker'``. Each module logs on a child of it, for example
``'striker.rt.emission'``. Out of the box the messages go to stderr as::

    [striker] transmission (fast backend): ... wavelengths x 1 phase(s), ...
    [striker] warning: atmosphere outside the opacity table (...)

At the default level, warnings show. The informational messages show when the
function that writes them is called with ``verbose=True``, the default where
there is a ``verbose`` argument. Progress bars (tqdm) are not log messages;
``verbose=False`` turns them off.

To change how much is shown::

    import striker
    striker.set_log_level('WARNING')       # warnings and errors only
    with striker.log.at_level('ERROR'):    # silence warnings for a while
        ...

You can also configure logging as for any library, for example
``logging.getLogger('striker').setLevel(...)``.

``at_level`` and ``quiet`` act only on the code running inside the ``with``
block: on the current thread, or the current asyncio task (they are kept in
``contextvars``). Other threads, and tasks that did not start inside the
block, keep the level set with ``set_level``. Nothing is left changed when
the block ends, in whatever order blocks on different threads end. A thread
started inside the block does not inherit it. ``set_level`` is global.

With an application's own logging setup:

- The default stderr handler stays quiet when the root logger has handlers
  (``logging.basicConfig``, pytest, ...) and ``'striker'`` propagates to it,
  or when another handler is attached to ``'striker'``. Each message is then
  shown once, through those handlers.
- Until ``set_level`` (or logging's own ``setLevel``) is called, striker's
  level follows a configured root logger: ``logging.basicConfig(level='WARNING')``
  hides striker's INFO lines too. striker's default level is INFO - 1, which
  logging shows as ``'Level 19'``. It means "INFO, unless the application's
  root logger says otherwise".
- ``logging.config.dictConfig`` disables by default
  (``disable_existing_loggers=True``) every existing logger it does not name.
  After ``import striker`` that is ``'striker'`` and some of its children, but
  not others. Name ``'striker'`` in the config, or pass
  ``disable_existing_loggers=False``, to keep its messages.

Warnings that would repeat on every call are shown once per message per
session (``warn_once``). Examples are the atmosphere outside the opacity
table, the substellar-point check, and cloud tables that do not cover the
wavelengths. ``striker.log.reset_once()`` shows them again. A warning hidden
by the level (or ``at_level``, or ``quiet``) is not used up. One hidden only
by a handler's own level is used up, because the logger cannot know.

Errors are raised as exceptions, not logged.

Memory budgets and caches
-------------------------

``max_memory_gb``
   Both transmission backends keep to it (default 2 GB). In the fast backend
   it covers the ray crossings' layout and one wavelength batch. In
   ``emission()`` it is the budget of each group of phases' transmission
   model and of the limb kernel (default ``LIMB_MEMORY_GB``, 2 GB). On a GPU it
   also sizes ``wavelength_batch``, using 8 GB when it is not given. The
   ``'tau=2/3'`` radii from the limb kernels' walk keep one phase's optical
   depths, 4 bytes per limb ray and wavelength (0.73 GB for 48 latitudes, 60
   levels and 31,783 wavelengths): where that does not fit the budget beside
   the layout and the table, the XLA pass gives the radii, with a warning.
``striker.rt.emission.MODEL_CACHE_SIZE``
   ``emission()`` keeps its internal transmission models between calls with
   the same grid, opacity, phases and options: their construction, crossing
   layouts and compiled kernels. It keeps the models of the last
   ``MODEL_CACHE_SIZE`` calls (default 1); 0 turns the cache off.
``striker.rt.emission.MODEL_CACHE_MAX_GB``
   The cached models are kept within this (default 1 GB) and the call's
   ``max_memory_gb``, as estimated. A call's first model is always kept.
   ``clear_model_cache()`` drops the models, the device copies of the
   opacity table, the table fingerprint memo, the last grid's geometry,
   the last star flux, the last winds' line-of-sight speeds, the cloud
   tables, and the memos of the visible disc and of the
   scalars read from device arrays (the longest path, the fastest wind).
``striker.rt.emission.RADII_STATE_BLEND``
   The gas blend of emission's ``'tau=2/3'`` radii
   (``emitting_radius='tau=2/3'``, and the radius the reflected light is
   spread over with ``'limb'``). False (default): under the transmission
   default ``kappa_blend='state'`` the radii blend ln kappa between cells
   (``'log'``), as the limb sums and ``retrieval.Emission3D`` do, so the
   radius is where the limb rays' own optical depth reaches 2/3. True: the
   radii keep ``'state'``. On the HAT-P-32b case the two radii differ by up
   to 1e-4 (17 km) and Fp/Fs with starlight by up to 2e-6. It is read at
   each call; ``meta`` names the blend used (``kappa_blend``,
   ``radii_kappa_blend``).
``striker.retrieval.emission.WORKING_MEMORY_GB``
   The working-memory budget of an ``Emission3D`` call (default 2 GB). By
   default one wavelength chunk may use a quarter of it
   (``CHUNK_MEMORY_FRACTION``).
