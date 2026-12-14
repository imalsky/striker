"""Opacity tables: building, saving, loading and looking up.

Example::

    from striker import opacity
    table = opacity.OpacityTable.load('table.h5', wl_range_um=(2.3, 2.32))

Modules:

- table: OpacityTable (from_dat, from_pca, from_prt, save / load, subset)
  and prt_to_file.
- lookup: interpolating log10 kappa at (T, P, wavelength).
- chimera: CHIMERA cross-section, CIA and chemistry readers; abundance_at.
- prt: readers for petitRADTRANS (pRT 3) line-by-line and CIA files.
- providers: PCAOpacity and GridOpacity, opacity providers for retrievals.
"""
from striker.opacity import table

OpacityTable = table.OpacityTable
prt_to_file = table.prt_to_file
