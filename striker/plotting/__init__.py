"""Quick-look plots of a gcm.Atmosphere.

Maps on a pressure surface, T-P profiles, abundance maps, limb velocities and
contribution functions, all in one shared matplotlib style.

Examples, the longitude convention and the style: docs/api/plotting.rst.
"""
from striker.plotting import contribution_plots
from striker.plotting import gcm_maps
from striker.plotting import limb_plots
from striker.plotting import style

map_at_pressure = gcm_maps.map_at_pressure
tp_profiles = gcm_maps.tp_profiles
field_on_pressure = gcm_maps.field_on_pressure
abundance_map = gcm_maps.abundance_map
limb_velocity = limb_plots.limb_velocity
limb_velocities = limb_plots.limb_velocities
contribution = contribution_plots.contribution

STYLE = style.STYLE
set_style = style.set_style
get_style = style.get_style
use_style = style.use_style
style_context = style.style_context

__all__ = [
    'map_at_pressure', 'tp_profiles', 'field_on_pressure', 'abundance_map',
    'limb_velocity', 'limb_velocities', 'contribution', 'STYLE', 'set_style',
    'get_style', 'use_style', 'style_context'
]
