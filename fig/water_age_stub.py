"""A component, stubbed: the shape of mbw-water-age without its science.

Copy this file to start a component of your own. It shows what every component has: a
class that derives from mbw.Component, its class attributes, a constructor whose
arguments can be read from the component's YAML file, and the hooks it implements, each
marked with the versions of that hook it works with (@mbw.hook). The full component is
in the repository mbw-water-age (src/mbw_water_age/__init__.py).

To make MBW find it by name, the package registers it in its pyproject.toml:

    [project.entry-points."mbw.components"]
    water_age = "mbw_water_age:WaterAge"

and a setup then uses it as components=[("water_age", "water_age.yaml")] or
components=[WaterAge(...)].
"""

from typing import Iterable, Optional

import mbw

__all__ = ["WaterAge"]


class WaterAge(mbw.Component):
    # --- what the component says about itself (see the Components page) ---------------
    name = "water_age"             # name in setups, for lookup (sim["water_age"]) and in logs
    provides = ("diagnostics",)    # the roles it fills (non-exclusive here)
    origin = "where the code comes from, in words (shown by mbw components -v)"
    # after = ("fabm",)            # components whose hooks must run before this one's
    # yaml_paths = ("file",)       # constructor arguments that are paths (relative to the YAML file)

    def __init__(
        self,
        rivers: Optional[Iterable[str]] = None,
        open_boundaries: bool = False,
        name: Optional[str] = None,
        min_fraction: float = 0.01,
    ):
        """The constructor's arguments are the keys of the component's YAML file
        (water_age.yaml), so keep them to values YAML can write: numbers, strings,
        booleans, lists and mappings. Store them; do not touch the simulation here, as
        it does not exist yet.

        Args:
            rivers: names of the rivers whose water is followed
            open_boundaries: follow the water that comes in through the open boundaries
            name: name of the component and of its output fields
            min_fraction: the age is only given where the source water's fraction
                exceeds this
        """
        self.rivers = list(rivers or [])
        self.open_boundaries = open_boundaries
        if name:
            self.name = name
        self.min_fraction = min_fraction

    # --- set-up ----------------------------------------------------------------------

    @mbw.hook(1)
    def configure(self, sim):
        """Called once in mbw.Simulation(...), after the grids, tracers, momentum and
        turbulence exist. Add the tracers and fields the component needs and set their
        initial values and their values in rivers and at the open boundaries, e.g.

            self.age = sim.tracers.add(name=self.name, units="s", long_name="water age")
            self.age.fill(0.0)
        """
        ...

    # --- time loop -------------------------------------------------------------------

    @mbw.hook(1)
    def before_transport(self, sim, timestep):
        """Called every 3D (macro) time step, before the tracers change by fresh water,
        transport and mixing: apply the source terms over ``timestep`` seconds, e.g.

            self.age.all_values += timestep
        """
        ...

    @mbw.hook(1)
    def after_state_update(self, sim, macro):
        """Called every time step once the state is updated, before inputs and
        diagnostics. ``macro`` is true when the step completes a 3D time step; most
        components act only then. Compute what is derived from the new state, e.g. the
        mean age from the two tracers."""
        if not macro:
            return
        ...

    # --- the component's own methods: not hooks, so not marked -----------------------

    def mean_age(self, sim) -> float:
        """Anything else the component offers its users, e.g. a domain mean."""
        ...

# SPDX-FileCopyrightText: 2026 Bolding & Bruggeman ApS
# SPDX-License-Identifier: EUPL-1.2
