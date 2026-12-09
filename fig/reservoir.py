"""An idealized reservoir with several components, for the call graph of a configured
system (and runnable as an ordinary simulation).

    mbw graph reservoir.py -o reservoir_step.svg      # the call graph of one time step
    python reservoir.py [--days 2]                    # run it

The reservoir: 10 km long, 2 km wide, 30 m deep at the dam and 5 m at the upstream end.
A river brings 40 m3/s at the upstream end; a spillway over the dam lets water out of the
model (a weir with a gate, crest 0.2 m above the initial level). Components, each used
when its package is installed:

- mbw-structures: the spillway (mbw_structures.weir.Weir)
- mbw-freshwater: seepage out through the bed where deeper than 20 m (mbw_freshwater.Seepage)
- mbw-water-age:  the age of the river water (mbw_water_age.WaterAge)
- mbw-fabm:       FABM's NPZD model, with light attenuation fed back on the heat budget
"""

import argparse
import datetime
import importlib.util
import os

import cftime
import numpy as np

import mbw
import mbw_airsea  # the air-sea component (fluxes from meteorology)


def have(module):
    return importlib.util.find_spec(module) is not None


def fabm_yaml():
    """FABM's NPZD test case, from mbw-fabm's FABM sources (or FABM_TESTCASES_DIR)."""
    root = os.environ.get("FABM_TESTCASES_DIR")
    if root is None and have("mbw_fabm"):
        import mbw_fabm

        src = os.path.dirname(mbw_fabm.__file__)
        for up in (os.path.join(src, "..", ".."), os.path.join(src, "..", "..", "..")):
            cand = os.path.join(up, "extern", "fabm", "testcases")
            if os.path.isdir(cand):
                root = cand
                break
    path = os.path.join(root, "fabm-gotm-npzd.yaml") if root else None
    return path if path and os.path.isfile(path) else None


def create_simulation():
    nx, ny, dx = 20, 4, 500.0
    x = np.linspace(0, nx * dx, nx + 1)
    y = np.linspace(0, ny * dx, ny + 1)
    xc = 0.5 * (x[1:] + x[:-1])
    H = np.broadcast_to(5.0 + 25.0 * xc / xc[-1], (ny, nx)).copy()
    domain = mbw.domain.create_cartesian(
        x, y, interfaces=True, H=H, central_lon=10.0, central_lat=55.0, f=1.2e-4,
        logger=mbw.parallel.get_logger(level="ERROR"),
    )
    domain.rivers.add_by_index("inflow", 0, ny // 2)

    components = []
    weir = None
    if have("mbw_structures.weir"):
        import mbw_structures.weir

        weir = mbw_structures.weir.Weir(
            domain, "spillway", a=(nx - 1, ny // 2), b=None, crest=0.2, width=20.0, gate=1.0,
            coordinate_type=mbw.rivers.CoordinateType.IJ,
        )
    if have("mbw_freshwater"):
        from mbw_freshwater import Seepage

        # the reservoir loses water through its bed where it is deeper than 20 m
        components.append(Seepage(rate=-2e-8, where=lambda x, y, H: H > 20.0))
    if have("mbw_water_age"):
        from mbw_water_age import WaterAge

        components.append(WaterAge(rivers=["inflow"], name="river_age"))
    yaml = fabm_yaml()
    if yaml:
        from mbw_fabm import FABM

        components.append(FABM(yaml, bioshade_feedback=True))

    sim = mbw.Simulation(
        domain,
        components=components,
        airsea=mbw_airsea.FluxesFromMeteo(),
        radiation=mbw.radiation.TwoBand(jerlov_type=mbw.Jerlov.Type_III),   # turbid water
        vertical_coordinates=mbw.vertical_coordinates.Sigma(15),
    )
    sim.salt.fill(0.1)
    sim.temp.fill(12.0)
    sim.rivers["inflow"].flow.set(40.0)
    sim.rivers["inflow"]["temp"].set(10.0)
    sim.rivers["inflow"]["salt"].set(0.1)
    for name, value in (("u10", 5.0), ("v10", 0.0), ("t2m", 15.0), ("d2m", 10.0), ("sp", 101325.0), ("tcc", 0.5)):
        getattr(sim.airsea, name).set(value)
    if weir is not None:
        weir.attach(sim)
    return sim


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=2.0)
    a = ap.parse_args()
    sim = create_simulation()
    print("components:", [c.name for c in sim.hooks.components])
    start = cftime.datetime(2000, 6, 1)
    sim.start(start, 10.0, 20, report=datetime.timedelta(hours=12))
    while sim.time < start + datetime.timedelta(days=a.days):
        sim.advance()
    sim.finish()
    print(f"done: {a.days} days, mean level {float(sim.T.z.values.mean()):.3f} m")


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: 2026 Bolding & Bruggeman ApS
# SPDX-License-Identifier: EUPL-1.2
