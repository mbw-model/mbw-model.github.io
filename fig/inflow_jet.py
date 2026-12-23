"""A cooling-water outlet with momentum (mbw-network): the same river four times.

A river (30 m3/s, 15 km, trapezoidal section) receives 15 m3/s of warm water through an
outlet of 3 m2 (5 m/s) at 7.5 km. The outlet's ``momentum`` block (``inflow_jet.yaml``) is
changed per case:

- ``active: false``: the outlet's water takes the river's velocity (no push, no braking);
- ``angle: 90``: across the river: no momentum along it, but its water must be accelerated
  to the river's velocity, which brakes the flow;
- ``angle: 30``: a jet pointing downstream pushes the river;
- ``angle: 150``: a jet pointing upstream holds it back.

    python inflow_jet.py inflow_jet.png

The figure shows the water level relative to the case without momentum, the depth-mean
velocity near the outlet, and the velocity and temperature in a long section for the
downstream jet.
"""

import datetime
import pathlib
import sys

import cftime
import matplotlib.pyplot as plt
import numpy as np

import mbw
from mbw_network.network import Network, momentum_settings
from mbw_network.twodv import NetworkSimulation

START = cftime.datetime(2000, 1, 1)
HOURS, DT = 3.0, 15.0
CASES = {                                   # label: the outlet's momentum block
    "no momentum": dict(active=False, angle=30.0, area=3.0),
    "across (90°)": dict(active=True, angle=90.0, area=3.0),
    "downstream jet (30°)": dict(active=True, angle=30.0, area=3.0),
    "upstream jet (150°)": dict(active=True, angle=150.0, area=3.0),
}


def run(momentum):
    net = Network.from_yaml(pathlib.Path(__file__).with_name("inflow_jet.yaml"))
    net.inflows["outlet"].momentum = momentum_settings("outlet", momentum)   # checked as in YAML
    sim = NetworkSimulation(net, walls=dict(manning=0.03), z0=0.003,
                            logger=mbw.parallel.get_logger(level="ERROR"), airsea=mbw.airsea.Fluxes(),
                            radiation=mbw.radiation.Radiation(),
                            vertical_coordinates=mbw.vertical_coordinates.Sigma(10))
    sim.salt.fill(0.0)
    sim.temp.fill(12.0)
    sim.start(START, DT, 1, report=datetime.timedelta(days=100))
    while sim.time < START + datetime.timedelta(hours=HOURS):
        sim.advance()
    br = sim.branches["river"]
    c = br.cells
    out = dict(x=br.x / 1000.0, eta=sim.T.z.values[0, c].copy(),
               xf=0.5 * (br.x[1:] + br.x[:-1]) / 1000.0,
               zf=sim.T.zf.values[:, 0, c].copy(), temp=sim.temp.values[:, 0, c].copy(),
               u=sim.momentum.uk.values[:, 0, br.faces].copy())
    sim.finish()
    return out


def main(path="inflow_jet.png"):
    res = {label: run(m) for label, m in CASES.items()}
    ref = res["no momentum"]
    fig = plt.figure(figsize=(11, 8.5), layout="constrained")
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.3])
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))
    for label, r in res.items():
        ax1.plot(r["x"], 1000.0 * (r["eta"] - ref["eta"]), label=label)
        ax2.plot(r["xf"], r["u"][-1], label=label)
    for ax in (ax1, ax2):
        ax.axvline(7.5, color="0.6", lw=0.8, ls=":")
        ax.grid(alpha=0.3)
    ax1.set_ylabel("level − no momentum (mm)")
    ax1.set_xlabel("distance along the river (km)")
    ax1.legend(ncols=2, fontsize=9, loc="upper right")
    ax1.set_title(f"A cooling-water outlet (15 m³/s at 5 m/s) into a river (30 m³/s), after {HOURS:g} h")
    ax2.set_xlim(6.0, 10.0)
    ax2.set_ylabel("surface velocity (m/s)")
    r = res["downstream jet (30°)"]
    sel = (r["x"] >= 6.0) & (r["x"] <= 10.0)
    x = r["x"][sel]
    zf = r["zf"][:, sel]
    zc = 0.5 * (zf[1:] + zf[:-1])
    uc = np.zeros_like(r["temp"])                    # at the cells, then at the interfaces
    uc[:, 1:-1] = 0.5 * (r["u"][:, 1:] + r["u"][:, :-1])
    uc = uc[:, sel]
    ui = np.concatenate([uc[:1], 0.5 * (uc[1:] + uc[:-1]), uc[-1:]])
    pm = ax3.pcolormesh(np.broadcast_to(x, zf.shape), zf, ui, shading="gouraud", cmap="viridis")
    ax3.fill_between(x, zf[0], zf[0].min() - 0.3, color="0.75")             # the bed
    fig.colorbar(pm, ax=ax3, label="velocity (m/s)")
    cs = ax3.contour(np.broadcast_to(x, zc.shape), zc, r["temp"][:, sel], levels=[12.5, 14.0, 15.5],
                     colors="w", linewidths=0.8)
    ax3.clabel(cs, fmt="%g °C", fontsize=8)
    ax3.set_xlabel("distance along the river (km)")
    ax3.set_ylabel("z (m)")
    ax3.set_title("downstream jet (30°): velocity and temperature (white, °C)")
    ax3.set_xlim(6.0, 10.0)
    for label, r in res.items():
        i = np.searchsorted(r["x"], 6.0)
        print(f"{label:22s} level at 6 km: {1000.0 * (r['eta'][i] - ref['eta'][i]):+7.2f} mm")
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main(*sys.argv[1:])

# SPDX-FileCopyrightText: 2026 Bolding & Bruggeman ApS
# SPDX-License-Identifier: EUPL-1.2
