"""Rivers into a 3D bay: a 2DV network (mbw-network) inside a 3D MBW simulation
(mbw_network.coupling.NetworkCoupling).

- The bay (3D): 30 km × 30 km in 1 km cells, 10 m deep at the coast (x = 0) to 30 m at the
  open boundary in the east, 15 sigma layers, Coriolis of 55° N. The open boundary has a tide
  of 1 m amplitude (M2), salinity 30 g/kg and 10 °C.
- The network (coupled_bay.yaml): the Y network of examples/y_network (river A, 150 m3/s,
  and river B, 50 m3/s, meet at J; the estuary M) and river C (80 m3/s). Estuaries M and C
  each end in a ``coupled`` node, joined to one 3D cell at the coast.

At the start of every 3D macro step (300 s), the coupled nodes take the bay's level and its
salinity and temperature profiles at their cells. The network then runs five steps of 60 s;
what passed its mouths enters the bay's cells, layer by layer: river water at the surface,
and on the flood the bay's salt water into the estuaries along the bed. Water and tracers are
exactly conservative across the coupling. Both models have their own GOTM turbulence (GOTM
pre-v8 7ad9a322: several turbulence models in one process).

The animation shows the bay's surface salinity and currents with the rivers drawn on the map
(coloured by their surface salinity), sections along the estuaries M and C and across the bay
from M's mouth, and the tide with the discharges through the two mouths.

    python coupled_bay.py coupled_bay.mp4      # or .gif
    python coupled_bay.py still.png 72   # one frame of it, at 72 h
"""

import datetime
import pathlib
import sys

import cftime
import numpy as np

import mbw
from mbw_network.coupling import NetworkCoupling
from mbw_network.network import Network

START = cftime.datetime(2000, 1, 1)
M2 = 12.42 * 3600.0
DAYS = 3.0
DT, SPLIT, DT_NET = 15.0, 20, 60.0            # 3D micro step, its macro step (300 s), the network's
EVERY = 2                                      # a frame every 2 macro steps (10 minutes)
NX = NY = 30                                   # the bay's cells (1 km)
J_ROW = 20                                     # the bay's row through M's mouth


def tide(time):
    return 1.0 * np.sin(2.0 * np.pi * (time - START).total_seconds() / M2)


def build():
    logger = mbw.parallel.get_logger(level="ERROR")
    x = np.linspace(0.0, NX * 1e3, NX + 1)
    y = np.linspace(0.0, NY * 1e3, NY + 1)
    xc = 0.5 * (x[1:] + x[:-1])
    H = np.broadcast_to(10.0 + 20.0 * xc / xc[-1], (NY, NX))
    f = 2.0 * 7.292e-5 * np.sin(np.deg2rad(55.0))
    domain = mbw.domain.create_cartesian(x, y, interfaces=True, H=H, f=f, z0=0.002, logger=logger)
    domain.open_boundaries.add_right_boundary("sea", NX - 1, 0, NY, type_2d=mbw.FLATHER_ELEV, type_3d=mbw.SPONGE)

    net = Network.from_yaml(pathlib.Path(__file__).with_name("coupled_bay.yaml"))
    coupling = NetworkCoupling(net, timestep=DT_NET, layers=15, walls={"manning": 0.025},
                               initial={"salt": 0.0, "temp": 10.0})
    sim = mbw.Simulation(domain, components=[coupling], airsea=mbw.airsea.Fluxes(),
                         radiation=mbw.radiation.Radiation(),
                         vertical_coordinates=mbw.vertical_coordinates.Sigma(15), logger=logger)
    sim.salt.fill(30.0)
    sim.temp.fill(10.0)
    sim.salt.open_boundaries.values.set(30.0)
    sim.temp.open_boundaries.values.set(10.0)
    sim.open_boundaries.z.set(0.0)
    sim.open_boundaries.u.set(0.0)
    sim.open_boundaries.v.set(0.0)
    return net, coupling, sim


def run():
    net, coupling, sim = build()
    sim.start(START, DT, SPLIT, report=datetime.timedelta(days=10), report_totals=datetime.timedelta(days=100))
    nw = coupling.network
    frames = []

    def grab():
        f = dict(t=(sim.time - START).total_seconds(), tide=tide(sim.time),
                 s3=sim.salt.values[-1].copy(), u3=sim.momentum.uk.values[-1].copy(), v3=sim.momentum.vk.values[-1].copy(),
                 zf3=sim.T.zf.values[:, J_ROW, :].copy(), sec3=sim.salt.values[:, J_ROW, :].copy())
        for name, br in nw.branches.items():
            f[name] = dict(zf=nw.T.zf.values[:, 0, br.cells].copy(), s=nw.salt.values[:, 0, br.cells].copy(),
                           Q=nw.Qface.values[0, br.faces].copy())
        frames.append(f)

    grab()
    n = 0
    while sim.time < START + datetime.timedelta(days=DAYS):
        sim.open_boundaries.z.all_values[...] = tide(sim.time)
        sim.advance()
        n += 1
        if n % (EVERY * SPLIT) == 0:
            grab()
    for m in ("M", "C"):
        Q = np.array([f[m]["Q"][-1] for f in frames if f["t"] >= min(86400.0, frames[-1]["t"] / 2)])
        print(f"discharge through the mouth of {m}: {Q.min():7.1f} to {Q.max():7.1f} m3/s")
    print(f"into the bay: {coupling.to_3d['volume']:.4g} m3 of water, {coupling.to_3d['salt']:.4g} g/kg m3 of salt")
    sim.finish()
    return net, coupling, sim, frames


def corner(zf):
    """Corner levels (nz + 1, n + 1) of the cells of a section, from the cells' interfaces."""
    Z = np.empty((zf.shape[0], zf.shape[1] + 1))
    Z[:, 1:-1] = 0.5 * (zf[:, 1:] + zf[:, :-1])
    Z[:, 0], Z[:, -1] = zf[:, 0], zf[:, -1]
    return Z


def animate(path, hours=72.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection

    net, coupling, sim, frames = run()
    nw = coupling.network
    fig = plt.figure(figsize=(17, 8.5))
    axp = fig.add_axes([0.04, 0.36, 0.44, 0.58])
    axs = {"M": fig.add_axes([0.55, 0.72, 0.38, 0.20]), "C": fig.add_axes([0.55, 0.42, 0.38, 0.20]),
           "bay": fig.add_axes([0.55, 0.10, 0.38, 0.22])}
    axt = fig.add_axes([0.06, 0.07, 0.40, 0.20])
    cmap, norm = plt.get_cmap("viridis"), plt.Normalize(0.0, 30.0)

    # the map: the bay's surface salinity and currents, the rivers on land
    xf = np.linspace(0.0, NX, NX + 1)
    yf = np.linspace(0.0, NY, NY + 1)
    bay = axp.pcolormesh(xf, yf, frames[0]["s3"], cmap=cmap, norm=norm, shading="flat")
    xc, yc = 0.5 * (xf[1:] + xf[:-1]), 0.5 * (yf[1:] + yf[:-1])
    sl = (slice(None, None, 2), slice(None, None, 2))
    Xq, Yq = np.meshgrid(xc, yc)
    q3 = axp.quiver(Xq[sl], Yq[sl], frames[0]["u3"][sl], frames[0]["v3"][sl], scale=4.0, width=0.0025, color="w")
    axp.quiverkey(q3, 0.66, 0.03, 0.2, "0.2 m/s", labelpos="E", fontproperties={"size": 8})
    segs, lcs = {}, {}
    for name, b in net.branches.items():
        s, e = net.nodes[b.start], net.nodes[b.end]
        p0, p1 = np.array([s.x, s.y]), np.array([e.x, e.y])
        pts = p0 + np.outer(b.faces / b.faces[-1], p1 - p0)
        segs[name] = np.stack([pts[:-1], pts[1:]], axis=1) / 1e3
        lcs[name] = LineCollection(segs[name], cmap=cmap, norm=norm, linewidths=2.0 + b.section.B[:, 0] / 12.0,
                                   capstyle="round")
        axp.add_collection(lcs[name])
        mid = segs[name][len(segs[name]) // 2].mean(axis=0)
        axp.annotate(name, mid, xytext=(6, 6), textcoords="offset points", fontsize=11, weight="bold")
    for node in net.nodes.values():
        axp.plot(node.x / 1e3, node.y / 1e3, "s" if node.coupled else "o", color="tab:red" if node.coupled else "k", ms=5)
        if not node.coupled:
            axp.annotate(node.name, (node.x / 1e3, node.y / 1e3), xytext=(-4, -14), textcoords="offset points", fontsize=9)
    axp.axvline(0.0, color="0.3", lw=1.0)
    axp.axhline(J_ROW + 0.5, xmin=0.0, color="w", lw=0.6, ls=":")
    axp.text(-46, 33, "land: the 2DV network", fontsize=9, color="0.3")
    axp.text(31.5, 15, "open boundary: tide", rotation=90, va="center", fontsize=9, color="0.3")
    axp.set_xlim(-48, 33)
    axp.set_ylim(-4, 35)
    axp.set_aspect("equal")
    axp.set_xlabel("x (km)")
    axp.set_ylabel("y (km)")
    title = axp.set_title("")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([0.95, 0.10, 0.008, 0.82]))
    cb.set_label("salinity (g/kg)")

    # sections: the estuaries M and C (2DV), the bay along M's row (3D)
    meshes = {}
    for name in ("M", "C"):
        xb = net.branches[name].faces / 1e3
        f0 = frames[0][name]
        X = np.broadcast_to(xb, (f0["zf"].shape[0], xb.size))
        meshes[name] = axs[name].pcolormesh(X, corner(f0["zf"]), f0["s"], cmap=cmap, norm=norm, shading="flat")
        axs[name].set_xlim(xb[0], xb[-1])
        axs[name].set_ylim(net.branches[name].section.bed.min() - 0.5, 1.5)
        axs[name].set_ylabel("z (m)")
        axs[name].set_title(f"estuary {name} (2DV) to its mouth", fontsize=10)
    axs["C"].set_xlabel("distance along the branch (km)")
    X3 = np.broadcast_to(xf, (frames[0]["zf3"].shape[0], xf.size))
    meshes["bay"] = axs["bay"].pcolormesh(X3, corner(frames[0]["zf3"]), frames[0]["sec3"], cmap=cmap, norm=norm,
                                          shading="flat")
    axs["bay"].set_xlim(0, 15)
    axs["bay"].set_ylim(-17, 1.5)
    axs["bay"].set_xlabel("x (km)")
    axs["bay"].set_ylabel("z (m)")
    axs["bay"].set_title(f"bay (3D) from M's mouth to the east, y = {J_ROW + 0.5:g} km", fontsize=10)

    # the tide and the discharges through the mouths
    t = np.array([fr["t"] for fr in frames]) / 3600.0
    axt.plot(t, [fr["tide"] for fr in frames], color="0.5", lw=1.2, label="tide at the open boundary")
    axt.set_ylabel("level (m)")
    axt.set_xlabel("time (h)")
    axq = axt.twinx()
    for name, colour in (("M", "C0"), ("C", "C1")):
        axq.plot(t, [fr[name]["Q"][-1] for fr in frames], color=colour, lw=1.2, label=f"Q into the bay from {name}")
    axq.set_ylabel("discharge (m3/s)")
    cursor = axt.axvline(0.0, color="k", lw=0.8)
    lines = axt.get_legend_handles_labels()[0] + axq.get_legend_handles_labels()[0]
    axt.legend(lines, [h.get_label() for h in lines], loc="upper right", fontsize=8, frameon=False, ncol=3)

    def update(i):
        fr = frames[i]
        bay.set_array(fr["s3"].ravel())
        q3.set_UVC(fr["u3"][sl], fr["v3"][sl])
        for name in net.branches:
            lcs[name].set_array(fr[name]["s"][-1])
        for name in ("M", "C"):
            meshes[name].set_array(fr[name]["s"].ravel())
            meshes[name]._coordinates[..., 1] = corner(fr[name]["zf"])
        meshes["bay"].set_array(fr["sec3"].ravel())
        meshes["bay"]._coordinates[..., 1] = corner(fr["zf3"])
        cursor.set_xdata([t[i], t[i]])
        title.set_text(f"rivers (2DV, mbw-network) into a bay (3D MBW): surface salinity   t = {fr['t'] / 3600:5.1f} h")
        return []

    if pathlib.Path(path).suffix == ".png":           # a still: the frame nearest to <hours>
        update(int(np.argmin(np.abs(t - hours))))
        fig.savefig(path, dpi=1440 / 17)
        print(f"written {path}")
        return
    anim = FuncAnimation(fig, update, frames=len(frames), interval=60, blit=False)
    anim.save(path, dpi=100, fps=15)
    print(f"written {path} ({len(frames)} frames)")


if __name__ == "__main__":
    animate(sys.argv[1] if len(sys.argv) > 1 else "coupled_bay.mp4", *map(float, sys.argv[2:3]))

# SPDX-FileCopyrightText: 2026 Bolding & Bruggeman ApS
# SPDX-License-Identifier: EUPL-1.2
