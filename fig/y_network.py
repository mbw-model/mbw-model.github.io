"""Animation of a Y network (mbw_network.NetworkSimulation): two rivers meet at a junction
and flow to a tidal sea.

- river A (long and deep: 34 km, 70 m wide, 6.5 → 7.5 m deep, 150 m3/s, fresh, 15 °C) and
  river B (short and shallow: 8.5 km, 30 m wide, 2 → 3.5 m deep, 50 m3/s, fresh, 5 °C) meet
  at J;
- M (150 m wide, 8 → 10 m deep) runs from J to the sea, whose level is a tide of 1 m
  amplitude (M2) and whose salinity is 30 g/kg.

Two passive tracers mark the rivers' water: ``dye_a`` is 1 in the water of river A, ``dye_b`` in
that of river B (both 0 at the sea). Every water parcel is a mixture of A, B and sea water, so
dye_a + dye_b + S/30 = 1. The network's mixing (junctions, boundaries) is linear: with
upstream advection the sum stays 1 to 1e-14 (the dyes get the salt's molecular diffusivity
for this). MBW's default superbee limiter acts on each tracer separately, which makes the sum
deviate by a few per cent in the sharpest fronts.

The animation shows the network in plan view, its branches coloured by the surface salinity,
the eddy viscosity in the rivers and the salinity in the estuary, in sections along the
branches with the along-branch velocity, the two dyes in
branch M, and the three fractions along M's surface and bottom.

    python y_network.py y_network.mp4      # or .gif
    python y_network.py still.png 55   # one frame of it, at 55 h
"""

import datetime
import pathlib
import sys

import cftime
import numpy as np

import mbw
from mbw_network.network import Network
from mbw_network.twodv import NetworkSimulation

START = cftime.datetime(2000, 1, 1)
M2 = 12.42 * 3600.0
DAYS, DT, EVERY = 3.0, 60.0, 10                    # a frame every 10 minutes
NODES = dict(a=(-20e3, 15e3), b=(4e3, -6e3), J=(10e3, 0.0), sea=(40e3, 0.0))   # as in y_network.yaml


def tide(time):
    return 1.0 * np.sin(2.0 * np.pi * (time - START).total_seconds() / M2)


def build():
    net = Network.from_yaml(pathlib.Path(__file__).with_name("y_network.yaml"))
    net.nodes["sea"].level = tide                    # YAML holds numbers only
    sim = NetworkSimulation(net, walls=dict(manning=0.025), z0=0.002,
                            logger=mbw.parallel.get_logger(level="ERROR"), airsea=mbw.airsea.Fluxes(),
                            radiation=mbw.radiation.Radiation(), vertical_coordinates=mbw.vertical_coordinates.Sigma(15))
    dye_a = sim.tracers.add(name="dye_a", units="1", long_name="water from river A")
    dye_b = sim.tracers.add(name="dye_b", units="1", long_name="water from river B")
    for dye in (dye_a, dye_b):
        dye.molecular_diffusivity = sim.salt.molecular_diffusivity    # mixed exactly as the salt
    sim.temp.fill(10.0)
    sim.salt.fill(0.0)
    dye_a.fill(0.0)
    dye_b.fill(0.0)
    M = sim.branches["M"]
    sim.salt.values[:, 0, M.cells] = 30.0 * np.clip((M.x - 15e3) / 15e3, 0.0, 1.0)   # an initial intrusion
    # the fresh water: all A in A, all B in B, in M mixed as the discharges (150 : 50)
    dye_a.values[:, 0, sim.branches["A"].cells] = 1.0
    dye_b.values[:, 0, sim.branches["B"].cells] = 1.0
    fresh = 1.0 - sim.salt.values[:, 0, M.cells] / 30.0
    dye_a.values[:, 0, M.cells] = 0.75 * fresh
    dye_b.values[:, 0, M.cells] = 0.25 * fresh
    return net, sim


def face_centres(zf):
    """Layer centres at the faces between a branch's cells, from the cells' interfaces."""
    zc = 0.5 * (zf[1:] + zf[:-1])
    return 0.5 * (zc[:, 1:] + zc[:, :-1])


def run():
    net, sim = build()
    dyes = {t.name: t for t in sim.tracers if t.name.startswith("dye_")}
    sim.start(START, DT, 1, report=datetime.timedelta(days=10))
    frames = []

    def grab():
        f = dict(t=(sim.time - START).total_seconds(),
                 levels={k: sim.node_level[sim.layout.node_names.index(k)] for k in ("a", "b", "J", "sea")})
        for name, br in sim.branches.items():
            num = sim.vertical_mixing.num.values[:, 0, br.cells]
            f[name] = dict(zf=sim.T.zf.values[:, 0, br.cells].copy(), s=sim.salt.values[:, 0, br.cells].copy(),
                           nu=0.5 * (num[1:] + num[:-1]),
                           u=sim.momentum.uk.values[:, 0, br.faces].copy(), zc=face_centres(sim.T.zf.values[:, 0, br.cells]),
                           Q=sim.Qface.values[0, br.faces].copy(),
                           da=dyes["dye_a"].values[:, 0, br.cells].copy(),
                           db=dyes["dye_b"].values[:, 0, br.cells].copy())
        frames.append(f)

    grab()
    while sim.time < START + datetime.timedelta(days=DAYS):
        sim.advance()
        if sim.istep % EVERY == 0:
            grab()
    for n in ("A", "B", "M"):                       # after the first day
        Q = np.array([f[n]["Q"] for f in frames if f["t"] > 86400.0])
        print(f"discharge in {n}: {Q.min():7.1f} to {Q.max():7.1f} m3/s")
    error = max(np.abs(f[n]["da"] + f[n]["db"] + f[n]["s"] / 30.0 - 1.0).max() for f in frames for n in ("A", "B", "M"))
    print(f"largest |dye_a + dye_b + S/30 - 1|: {error:.2g}")
    sim.finish()
    return net, sim, frames


def animate(path, hours=55.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection

    net, sim, frames = run()
    names = list(sim.branches)
    fig = plt.figure(figsize=(18, 7.2))
    axp = fig.add_axes([0.04, 0.38, 0.30, 0.55])
    axs = {n: fig.add_axes([0.39, 0.70 - 0.30 * i, 0.26, 0.22]) for i, n in enumerate(["A", "B", "M"])}
    axd = {k: fig.add_axes([0.755, 0.70 - 0.30 * i, 0.20, 0.22]) for i, k in enumerate(["da", "db"])}
    axf = fig.add_axes([0.755, 0.10, 0.20, 0.22])
    axt = fig.add_axes([0.04, 0.07, 0.30, 0.22])
    cmap, norm = plt.get_cmap("viridis"), plt.Normalize(0.0, 30.0)
    vmap, vnorm = plt.get_cmap("cividis"), plt.Normalize(0.0, 0.04)
    field = dict(A="nu", B="nu", M="s")                  # rivers: viscosity; estuary: salinity

    # plan view: one line segment per cell, thickness by width
    segs, widths = {}, {}
    for n in names:
        b = net.branches[n]
        p0, p1 = np.array(NODES[b.start]), np.array(NODES[b.end])
        L = b.faces[-1]
        pts = p0 + np.outer(b.faces / L, p1 - p0)
        segs[n] = np.stack([pts[:-1], pts[1:]], axis=1) / 1e3
        widths[n] = 2.0 + b.section.B[:, 0] / 12.0
    lcs = {n: LineCollection(segs[n], cmap=cmap, norm=norm, linewidths=widths[n], capstyle="round") for n in names}
    for n, lc in lcs.items():
        axp.add_collection(lc)
        mid = segs[n][len(segs[n]) // 2].mean(axis=0)
        axp.annotate(n, mid, xytext=(6, 6), textcoords="offset points", fontsize=11, weight="bold")
    for k, (x, y) in NODES.items():
        axp.plot(x / 1e3, y / 1e3, "o", color="k", ms=5)
        axp.annotate(k, (x / 1e3, y / 1e3), xytext=(-4, -14), textcoords="offset points", fontsize=9)
    axp.set_xlim(-23, 43)
    axp.set_ylim(-10, 19)
    axp.set_aspect("equal")
    axp.set_xlabel("x (km)")
    axp.set_ylabel("y (km)")
    title = axp.set_title("")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=fig.add_axes([0.66, 0.10, 0.008, 0.22]))
    cb.set_label("salinity (g/kg)", fontsize=9)
    cbv = fig.colorbar(plt.cm.ScalarMappable(norm=vnorm, cmap=vmap), cax=fig.add_axes([0.66, 0.40, 0.008, 0.52]))
    cbv.set_label("eddy viscosity (m2/s)", fontsize=9)

    # sections
    meshes, quivers, corners, xqs = {}, {}, {}, {}
    for n in names:
        br = sim.branches[n]
        xf = net.branches[n].faces / 1e3
        nz = frames[0][n]["s"].shape[0]
        X = np.broadcast_to(xf, (nz + 1, xf.size))

        def corner(zf):
            Z = np.empty((zf.shape[0], zf.shape[1] + 1))
            Z[:, 1:-1] = 0.5 * (zf[:, 1:] + zf[:, :-1])
            Z[:, 0], Z[:, -1] = zf[:, 0], zf[:, -1]
            return Z

        corners[n] = corner
        f0 = frames[0][n]
        meshes[n] = axs[n].pcolormesh(X, corner(f0["zf"]), f0[field[n]], shading="flat",
                                      **(dict(cmap=vmap, norm=vnorm) if field[n] == "nu" else dict(cmap=cmap, norm=norm)))
        xq = br.x_faces / 1e3
        step = max(1, len(xq) // 12)
        xqs[n] = xq[::step]
        quivers[n] = (axs[n].quiver(np.broadcast_to(xq[::step], f0["zc"][:, ::step].shape), f0["zc"][:, ::step],
                                    f0["u"][:, ::step], np.zeros_like(f0["u"][:, ::step]), scale=8.0, width=0.002,
                                    color="k" if field[n] == "nu" else "w"), step)
        bed = net.branches[n].section.bed
        axs[n].set_ylim(bed.min() - 0.5, 1.5)
        axs[n].set_xlim(xf[0], xf[-1])
        axs[n].set_ylabel("z (m)")
        axs[n].set_title(f"branch {n} ({net.branches[n].start} → {net.branches[n].end})", fontsize=10)
    axs["M"].set_xlabel("distance along the branch (km)")

    # the dyes in M, and the fractions along M
    dnorm, dmap = plt.Normalize(0.0, 1.0), plt.get_cmap("magma")
    xfM = net.branches["M"].faces / 1e3
    XM = np.broadcast_to(xfM, (frames[0]["M"]["s"].shape[0] + 1, xfM.size))
    dmesh = {}
    for k, label in (("da", "water from river A (dye_a)"), ("db", "water from river B (dye_b)")):
        dmesh[k] = axd[k].pcolormesh(XM, corners["M"](frames[0]["M"]["zf"]), frames[0]["M"][k], cmap=dmap, norm=dnorm,
                                     shading="flat")
        axd[k].set_ylim(net.branches["M"].section.bed.min() - 0.5, 1.5)
        axd[k].set_xlim(xfM[0], xfM[-1])
        axd[k].set_ylabel("z (m)")
        axd[k].set_title(f"branch M: {label}", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(norm=dnorm, cmap=dmap), ax=list(axd.values()), pad=0.02, fraction=0.04).set_label("fraction")
    xcM = sim.branches["M"].x / 1e3
    fl = {}
    for k, c, label in (("da", "C0", "A"), ("db", "C1", "B"), ("sea", "C2", "sea (S/30)"), ("sum", "k", "sum")):
        fl[k, -1], = axf.plot(xcM, np.zeros_like(xcM), color=c, lw=1.3, label=label)
        fl[k, 0], = axf.plot(xcM, np.zeros_like(xcM), color=c, lw=1.0, ls="--")
    axf.set_ylim(-0.05, 1.25)
    axf.set_xlim(xfM[0], xfM[-1])
    axf.set_xlabel("distance along M (km)")
    axf.set_ylabel("fraction")
    axf.set_title("M: surface (solid) and bottom (dashed)", fontsize=10)
    axf.legend(fontsize=7, frameon=False, ncol=4, loc="upper center")

    # the levels at the nodes
    t = np.array([f["t"] for f in frames]) / 3600.0
    dots = {}
    for k, colour in (("a", "C0"), ("b", "C1"), ("J", "C2"), ("sea", "0.5")):
        axt.plot(t, [f["levels"][k] for f in frames], color=colour, lw=1.2, label=k)
        dots[k], = axt.plot([], [], "o", color=colour, ms=5)
    axt.legend(loc="upper right", ncol=4, fontsize=8, frameon=False)
    axt.set_xlabel("time (h)")
    axt.set_ylabel("level (m)")

    def update(i):
        f = frames[i]
        for n in names:
            s = f[n]["s"]
            lcs[n].set_array(s[-1])
            meshes[n].set_array(f[n][field[n]].ravel())
            meshes[n]._coordinates[..., 1] = corners[n](f[n]["zf"])
            q, step = quivers[n]
            q.set_offsets(np.column_stack([np.broadcast_to(xqs[n], f[n]["zc"][:, ::step].shape).ravel(),
                                           f[n]["zc"][:, ::step].ravel()]))
            q.set_UVC(f[n]["u"][:, ::step], np.zeros_like(f[n]["u"][:, ::step]))
        fM = f["M"]
        for k in ("da", "db"):
            dmesh[k].set_array(fM[k].ravel())
            dmesh[k]._coordinates[..., 1] = corners["M"](fM["zf"])
        values = dict(da=fM["da"], db=fM["db"], sea=fM["s"] / 30.0)
        values["sum"] = values["da"] + values["db"] + values["sea"]
        for (k, layer), line in fl.items():
            line.set_ydata(values[k][layer])
        for k, dot in dots.items():
            dot.set_data([t[i]], [f["levels"][k]])
        title.set_text(f"2DV network (mbw-network): surface salinity   t = {f['t'] / 3600:5.1f} h")
        return []

    if pathlib.Path(path).suffix == ".png":           # a still: the frame nearest to <hours>
        update(int(np.argmin(np.abs(t - hours))))
        fig.savefig(path, dpi=1440 / 18)
        print(f"written {path}")
        return
    anim = FuncAnimation(fig, update, frames=len(frames), interval=60, blit=False)
    anim.save(path, dpi=100, fps=15)
    print(f"written {path} ({len(frames)} frames)")


if __name__ == "__main__":
    animate(sys.argv[1] if len(sys.argv) > 1 else "y_network.mp4", *map(float, sys.argv[2:3]))

# SPDX-FileCopyrightText: 2026 Bolding & Bruggeman ApS
# SPDX-License-Identifier: EUPL-1.2
