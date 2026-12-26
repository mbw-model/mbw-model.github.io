"""A river system on mbw-network: four rivers, a lake, a weir and a delta with two mouths.

The network is described in ``river_system.yaml``; this script adds what YAML cannot hold
(hydrographs and the tide as functions of time) and runs it for four days:

- the main river (80 m3/s) brings a flood of 500 m3/s on day 1.5, the north river a smaller
  one through a stratified lake, the south river one on day 2; groundwater seeps into the
  south river along its length;
- a weir (crest 5 m) separates the rivers from the tidal reach; a sewage works discharges
  warm water below it (placed by density);
- the delta reaches the sea through two arms: the west arm ends at a given tide (with a
  Thatcher–Harleman return time of 3 h), the east arm at a Flather boundary.

    python river_system.py river_system.mp4      # see README.md
    python river_system.py still.png --day 2     # one frame of it
    python river_system.py --reference check     # compare with reference.json (write: renew it)

The animation shows the network in plan view, coloured by the discharge, the salinity in a
long section from the main river's source to the western mouth, the temperature in the
lake, and the hydrographs and levels.

``--reference`` pins the results in ``reference.json`` (next to this script): totals of
water, salt and heat at the end, extremes over the four days and the water and salt that
crossed the boundaries. ``check`` compares them at a relative tolerance of 1e-12 and exits
with 1 on a difference; MBW's regression tests run it (``addon.yaml``).
"""

import argparse
import datetime
import json
import pathlib
import sys

import cftime
import numpy as np

import mbw
from mbw_network.network import Network
from mbw_network.twodv import NetworkSimulation

START = cftime.datetime(2000, 1, 1)
DAY = 86400.0
M2 = 12.42 * 3600.0
DAYS, DT, EVERY = 4.0, 60.0, 15                     # a frame every 15 minutes
PATH = ["upper", "middle", "lower", "estuary", "west_arm"]   # the long section


def seconds(t):
    return (t - START).total_seconds()


def flood(base, peak, day, width):
    return lambda t: base + (peak - base) * np.exp(-((seconds(t) / DAY - day) / width) ** 2)


def build():
    net = Network.from_yaml(pathlib.Path(__file__).with_name("river_system.yaml"))
    net.nodes["main_src"].discharge = flood(80.0, 500.0, 1.5, 0.35)
    net.nodes["north_src"].discharge = flood(30.0, 130.0, 1.2, 0.3)
    net.nodes["south_src"].discharge = flood(25.0, 90.0, 2.0, 0.4)
    net.nodes["sea_w"].level = lambda t: 1.2 * np.sin(2.0 * np.pi * seconds(t) / M2)
    net.nodes["sea_w"].return_time = 3 * 3600.0
    net.nodes["sea_e"].level = lambda t: 1.2 * np.sin(2.0 * np.pi * (seconds(t) - 1800.0) / M2)
    sim = NetworkSimulation(net, walls=dict(manning=0.03), z0=0.003,
                            logger=mbw.parallel.get_logger(level="ERROR"), airsea=mbw.airsea.Fluxes(),
                            radiation=mbw.radiation.Radiation(), vertical_coordinates=mbw.vertical_coordinates.Sigma(15))
    # initial state: 2 m of water (not below the sea, the lake at its outlet's level, the reach
    # above the weir up to the crest)
    z = sim.T.z.values[0]
    for name, br in sim.branches.items():
        bed = br.section.bed
        level = {"lake": np.full(bed.size, 14.0), "middle": np.maximum(bed + 2.0, 5.5)}.get(name, bed + 2.0)
        z[br.cells] = np.maximum(level, 0.0)
    sim.salt.fill(0.0)
    sim.temp.fill(12.0)
    for name in ("west_arm", "east_arm"):
        br = sim.branches[name]
        sim.salt.values[:, 0, br.cells] = 32.0 * br.x / br.x[-1]
    lake = sim.branches["lake"].cells
    nz = sim.T.nz                                    # sigma layers: the top third warm (20 °C)
    sim.temp.values[:, 0, lake] = np.where(np.arange(nz)[:, np.newaxis] >= 2 * nz // 3, 20.0, 8.0)
    return net, sim


def run(days=DAYS):
    net, sim = build()
    sim.start(START, DT, 1, report=datetime.timedelta(days=100))
    V0 = sim.volume()
    S0 = sim.content(sim.salt)
    nodes = sim.layout.node_names
    frames = []

    def grab():
        f = dict(t=seconds(sim.time), Qlink=float(sim.link_discharge[0]),
                 inflow={k: sim._value(net.nodes[k].discharge, sim.time) for k in ("main_src", "north_src", "south_src")},
                 levels={k: sim.node_level[nodes.index(k)] for k in ("J1", "weir_up", "weir_dn", "J2", "sea_w")})
        for name, br in sim.branches.items():
            f[name] = dict(zf=sim.T.zf.values[:, 0, br.cells].copy(), s=sim.salt.values[:, 0, br.cells].copy(),
                           T=sim.temp.values[:, 0, br.cells].copy(),
                           Q=sim.Qface.values[0, br.faces].copy())
        frames.append(f)

    grab()
    while sim.time < START + datetime.timedelta(days=days):
        sim.advance()
        if sim.istep % EVERY == 0:
            grab()
    print(f"water budget {(sim.volume() - V0 - sim.boundary_water) / V0:.2e}, "
          f"salt budget {(sim.content(sim.salt) - S0 - sim.boundary_tracer['salt']) / max(S0, 1.0):.2e}, "
          f"largest junction imbalance {sim.node_imbalance:.1e}")
    lake = frames[-1]["lake"]["T"]
    results = {
        "volume_m3": sim.volume(),                       # at the end
        "salt_content": sim.content(sim.salt),
        "heat_content": sim.content(sim.temp),           # °C m3
        "boundary_water_m3": sim.boundary_water,         # what entered over the four days
        "boundary_salt": sim.boundary_tracer["salt"],
        "weir_discharge_max_m3s": max(f["Qlink"] for f in frames),
        "level_weir_up_max_m": max(f["levels"]["weir_up"] for f in frames),
        "level_J1_max_m": max(f["levels"]["J1"] for f in frames),
        "salt_max_estuary": float(frames[-1]["estuary"]["s"].max()),
        "lake_temp_min": float(lake.min()),
        "lake_temp_max": float(lake.max()),
    }
    sim.finish()
    return net, sim, frames, {k: float(v) for k, v in results.items()}


def reference(results, mode, path=pathlib.Path(__file__).with_name("reference.json")):
    """Write the results to <path>, or check them against it (relative tolerance 1e-12)."""
    if mode == "write":
        path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"written {path}")
        return 0
    ref = json.loads(path.read_text())
    bad = [k for k in sorted(set(ref) | set(results))
           if k not in ref or k not in results or not np.isclose(results[k], ref[k], rtol=1e-12, atol=0.0)]
    for k in bad:
        print(f"differs: {k}: {results.get(k)} (reference {ref.get(k)})")
    print(f"{len(ref) - len(bad)} of {len(ref)} results as in {path.name}")
    return 1 if bad else 0


def animate(path, day=2.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import LineCollection

    net, sim, frames, _ = run()
    fig = plt.figure(figsize=(14, 8.2))
    axp = fig.add_axes([0.04, 0.47, 0.50, 0.48])
    axl = fig.add_axes([0.60, 0.60, 0.34, 0.33])
    axk = fig.add_axes([0.60, 0.13, 0.34, 0.33])
    axq = fig.add_axes([0.05, 0.07, 0.22, 0.25])
    axz = fig.add_axes([0.33, 0.07, 0.22, 0.25])

    # plan view: the branches along their axes, coloured by the discharge
    qnorm, qmap = plt.Normalize(-600.0, 600.0), plt.get_cmap("RdBu_r")
    lcs = {}
    for name, b in net.branches.items():
        if b.axis is not None:
            axis = b.axis
        else:
            s, e = net.nodes[b.start], net.nodes[b.end]
            axis = np.array([[s.x, s.y], [e.x, e.y]])
        d = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(axis, axis=0).T))])
        dd = b.faces[1:-1] / b.faces[-1] * d[-1]                       # the inner faces
        pts = np.stack([np.interp(b.faces / b.faces[-1] * d[-1], d, axis[:, 0]),
                        np.interp(b.faces / b.faces[-1] * d[-1], d, axis[:, 1])], axis=1) / 1e3
        segs = np.stack([pts[:-1], pts[1:]], axis=1)
        width = 1.5 + np.sqrt(b.section.B[:, -1].clip(0.0, 3000.0)) / 4.0
        lcs[name] = (LineCollection(segs, cmap=qmap, norm=qnorm, linewidths=width, capstyle="round"), dd.size)
        axp.add_collection(lcs[name][0])
        mid = segs[len(segs) // 2].mean(axis=0)
        axp.annotate(name, mid, xytext=(5, 5), textcoords="offset points", fontsize=8, style="italic")
    for name, n in net.nodes.items():
        marker = {"flow": "v", "head": "s", "flather": "D"}.get(n.type, "o")
        axp.plot(n.x / 1e3, n.y / 1e3, marker, color="k", ms=4)
    w = net.nodes["weir_up"]
    axp.plot(w.x / 1e3 + 0.25, w.y / 1e3, "|", color="C3", ms=14, mew=3)
    axp.annotate("weir", (w.x / 1e3, w.y / 1e3), xytext=(-6, 10), textcoords="offset points", fontsize=8, color="C3")
    axp.set_xlim(-3, 116)
    axp.set_ylim(-9, 50)
    axp.set_aspect("equal")
    axp.set_xlabel("x (km)")
    axp.set_ylabel("y (km)")
    title = axp.set_title("")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=qnorm, cmap=qmap), cax=fig.add_axes([0.14, 0.375, 0.30, 0.012]),
                      orientation="horizontal", extend="both")
    cb.set_label("discharge (m3/s, + downstream)", fontsize=9)

    def corner(zf):
        Z = np.empty((zf.shape[0], zf.shape[1] + 1))
        Z[:, 1:-1] = 0.5 * (zf[:, 1:] + zf[:, :-1])
        Z[:, 0], Z[:, -1] = zf[:, 0], zf[:, -1]
        return Z

    # long section along PATH (salinity)
    snorm, smap = plt.Normalize(0.0, 32.0), plt.get_cmap("viridis")
    meshes, off = {}, 0.0
    for name in PATH:
        b = net.branches[name]
        xf = (off + b.faces) / 1e3
        f0 = frames[0][name]
        X = np.broadcast_to(xf, (f0["zf"].shape[0], xf.size))
        meshes[name] = axl.pcolormesh(X, corner(f0["zf"]), f0["s"], cmap=smap, norm=snorm, shading="flat")
        axl.fill_between(xf, np.r_[b.section.bed, b.section.bed[-1]] - 0.0, -12.0, step="post", color="0.75")
        off += b.faces[-1]
        axl.axvline(off / 1e3, color="0.6", lw=0.5)
    axl.set_xlim(0, off / 1e3)
    axl.set_ylim(-11, 16)
    axl.set_ylabel("z (m)")
    axl.set_xlabel("distance from the main source (km): upper, middle | weir | lower, estuary, west arm")
    axl.set_title("salinity along the main river", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(norm=snorm, cmap=smap), ax=axl, pad=0.01, fraction=0.03).set_label("salinity (g/kg)")

    # the lake (temperature)
    tnorm, tmap = plt.Normalize(8.0, 24.0), plt.get_cmap("inferno")
    b = net.branches["lake"]
    f0 = frames[0]["lake"]
    X = np.broadcast_to(b.faces / 1e3, (f0["zf"].shape[0], b.faces.size))
    lake_mesh = axk.pcolormesh(X, corner(f0["zf"]), f0["T"], cmap=tmap, norm=tnorm, shading="flat")
    axk.set_ylim(-0.5, 16.5)
    axk.set_xlim(0, b.faces[-1] / 1e3)
    axk.set_ylabel("z (m)")
    axk.set_xlabel("distance along the lake (km)")
    axk.set_title("temperature in the lake (north river in at the left)", fontsize=10)
    fig.colorbar(plt.cm.ScalarMappable(norm=tnorm, cmap=tmap), ax=axk, pad=0.01, fraction=0.03).set_label("temperature (°C)")

    # hydrographs and levels
    t = np.array([f["t"] for f in frames]) / DAY
    dots = []
    for k, c in (("main_src", "C0"), ("north_src", "C1"), ("south_src", "C2")):
        axq.plot(t, [f["inflow"][k] for f in frames], color=c, lw=1.2, label=k.replace("_src", ""))
    axq.plot(t, [f["Qlink"] for f in frames], color="C3", lw=1.2, label="weir")
    axq.legend(fontsize=7, frameon=False, ncol=2)
    axq.set_xlabel("time (days)")
    axq.set_ylabel("discharge (m3/s)")
    for k, c in (("weir_up", "C3"), ("J1", "C0"), ("J2", "C2"), ("sea_w", "0.5")):
        axz.plot(t, [f["levels"][k] for f in frames], color=c, lw=1.2, label=k)
    axz.legend(fontsize=7, frameon=False, ncol=2)
    axz.set_xlabel("time (days)")
    axz.set_ylabel("level (m)")
    lines = [axq.axvline(0.0, color="k", lw=0.6), axz.axvline(0.0, color="k", lw=0.6)]

    def update(i):
        f = frames[i]
        for name, (lc, n) in lcs.items():
            Q = f[name]["Q"]
            lc.set_array(np.r_[Q[0], 0.5 * (Q[1:] + Q[:-1]), Q[-1]] if Q.size else np.zeros(1))
        for name in PATH:
            meshes[name].set_array(f[name]["s"].ravel())
            meshes[name]._coordinates[..., 1] = corner(f[name]["zf"])
        lake_mesh.set_array(f["lake"]["T"].ravel())
        lake_mesh._coordinates[..., 1] = corner(f["lake"]["zf"])
        for ln in lines:
            ln.set_xdata([t[i], t[i]])
        title.set_text(f"river system (mbw-network)   day {f['t'] / DAY:4.2f}")
        return []

    if pathlib.Path(path).suffix == ".png":           # a still: the frame nearest to <day>
        update(int(np.argmin(np.abs(t - day))))
        fig.savefig(path, dpi=1440 / 14)
        print(f"written {path}")
        return
    anim = FuncAnimation(fig, update, frames=len(frames), interval=60, blit=False)
    anim.save(path, dpi=100, fps=15)
    print(f"written {path} ({len(frames)} frames)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("output", nargs="?", default="river_system.mp4",
                   help="the animation (.mp4, .gif) or a still (.png)")
    p.add_argument("--day", type=float, default=2.0, help="the day of the still (default 2)")
    p.add_argument("--reference", choices=("write", "check"),
                   help="write or check reference.json instead of drawing")
    args = p.parse_args(argv)
    if args.reference:
        return reference(run()[3], args.reference)
    animate(args.output, args.day)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# SPDX-FileCopyrightText: 2026 Bolding & Bruggeman ApS
# SPDX-License-Identifier: EUPL-1.2
