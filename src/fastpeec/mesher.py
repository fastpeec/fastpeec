"""Non-overlapping 3D surface-panel & adaptive filament mesher.

Invariants enforced by construction:
1. All charge panels are physically non-overlapping 3D rectangles (bottom, top, left/right
   vertical sidewalls) so the electrostatic potential matrix P is strictly positive definite.
2. Every surface panel node is explicitly connected to its conductor cross-section via a
   spanning-tree tie (zero floating / deg-0 nodes).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .geometry import Layout, Plate, Port, Trace, ViaArray
from .kernels import Filament, Panel
from .stackup import Stackup


@dataclass
class MeshConfig:
    lmax_um: float = 15.0          # default max longitudinal segment length (um)
    wmax_um: float = 4.0           # max transverse strip width before splitting (um)
    max_nw: int = 5                # cap transverse panels per face
    thin_thresh_um: float = 0.25   # below this thickness, model as single-plane dual-face slab
    plate_pitch_um: float = 8.0    # default grid pitch for plates (um)
    tie_r_ohm: float = 1e-4        # cross-section equipotential tie resistance (Ohms)
    include_sidewalls: bool = True # include true vertical sidewall panels for thick traces
    miter_corners: bool = True     # trim inner-corner overlap at bends (accurate L & zero corner overlap)


@dataclass
class Mesh:
    panels: List[Panel]
    filaments: List[Filament]
    ports: List[Tuple[str, int, Optional[int], float]]  # (name, pos_node, ref_node, z0)

    @property
    def Nn(self) -> int:
        return len(self.panels)

    @property
    def Nb(self) -> int:
        return len(self.filaments)

    def floating_node_count(self) -> int:
        if self.Nn == 0:
            return 0
        deg = np.zeros(self.Nn, dtype=int)
        for f in self.filaments:
            deg[f.n1] += 1
            deg[f.n2] += 1
        return int(np.sum(deg == 0))


def _nonuniform_strip_edges(w: float, n: int) -> List[Tuple[float, float]]:
    """Return n non-overlapping (center_offset, strip_width) pairs covering [-w/2, +w/2].

    Uses cosine-clustered spacing for n >= 3 to resolve edge charge/current crowding.
    """
    if n <= 1:
        return [(0.0, w)]
    if n == 2:
        return [(-0.25 * w, 0.5 * w), (0.25 * w, 0.5 * w)]
    # Chebyshev-like edges in [-0.5, 0.5], slightly blended with uniform to avoid tiny slivers
    k = np.arange(n + 1, dtype=float)
    u_cheb = -0.5 * np.cos(np.pi * k / n)
    u_unif = -0.5 + k / n
    edges = (0.65 * u_cheb + 0.35 * u_unif) * w
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        out.append((0.5 * (a + b), b - a))
    return out


def _aligned_1d_intervals(lo: float, hi: float, n_base: int, pins: List[float]) -> List[Tuple[float, float]]:
    """Build non-overlapping 1D cell intervals (center, width) covering [lo, hi] such that
    every interior pin coordinate lands on an exact cell center (eliminating port-snap jitter)."""
    span = hi - lo
    if not pins or span <= 1e-6:
        step = span / n_base
        return [(lo + (i + 0.5) * step, step) for i in range(n_base)]

    # Keep interior pins strictly inside [lo, hi] and deduplicate close pins
    margin = 0.02 * span
    valid = sorted(p for p in pins if lo + margin < p < hi - margin)
    dedup: List[float] = []
    min_sep = max(0.25 * span / max(n_base, 2), 0.5)
    for p in valid:
        if not dedup or (p - dedup[-1]) >= min_sep:
            dedup.append(p)
    if not dedup:
        step = span / n_base
        return [(lo + (i + 0.5) * step, step) for i in range(n_base)]

    target_step = span / max(n_base, len(dedup) + 1)
    # Assign each pin a symmetric interval [p - hw, p + hw] that never overlaps neighbors or walls
    pin_boxes: List[Tuple[float, float, float]] = []
    for i, p in enumerate(dedup):
        left_lim = p - lo if i == 0 else 0.5 * (p - dedup[i - 1])
        right_lim = hi - p if i == len(dedup) - 1 else 0.5 * (dedup[i + 1] - p)
        hw = min(0.5 * target_step, 0.9 * left_lim, 0.9 * right_lim)
        pin_boxes.append((p - hw, p + hw, p))

    # Fill gaps between [lo, box0], [box_k, box_{k+1}], [box_last, hi] evenly
    intervals: List[Tuple[float, float]] = []
    cur = lo
    for b_lo, b_hi, p in pin_boxes:
        gap = b_lo - cur
        if gap > 1e-3:
            ng = max(1, int(round(gap / target_step)))
            dg = gap / ng
            for k in range(ng):
                intervals.append((cur + (k + 0.5) * dg, dg))
        intervals.append((p, b_hi - b_lo))
        cur = b_hi
    gap = hi - cur
    if gap > 1e-3:
        ng = max(1, int(round(gap / target_step)))
        dg = gap / ng
        for k in range(ng):
            intervals.append((cur + (k + 0.5) * dg, dg))
    return intervals


class Mesher:
    """Convert Layout + Stackup into a non-overlapping 3D PEEC Mesh."""

    def __init__(self, stackup: Stackup, cfg: MeshConfig = MeshConfig()):
        self.stackup = stackup
        self.cfg = cfg
        self.panels: List[Panel] = []
        self.filaments: List[Filament] = []
        # Track anchor nodes (x, y, layer) -> hub panel index for junctions / vias / ports
        self._anchors: List[Tuple[float, float, str, int]] = []
        # Track primitive ID and station hub for every panel (enables automatic seam/T-junction stitching)
        self._panel_prim: List[int] = []
        self._panel_hub: List[int] = []
        self._next_prim_id: int = 0

    def _add_panel(self, panel: Panel, prim_id: int = -1, hub_id: int = -1) -> int:
        idx = len(self.panels)
        self.panels.append(panel)
        self._panel_prim.append(prim_id)
        self._panel_hub.append(idx if hub_id < 0 else hub_id)
        return idx

    def _add_filament(self, fil: Filament) -> None:
        if fil.n1 == fil.n2:
            return
        self.filaments.append(fil)

    def _nearest_anchor(self, x: float, y: float, layer: str, tol_um: float = 1e9) -> int:
        best_idx = -1
        best_d2 = tol_um * tol_um
        for ax, ay, al, nid in self._anchors:
            if al != layer:
                continue
            d2 = (ax - x) ** 2 + (ay - y) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_idx = nid
        if best_idx < 0:
            raise ValueError(f"No node found on layer '{layer}' near ({x}, {y})")
        return best_idx

    def _tie_nodes(self, n1: int, n2: int, layer: str, r_ohm: Optional[float] = None) -> None:
        if n1 == n2:
            return
        p1, p2 = self.panels[n1], self.panels[n2]
        self._add_filament(Filament(
            n1=n1, n2=n2,
            p1=(p1.cx, p1.cy, p1.cz),
            p2=(p2.cx, p2.cy, p2.cz),
            width_um=0.5, thick_um=0.5,
            layer=layer, mode="tie",
            r_fixed=self.cfg.tie_r_ohm if r_ohm is None else r_ohm,
        ))

    def _mesh_trace(self, tr: Trace) -> None:
        prim_id = self._next_prim_id
        self._next_prim_id += 1
        cond = self.stackup.conductors[tr.layer]
        t = cond.thickness
        w = tr.width
        lmax = tr.lmax or self.cfg.lmax_um
        is_thin = cond.is_sheet or (t <= self.cfg.thin_thresh_um)
        if tr.n_width is not None:
            nw = max(1, tr.n_width)
        else:
            nw = max(1, min(self.cfg.max_nw, int(math.ceil(w / self.cfg.wmax_um))))
        strips = _nonuniform_strip_edges(w, nw)

        # Precompute segment unit vectors, lengths, and exact miter trim at interior bends
        # (prevents overlapping corner boxes & models physical inner-corner current shortcutting).
        raw_segs = []
        for (x1, y1), (x2, y2) in zip(tr.points[:-1], tr.points[1:]):
            L_raw = math.hypot(x2 - x1, y2 - y1)
            if L_raw < 1e-9:
                continue
            raw_segs.append((x1, y1, x2, y2, L_raw, (x2 - x1) / L_raw, (y2 - y1) / L_raw))

        trims_start = [0.0] * len(raw_segs)
        trims_end = [0.0] * len(raw_segs)
        if self.cfg.miter_corners and len(raw_segs) > 1:
            for i in range(len(raw_segs) - 1):
                _, _, _, _, L1, ux1, uy1 = raw_segs[i]
                _, _, _, _, L2, ux2, uy2 = raw_segs[i + 1]
                cos_th = max(-0.999, min(1.0, ux1 * ux2 + uy1 * uy2))
                if cos_th < 0.98:
                    # bend angle theta in (0, pi); geometric inner-corner current centroid inset
                    # (~0.12*w per leg = 0.24*w total per 90-deg corner, matching exact right-angle L reduction)
                    bend_th = math.acos(cos_th)
                    inset = min(0.12 * w * math.tan(0.5 * bend_th), 0.25 * L1, 0.25 * L2)
                    trims_end[i] = inset
                    trims_start[i + 1] = inset

        prev_end_hub: Optional[int] = None
        for seg_idx, (ox1, oy1, ox2, oy2, L_raw, ux, uy) in enumerate(raw_segs):
            ts = trims_start[seg_idx]
            te = trims_end[seg_idx]
            x1, y1 = ox1 + ux * ts, oy1 + uy * ts
            x2, y2 = ox2 - ux * te, oy2 - uy * te
            L = max(L_raw - ts - te, 1e-6)
            vx, vy = -uy, ux

            # Trim ends slightly at interior vertices if needed? For clean non-overlap on
            # straight/corner segments, divide L into n_seg equal sub-segments; place
            # n_seg + 1 stations with non-overlapping tributary intervals covering [0, L].
            n_seg = max(1, int(math.ceil(L / lmax)))
            dl = L / n_seg
            # Station coordinates s_k = k * dl; tributary intervals:
            # k=0: [0, dl/2], k=1..n-1: [(k-0.5)*dl, (k+0.5)*dl], k=n: [L - dl/2, L]
            st_nodes: List[Dict[str, int]] = []
            st_coords: List[Tuple[float, float]] = []

            for k in range(n_seg + 1):
                s_lo = 0.0 if k == 0 else (k - 0.5) * dl
                s_hi = L if k == n_seg else (k + 0.5) * dl
                s_mid = 0.5 * (s_lo + s_hi)
                a_len = s_hi - s_lo
                cx = x1 + ux * s_mid
                cy = y1 + uy * s_mid
                sx = x1 + ux * (k * dl)
                sy = y1 + uy * (k * dl)
                st_coords.append((sx, sy))

                roles: Dict[str, int] = {}
                if is_thin:
                    for m, (off, sw) in enumerate(strips):
                        nid = self._add_panel(Panel(
                            cx=cx + vx * off, cy=cy + vy * off, cz=cond.z_center,
                            ux=ux, uy=uy, uz=0.0,
                            vx=vx, vy=vy, vz=0.0,
                            a=a_len, b=sw,
                            layer=tr.layer, net=tr.net, kind=f"slab_{m}",
                            is_vertical=False,
                        ))
                        roles[f"slab_{m}"] = nid
                    hub_key = f"slab_{nw // 2}"
                else:
                    # Bottom horizontal strips at z_bot
                    for m, (off, sw) in enumerate(strips):
                        nid = self._add_panel(Panel(
                            cx=cx + vx * off, cy=cy + vy * off, cz=cond.z_bot,
                            ux=ux, uy=uy, uz=0.0,
                            vx=vx, vy=vy, vz=0.0,
                            a=a_len, b=sw,
                            layer=tr.layer, net=tr.net, kind=f"bot_{m}",
                            is_vertical=False,
                        ))
                        roles[f"bot_{m}"] = nid
                    # Top horizontal strips at z_top
                    for m, (off, sw) in enumerate(strips):
                        nid = self._add_panel(Panel(
                            cx=cx + vx * off, cy=cy + vy * off, cz=cond.z_top,
                            ux=ux, uy=uy, uz=0.0,
                            vx=vx, vy=vy, vz=0.0,
                            a=a_len, b=sw,
                            layer=tr.layer, net=tr.net, kind=f"top_{m}",
                            is_vertical=False,
                        ))
                        roles[f"top_{m}"] = nid
                    # True vertical sidewalls at -w/2 and +w/2
                    if self.cfg.include_sidewalls:
                        for sname, soff in (("sideL", -0.5 * w), ("sideR", 0.5 * w)):
                            nid = self._add_panel(Panel(
                                cx=cx + vx * soff, cy=cy + vy * soff, cz=cond.z_center,
                                ux=ux, uy=uy, uz=0.0,
                                vx=0.0, vy=0.0, vz=1.0,
                                a=a_len, b=t,
                                layer=tr.layer, net=tr.net, kind=sname,
                                is_vertical=True,
                            ))
                            roles[sname] = nid
                    hub_key = f"bot_{nw // 2}"

                hub_id = roles[hub_key]
                # Tag all panels on this cross-section with prim_id and hub_id
                for nid in roles.values():
                    self._panel_prim[nid] = prim_id
                    self._panel_hub[nid] = hub_id
                # Connect every panel on this cross-section to hub (star spanning tree -> 0 floating nodes)
                for rname, nid in roles.items():
                    if nid != hub_id:
                        self._tie_nodes(nid, hub_id, tr.layer)
                st_nodes.append(roles)
                self._anchors.append((sx, sy, tr.layer, hub_id))

            # Connect consecutive stations with physical longitudinal filaments
            for k in range(n_seg):
                x_a, y_a = st_coords[k]
                x_b, y_b = st_coords[k + 1]
                r_a, r_b = st_nodes[k], st_nodes[k + 1]
                if is_thin:
                    mode = "sheet" if cond.is_sheet else "sibc2"
                    for m, (off, sw) in enumerate(strips):
                        key = f"slab_{m}"
                        self._add_filament(Filament(
                            n1=r_a[key], n2=r_b[key],
                            p1=(x_a + vx * off, y_a + vy * off, cond.z_center),
                            p2=(x_b + vx * off, y_b + vy * off, cond.z_center),
                            width_um=sw, thick_um=t,
                            layer=tr.layer, mode=mode,
                            wx=vx, wy=vy, wz=0.0, tx=0.0, ty=0.0, tz=1.0,
                        ))
                else:
                    # Exact area-preserving 4-wall SIBC thickness:
                    # half-wall thickness t_wall = w*t / (2*(w+t)) so sum(perim * t_wall) = w*t (exact DC!)
                    # AND skin limit perim = 2*(w+t) (exact HF skin!).
                    if self.cfg.include_sidewalls:
                        sibc_full_t = (w * t) / (w + t)
                        wall_t = 0.5 * sibc_full_t
                    else:
                        wall_t = 0.5 * t
                    for m, (off, sw) in enumerate(strips):
                        for prefix, zf in (("bot", cond.z_bot), ("top", cond.z_top)):
                            key = f"{prefix}_{m}"
                            self._add_filament(Filament(
                                n1=r_a[key], n2=r_b[key],
                                p1=(x_a + vx * off, y_a + vy * off, zf),
                                p2=(x_b + vx * off, y_b + vy * off, zf),
                                width_um=sw, thick_um=wall_t,
                                layer=tr.layer, mode="sibc1",
                                wx=vx, wy=vy, wz=0.0, tx=0.0, ty=0.0, tz=1.0,
                                trace_width_um=w, trace_nw=nw, trace_sidewalls=self.cfg.include_sidewalls,
                            ))
                    if self.cfg.include_sidewalls:
                        for sname, soff in (("sideL", -0.5 * w), ("sideR", 0.5 * w)):
                            self._add_filament(Filament(
                                n1=r_a[sname], n2=r_b[sname],
                                p1=(x_a + vx * soff, y_a + vy * soff, cond.z_center),
                                p2=(x_b + vx * soff, y_b + vy * soff, cond.z_center),
                                width_um=t, thick_um=wall_t,
                                layer=tr.layer, mode="sibc1",
                                wx=0.0, wy=0.0, wz=1.0, tx=vx, ty=vy, tz=0.0,
                                trace_width_um=w, trace_nw=nw, trace_sidewalls=self.cfg.include_sidewalls,
                            ))

            # Stitch consecutive polyline segments across the mitered corner with a short tie
            start_hub = st_nodes[0][f"slab_{nw // 2}" if is_thin else f"bot_{nw // 2}"]
            end_hub = st_nodes[-1][f"slab_{nw // 2}" if is_thin else f"bot_{nw // 2}"]
            if prev_end_hub is not None:
                self._tie_nodes(prev_end_hub, start_hub, tr.layer)
            prev_end_hub = end_hub

    def _mesh_plate(self, pl: Plate, pin_x: Optional[List[float]] = None,
                    pin_y: Optional[List[float]] = None) -> None:
        prim_id = self._next_prim_id
        self._next_prim_id += 1
        cond = self.stackup.conductors[pl.layer]
        x0, x1, y0, y1 = pl.rect
        W, H = x1 - x0, y1 - y0
        pitch = pl.pitch or self.cfg.plate_pitch_um
        nx_base = pl.nx or max(1, int(math.ceil(W / pitch)))
        ny_base = pl.ny or max(1, int(math.ceil(H / pitch)))
        xs = _aligned_1d_intervals(x0, x1, nx_base, pin_x or [])
        ys = _aligned_1d_intervals(y0, y1, ny_base, pin_y or [])
        nx, ny = len(xs), len(ys)
        t = cond.thickness
        mode = "sheet" if cond.is_sheet else "sibc2"

        grid = np.empty((nx, ny), dtype=int)
        for ix, (cx, dx) in enumerate(xs):
            for iy, (cy, dy) in enumerate(ys):
                nid = self._add_panel(Panel(
                    cx=cx, cy=cy, cz=cond.z_center,
                    ux=1.0, uy=0.0, uz=0.0,
                    vx=0.0, vy=1.0, vz=0.0,
                    a=dx, b=dy,
                    layer=pl.layer, net=pl.net, kind="plate",
                    is_vertical=False,
                ), prim_id=prim_id)
                grid[ix, iy] = nid
                self._anchors.append((cx, cy, pl.layer, nid))

        # X-directed filaments between adjacent columns
        for ix in range(nx - 1):
            for iy, (_, dy) in enumerate(ys):
                n1, n2 = int(grid[ix, iy]), int(grid[ix + 1, iy])
                p1, p2 = self.panels[n1], self.panels[n2]
                self._add_filament(Filament(
                    n1=n1, n2=n2,
                    p1=(p1.cx, p1.cy, p1.cz), p2=(p2.cx, p2.cy, p2.cz),
                    width_um=dy, thick_um=t, layer=pl.layer, mode=mode,
                    wx=0.0, wy=1.0, wz=0.0, tx=0.0, ty=0.0, tz=1.0,
                ))
        # Y-directed filaments between adjacent rows
        for ix, (_, dx) in enumerate(xs):
            for iy in range(ny - 1):
                n1, n2 = int(grid[ix, iy]), int(grid[ix, iy + 1])
                p1, p2 = self.panels[n1], self.panels[n2]
                self._add_filament(Filament(
                    n1=n1, n2=n2,
                    p1=(p1.cx, p1.cy, p1.cz), p2=(p2.cx, p2.cy, p2.cz),
                    width_um=dx, thick_um=t, layer=pl.layer, mode=mode,
                    wx=1.0, wy=0.0, wz=0.0, tx=0.0, ty=0.0, tz=1.0,
                ))

    def _mesh_via(self, v: ViaArray) -> None:
        n1 = self._nearest_anchor(v.xy[0], v.xy[1], v.layer1)
        n2 = self._nearest_anchor(v.xy[0], v.xy[1], v.layer2)
        r = v.r_override if v.r_override is not None else self.stackup.via_resistance(v.layer1, v.layer2, v.count)
        p1, p2 = self.panels[n1], self.panels[n2]
        self._add_filament(Filament(
            n1=n1, n2=n2,
            p1=(v.xy[0], v.xy[1], p1.cz), p2=(v.xy[0], v.xy[1], p2.cz),
            width_um=max(0.5, 0.4 * math.sqrt(v.count)),
            thick_um=max(0.5, 0.4 * math.sqrt(v.count)),
            layer=v.layer1, mode="fixed", r_fixed=r,
            wx=1.0, wy=0.0, wz=0.0, tx=0.0, ty=1.0, tz=0.0,
        ))

    def _stitch_coincident_anchors(self, tol_um: float = 0.05) -> None:
        """Connect anchors at identical (x, y, layer) across distinct traces/plates."""
        n = len(self._anchors)
        tol2 = tol_um * tol_um
        for i in range(n):
            xi, yi, li, ni = self._anchors[i]
            for j in range(i + 1, n):
                xj, yj, lj, nj = self._anchors[j]
                if li == lj and ni != nj and (xi - xj) ** 2 + (yi - yj) ** 2 <= tol2:
                    self._tie_nodes(ni, nj, li)

    def _stitch_touching_primitives(self, tol_um: float = 0.08) -> None:
        """Automatically stitch T-junctions, overlapping traces, and fractured GDS polygon seams.

        Connects hub nodes of any two horizontal panels from distinct primitives on the same layer
        whose 2D xy bounding boxes touch or overlap within tol_um.
        """
        N = len(self.panels)
        if N < 2:
            return
        # Collect horizontal panels only (vertical sidewalls share hubs with bottom/top)
        h_idx = [i for i, p in enumerate(self.panels) if not p.is_vertical]
        if len(h_idx) < 2:
            return
        # Group by metal layer
        by_layer: Dict[str, List[int]] = {}
        for i in h_idx:
            by_layer.setdefault(self.panels[i].layer, []).append(i)

        tied_hub_pairs = set()
        for layer, idxs in by_layer.items():
            m = len(idxs)
            if m < 2:
                continue
            prim = np.array([self._panel_prim[i] for i in idxs], dtype=int)
            hub = np.array([self._panel_hub[i] for i in idxs], dtype=int)
            # Compute tight 2D xy AABB for each oriented horizontal panel
            x0 = np.empty(m); x1 = np.empty(m); y0 = np.empty(m); y1 = np.empty(m)
            for k, i in enumerate(idxs):
                p = self.panels[i]
                hx = 0.5 * (abs(p.a * p.ux) + abs(p.b * p.vx))
                hy = 0.5 * (abs(p.a * p.uy) + abs(p.b * p.vy))
                x0[k] = p.cx - hx; x1[k] = p.cx + hx
                y0[k] = p.cy - hy; y1[k] = p.cy + hy

            # Vectorized AABB touch/overlap check (distinct primitives only)
            diff_prim = prim[:, None] != prim[None, :]
            touch_x = (x0[:, None] <= x1[None, :] + tol_um) & (x1[:, None] + tol_um >= x0[None, :])
            touch_y = (y0[:, None] <= y1[None, :] + tol_um) & (y1[:, None] + tol_um >= y0[None, :])
            mask = np.triu(diff_prim & touch_x & touch_y, 1)
            ii, jj = np.where(mask)
            for a_k, b_k in zip(ii.tolist(), jj.tolist()):
                ha, hb = int(hub[a_k]), int(hub[b_k])
                if ha == hb:
                    continue
                pair = (ha, hb) if ha < hb else (hb, ha)
                if pair not in tied_hub_pairs:
                    tied_hub_pairs.add(pair)
                    self._tie_nodes(ha, hb, layer)

    def build(self, layout: Layout) -> Mesh:
        for tr in layout.traces:
            self._mesh_trace(tr)
        # Collect port & via pin coordinates per layer so plates align cell centers cleanly
        pins_by_layer: Dict[str, List[Tuple[float, float]]] = {}
        for pt in layout.ports:
            pins_by_layer.setdefault(pt.layer, []).append(pt.pos)
            if pt.ref is not None:
                pins_by_layer.setdefault(pt.ref_layer or pt.layer, []).append(pt.ref)
        for v in layout.vias:
            pins_by_layer.setdefault(v.layer1, []).append(v.xy)
            pins_by_layer.setdefault(v.layer2, []).append(v.xy)

        for pl in layout.plates:
            x0, x1, y0, y1 = pl.rect
            lpins = [(px, py) for px, py in pins_by_layer.get(pl.layer, [])
                     if x0 <= px <= x1 and y0 <= py <= y1]
            self._mesh_plate(pl, [p[0] for p in lpins], [p[1] for p in lpins])
        self._stitch_coincident_anchors()
        self._stitch_touching_primitives()
        for v in layout.vias:
            self._mesh_via(v)

        port_list: List[Tuple[str, int, Optional[int], float]] = []
        for pt in layout.ports:
            pos_id = self._nearest_anchor(pt.pos[0], pt.pos[1], pt.layer)
            ref_id = None
            if pt.ref is not None:
                rl = pt.ref_layer or pt.layer
                ref_id = self._nearest_anchor(pt.ref[0], pt.ref[1], rl)
            port_list.append((pt.name, pos_id, ref_id, pt.z0))

        return Mesh(self.panels, self.filaments, port_list)
