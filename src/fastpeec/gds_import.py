"""GDSII import/export for Manhattan and 45-degree planar layouts using gdstk.

Features:
- Imports rectangles, 45-deg rotated strips, and general polygons on mapped conductor layers.
- Automatically clusters dense via-layer polygons into lumped ViaArray primitives.
- Extracts Port definitions from GDS text labels (supports 'P1' or 'P1:ref' / 'P1+'/'P1-').
- Exports Layout objects back to clean GDSII for visualization or third-party EM verification.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .geometry import Layout, Plate, Port, Trace, ViaArray


def _polygon_to_primitive(pts: np.ndarray, layer_name: str, net: str, aspect_thresh: float = 1.5):
    """Classify a single GDS polygon into a Trace (rectangle / 45-deg strip) or Plate(s)."""
    # Remove duplicate closing vertex if present
    if len(pts) > 1 and np.allclose(pts[0], pts[-1], atol=1e-6):
        pts = pts[:-1]

    # Case 1: 4-vertex rectangle (axis-aligned or rotated e.g. 45-deg strip)
    if len(pts) == 4:
        e0 = pts[1] - pts[0]
        e1 = pts[2] - pts[1]
        e2 = pts[3] - pts[2]
        e3 = pts[0] - pts[3]
        l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
        if l0 > 1e-6 and l1 > 1e-6:
            cos_a = abs(float(np.dot(e0, e1)) / (l0 * l1))
            if cos_a < 1e-3 and abs(np.linalg.norm(e2) - l0) < 1e-3 and abs(np.linalg.norm(e3) - l1) < 1e-3:
                # Axis-aligned check
                is_aa = (abs(e0[0]) < 1e-4 or abs(e0[1]) < 1e-4)
                if is_aa and max(l0, l1) / min(l0, l1) < aspect_thresh:
                    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
                    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
                    return [Plate((x0, x1, y0, y1), layer_name, net=net)]
                # Long rectangle (axis-aligned or 45-deg): exact centerline Trace
                if l0 >= l1:
                    p_start = 0.5 * (pts[0] + pts[3])
                    p_end = 0.5 * (pts[1] + pts[2])
                    width = l1
                else:
                    p_start = 0.5 * (pts[0] + pts[1])
                    p_end = 0.5 * (pts[2] + pts[3])
                    width = l0
                return [Trace([(float(p_start[0]), float(p_start[1])),
                               (float(p_end[0]), float(p_end[1]))],
                              width=width, layer=layer_name, net=net)]

    # Case 2: General polygon -> fracture horizontally into non-overlapping axis-aligned boxes
    # using horizontal scanlines through all unique y-vertices (exact for Manhattan polygons;
    # bounding-strip approximation for arbitrary angles).
    ys = np.unique(np.round(pts[:, 1], 5))
    out = []
    n_v = len(pts)
    for y_lo, y_hi in zip(ys[:-1], ys[1:]):
        if y_hi - y_lo < 1e-4:
            continue
        ym = 0.5 * (y_lo + y_hi)
        xs_cross = []
        for k in range(n_v):
            p1, p2 = pts[k], pts[(k + 1) % n_v]
            if (p1[1] <= ym < p2[1]) or (p2[1] <= ym < p1[1]):
                t = (ym - p1[1]) / (p2[1] - p1[1])
                xs_cross.append(float(p1[0] + t * (p2[0] - p1[0])))
        xs_cross.sort()
        for k in range(0, len(xs_cross) - 1, 2):
            x0, x1 = xs_cross[k], xs_cross[k + 1]
            w_box, h_box = x1 - x0, float(y_hi - y_lo)
            if w_box < 1e-4:
                continue
            if max(w_box, h_box) / min(w_box, h_box) >= aspect_thresh:
                if w_box >= h_box:
                    out.append(Trace([(x0, ym), (x1, ym)], width=h_box, layer=layer_name, net=net))
                else:
                    xm = 0.5 * (x0 + x1)
                    out.append(Trace([(xm, float(y_lo)), (xm, float(y_hi))], width=w_box, layer=layer_name, net=net))
            else:
                out.append(Plate((x0, x1, float(y_lo), float(y_hi)), layer_name, net=net))
    return out


def _cluster_vias(centers: List[Tuple[float, float]], tol_um: float) -> List[Tuple[float, float, int]]:
    """Cluster nearby via centroids into lumped (cx, cy, count) ViaArrays."""
    if not centers:
        return []
    pts = np.array(centers, dtype=float)
    visited = np.zeros(len(pts), dtype=bool)
    clusters = []
    tol2 = tol_um * tol_um
    for i in range(len(pts)):
        if visited[i]:
            continue
        q = [i]
        visited[i] = True
        members = []
        while q:
            u = q.pop()
            members.append(u)
            d2 = np.sum((pts - pts[u]) ** 2, axis=1)
            nbrs = np.where((~visited) & (d2 <= tol2))[0]
            for nb in nbrs:
                visited[nb] = True
                q.append(int(nb))
        c = pts[members].mean(axis=0)
        clusters.append((float(c[0]), float(c[1]), len(members)))
    return clusters


def load_gds(
    gds_path: str,
    layer_map: Dict[Tuple[int, int], str],
    via_map: Optional[Dict[Tuple[int, int], Tuple[str, str]]] = None,
    port_layer_map: Optional[Dict[Tuple[int, int], str]] = None,
    ports_override: Optional[List[Port]] = None,
    cell_name: Optional[str] = None,
    via_cluster_um: float = 3.0,
) -> Layout:
    """Import a GDSII file into a Fast-PEEC Layout.

    Args:
        gds_path: Path to .gds file.
        layer_map: Dict[(gds_layer, gds_datatype) -> stackup_conductor_name].
        via_map: Optional Dict[(gds_layer, gds_datatype) -> (layer1, layer2)].
        port_layer_map: Optional Dict[(gds_layer, gds_datatype) -> conductor_name] for GDS text labels.
        ports_override: Optional explicit Port list (takes precedence if provided).
        cell_name: Top cell name (defaults to first top-level cell).
        via_cluster_um: Distance threshold (um) for clustering dense via arrays.
    """
    import gdstk

    lib = gdstk.read_gds(gds_path)
    if cell_name:
        cell = next(c for c in lib.cells if c.name == cell_name)
    else:
        cell = lib.top_level()[0]
    flat = cell.copy("_flat").flatten()

    traces: List[Trace] = []
    plates: List[Plate] = []
    vias: List[ViaArray] = []
    via_centers: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}

    for idx, poly in enumerate(flat.polygons):
        key = (int(poly.layer), int(poly.datatype))
        if key in layer_map:
            lname = layer_map[key]
            prims = _polygon_to_primitive(np.asarray(poly.points, dtype=float), lname, net=f"{lname}_{idx}")
            for pr in prims:
                if isinstance(pr, Trace):
                    traces.append(pr)
                else:
                    plates.append(pr)
        elif via_map and key in via_map:
            pair = via_map[key]
            pts = np.asarray(poly.points, dtype=float)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            via_centers.setdefault(pair, []).append((cx, cy))

    for (l1, l2), centers in via_centers.items():
        for cx, cy, cnt in _cluster_vias(centers, via_cluster_um):
            vias.append(ViaArray((cx, cy), l1, l2, count=cnt))

    # Port extraction from GDS text labels (supports 'P1' for global ref or 'P1' + 'P1:ref' pair)
    ports: List[Port] = []
    if ports_override is not None:
        ports = list(ports_override)
    else:
        pmap = port_layer_map or layer_map
        pos_labels: Dict[str, Tuple[Tuple[float, float], str]] = {}
        ref_labels: Dict[str, Tuple[Tuple[float, float], str]] = {}
        for lbl in flat.labels:
            key = (int(lbl.layer), int(lbl.texttype))
            if key not in pmap:
                continue
            lname = pmap[key]
            txt = lbl.text.strip()
            xy = (float(lbl.origin[0]), float(lbl.origin[1]))
            if txt.endswith(":ref"):
                ref_labels[txt[:-4]] = (xy, lname)
            else:
                pos_labels[txt] = (xy, lname)
        for pname, (pxy, pl) in pos_labels.items():
            if pname in ref_labels:
                rxy, rl = ref_labels[pname]
                ports.append(Port(pname, pxy, pl, ref=rxy, ref_layer=rl))
            else:
                ports.append(Port(pname, pxy, pl))

    return Layout(traces=traces, plates=plates, vias=vias, ports=ports)


def export_layout_to_gds(
    layout: Layout,
    layer_map: Dict[str, Tuple[int, int]],
    gds_path: str,
    via_layer_map: Optional[Dict[Tuple[str, str], Tuple[int, int]]] = None,
    cell_name: str = "TOP",
) -> None:
    """Export a Fast-PEEC Layout to a clean GDSII file (with port text labels)."""
    import gdstk

    lib = gdstk.Library(unit=1e-6, precision=1e-9)
    cell = lib.new_cell(cell_name)

    for tr in layout.traces:
        gl, gd = layer_map[tr.layer]
        for (x1, y1), (x2, y2) in zip(tr.points[:-1], tr.points[1:]):
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 1e-9:
                continue
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            vx, vy = -uy * 0.5 * tr.width, ux * 0.5 * tr.width
            poly = gdstk.Polygon([
                (x1 - vx, y1 - vy), (x2 - vx, y2 - vy),
                (x2 + vx, y2 + vy), (x1 + vx, y1 + vy),
            ], layer=gl, datatype=gd)
            cell.add(poly)

    for pl in layout.plates:
        gl, gd = layer_map[pl.layer]
        x0, x1, y0, y1 = pl.rect
        cell.add(gdstk.rectangle((x0, y0), (x1, y1), layer=gl, datatype=gd))

    if via_layer_map:
        for v in layout.vias:
            vkey = via_layer_map.get((v.layer1, v.layer2)) or via_layer_map.get((v.layer2, v.layer1))
            if vkey:
                gl, gd = vkey
                s = 0.4
                cell.add(gdstk.rectangle((v.xy[0] - s, v.xy[1] - s), (v.xy[0] + s, v.xy[1] + s),
                                         layer=gl, datatype=gd))

    for pt in layout.ports:
        gl, gd = layer_map[pt.layer]
        cell.add(gdstk.Label(pt.name, pt.pos, layer=gl, texttype=gd))
        if pt.ref is not None:
            rgl, rgd = layer_map[pt.ref_layer or pt.layer]
            cell.add(gdstk.Label(f"{pt.name}:ref", pt.ref, layer=rgl, texttype=rgd))

    lib.write_gds(gds_path)
