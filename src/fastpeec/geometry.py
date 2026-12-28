"""Caller-agnostic geometric primitives and explicit N-port definitions (units: um)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


@dataclass
class Trace:
    """Polyline conductor trace on a single metal layer."""
    points: List[Tuple[float, float]]
    width: float
    layer: str
    net: str = "SIG"
    lmax: Optional[float] = None
    n_width: Optional[int] = None   # override transverse subdivisions across width


@dataclass
class Plate:
    """Axis-aligned rectangular conductor plate (x0, x1, y0, y1) on a metal layer."""
    rect: Tuple[float, float, float, float]
    layer: str
    net: str = "PLATE"
    nx: Optional[int] = None
    ny: Optional[int] = None
    pitch: Optional[float] = None


@dataclass
class ViaArray:
    """Vertical via connection between layer1 and layer2 at (x, y)."""
    xy: Tuple[float, float]
    layer1: str
    layer2: str
    count: int = 1
    r_override: Optional[float] = None
    net: str = "VIA"


@dataclass
class Port:
    """Explicit N-port terminal specification.

    If ref is None: single-ended port referenced to global ground (phi=0 / PEC bottom).
    If ref=(rx, ry) and ref_layer is set: explicit local (pos, ref) port terminal pair.
    """
    name: str
    pos: Tuple[float, float]
    layer: str
    ref: Optional[Tuple[float, float]] = None
    ref_layer: Optional[str] = None
    z0: float = 50.0


@dataclass
class Layout:
    """Complete multi-port planar layout for PEEC verification."""
    traces: List[Trace] = field(default_factory=list)
    plates: List[Plate] = field(default_factory=list)
    vias: List[ViaArray] = field(default_factory=list)
    ports: List[Port] = field(default_factory=list)
