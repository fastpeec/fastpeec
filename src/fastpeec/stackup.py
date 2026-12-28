"""Clean embedded dielectric/conductor stackup definition (units: um, S/m)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

EPS0 = 8.854187817e-12
MU0 = 4.0 * 3.14159265358979323846e-7


@dataclass(frozen=True)
class DielectricLayer:
    """Contiguous dielectric interval [z_bot, z_top] in um."""
    name: str
    z_bot: float
    z_top: float
    eps_r: float
    tand: float = 0.0
    sigma: float = 0.0  # bulk conductivity S/m (e.g., conductive Si substrate)

    @property
    def thickness(self) -> float:
        return self.z_top - self.z_bot

    def eps_complex(self, freq_hz: float) -> complex:
        w = 2.0 * 3.14159265358979323846 * max(freq_hz, 1.0)
        return EPS0 * self.eps_r * (1.0 - 1j * self.tand) - 1j * (self.sigma / w)


@dataclass(frozen=True)
class ConductorLayer:
    """Conductor embedded in the dielectric stack at [z_bot, z_top] in um."""
    name: str
    z_bot: float
    z_top: float
    sigma: float = 5.8e7        # bulk S/m (ignored when r_sheet is set)
    r_sheet: Optional[float] = None  # Ohms/sq for thin sheet conductors

    @property
    def thickness(self) -> float:
        return self.z_top - self.z_bot

    @property
    def z_center(self) -> float:
        return 0.5 * (self.z_bot + self.z_top)

    @property
    def is_sheet(self) -> bool:
        return self.r_sheet is not None


@dataclass(frozen=True)
class ViaSpec:
    """Via resistance specification connecting layer1 and layer2."""
    name: str
    layer1: str
    layer2: str
    r_per_via: float  # Ohms per single via


@dataclass
class Stackup:
    """Layered dielectric stack with embedded conductors (no dielectric bloat)."""
    dielectrics: List[DielectricLayer]
    conductors: Dict[str, ConductorLayer]
    vias: Dict[tuple, ViaSpec] = field(default_factory=dict)
    bottom_bc: str = "PEC"  # "PEC" (grounded backside) or "OPEN" (air below)

    def __post_init__(self):
        self.dielectrics = sorted(self.dielectrics, key=lambda d: d.z_bot)
        if self.bottom_bc not in ("PEC", "OPEN"):
            raise ValueError(f"bottom_bc must be 'PEC' or 'OPEN', got {self.bottom_bc}")
        for i in range(len(self.dielectrics) - 1):
            gap = abs(self.dielectrics[i + 1].z_bot - self.dielectrics[i].z_top)
            if gap > 1e-6:
                raise ValueError(
                    f"Non-contiguous dielectrics between {self.dielectrics[i].name} "
                    f"and {self.dielectrics[i + 1].name} (gap={gap} um)"
                )

    @property
    def z_min(self) -> float:
        return self.dielectrics[0].z_bot if self.dielectrics else 0.0

    @property
    def z_max(self) -> float:
        return self.dielectrics[-1].z_top if self.dielectrics else 0.0

    def eps_at(self, z_um: float, freq_hz: float) -> complex:
        for d in self.dielectrics:
            if d.z_bot - 1e-9 <= z_um <= d.z_top + 1e-9:
                return d.eps_complex(freq_hz)
        return EPS0 + 0j

    def via_resistance(self, layer1: str, layer2: str, count: int = 1) -> float:
        spec = self.vias.get((layer1, layer2)) or self.vias.get((layer2, layer1))
        r1 = spec.r_per_via if spec else 1.0
        return r1 / max(count, 1)

    def to_json(self, path: str) -> None:
        data = {
            "bottom_bc": self.bottom_bc,
            "dielectrics": [d.__dict__ for d in self.dielectrics],
            "conductors": {k: v.__dict__ for k, v in self.conductors.items()},
            "vias": [v.__dict__ for v in self.vias.values()],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Stackup":
        with open(path) as f:
            data = json.load(f)
        diels = [DielectricLayer(**d) for d in data["dielectrics"]]
        conds = {k: ConductorLayer(**v) for k, v in data["conductors"].items()}
        vias = {}
        for v in data.get("vias", []):
            vs = ViaSpec(**v)
            vias[(vs.layer1, vs.layer2)] = vs
        return cls(diels, conds, vias, bottom_bc=data.get("bottom_bc", "PEC"))

    # -- Open/analytical factory presets -----------------------------------

    @classmethod
    def homogeneous(cls, eps_r: float = 1.0, tand: float = 0.0,
                    conductors: Optional[Dict[str, ConductorLayer]] = None,
                    bottom_bc: str = "OPEN", thickness_um: float = 1000.0) -> "Stackup":
        diels = [DielectricLayer("MED", 0.0, thickness_um, eps_r=eps_r, tand=tand)]
        if conductors is None:
            conductors = {
                "M1": ConductorLayer("M1", 500.0, 501.0, sigma=5.8e7),
                "M2": ConductorLayer("M2", 502.0, 503.0, sigma=5.8e7),
            }
        return cls(diels, conductors, bottom_bc=bottom_bc)

    @classmethod
    def microstrip(cls, h_um: float = 10.0, eps_r: float = 4.0,
                   t_um: float = 1.0, sigma: float = 5.8e7,
                   tand: float = 0.0) -> "Stackup":
        """Canonical microstrip: PEC ground at z=0, dielectric [0, h_um], air above."""
        diels = [DielectricLayer("SUB", 0.0, h_um, eps_r=eps_r, tand=tand)]
        conds = {
            "SIG": ConductorLayer("SIG", h_um, h_um + t_um, sigma=sigma),
        }
        return cls(diels, conds, bottom_bc="PEC")

    @classmethod
    def ihp_sg13g2_open(cls) -> "Stackup":
        """Publicly documented open-source IHP SG13G2 130nm SiGe BiCMOS BEOL stackup.
        Ref: IHP-Open-PDK sg13g2_tech / openEMS public documentation (um, S/m)."""
        # Substrate 200 um (50 Ohm-cm -> sigma=2.0 S/m, eps_r=11.9) + oxide BEOL
        sub_h = 200.0
        diels = [
            DielectricLayer("SUB", 0.0, sub_h, eps_r=11.9, sigma=2.0),
            DielectricLayer("EPI_OX", sub_h, sub_h + 0.64, eps_r=4.1, tand=0.002),
            DielectricLayer("IMD1_5", sub_h + 0.64, sub_h + 6.42, eps_r=4.1, tand=0.002),
            DielectricLayer("IMD_TM1", sub_h + 6.42, sub_h + 11.22, eps_r=4.1, tand=0.002),
            DielectricLayer("IMD_TM2", sub_h + 11.22, sub_h + 14.22, eps_r=4.1, tand=0.002),
            DielectricLayer("PASS", sub_h + 14.22, sub_h + 15.72, eps_r=6.6, tand=0.004),
        ]
        conds = {
            "Metal1": ConductorLayer("Metal1", sub_h + 0.64, sub_h + 1.06, sigma=2.16e7),
            "Metal2": ConductorLayer("Metal2", sub_h + 1.60, sub_h + 2.09, sigma=2.32e7),
            "Metal3": ConductorLayer("Metal3", sub_h + 2.63, sub_h + 3.12, sigma=2.32e7),
            "Metal4": ConductorLayer("Metal4", sub_h + 3.66, sub_h + 4.15, sigma=2.32e7),
            "Metal5": ConductorLayer("Metal5", sub_h + 4.69, sub_h + 5.18, sigma=2.32e7),
            "TopMetal1": ConductorLayer("TopMetal1", sub_h + 6.42, sub_h + 8.42, sigma=2.78e7),
            "TopMetal2": ConductorLayer("TopMetal2", sub_h + 11.22, sub_h + 14.22, sigma=3.03e7),
        }
        vias = {
            ("TopMetal1", "TopMetal2"): ViaSpec("TopVia2", "TopMetal1", "TopMetal2", 1.1),
            ("Metal5", "TopMetal1"): ViaSpec("TopVia1", "Metal5", "TopMetal1", 2.2),
            ("Metal1", "Metal2"): ViaSpec("Via1", "Metal1", "Metal2", 9.0),
        }
        return cls(diels, conds, vias, bottom_bc="PEC")
