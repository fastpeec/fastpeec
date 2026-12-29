"""Fast-PEEC v0.1: 3D surface-panel PEEC engine for multi-port RF/mmWave EM verification."""
import ctypes
import ctypes.util
import glob
import os
import sys

# Prevent OpenBLAS multi-thread thrashing on small dense N<=2000 PEEC matrices (up to 9x slowdown
# on high-core-count CPUs when OPENBLAS_NUM_THREADS is unset). Users can override via env var.
if "OPENBLAS_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _cands = [
        os.path.join(sys.prefix, "lib", "libopenblas.so"),
        os.path.join(sys.prefix, "lib", "libopenblas.so.0"),
        *glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "numpy.libs", "lib*openblas*.so*")),
        *glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "scipy.libs", "lib*openblas*.so*")),
        "libopenblas.so",
        "libopenblas.so.0",
        ctypes.util.find_library("openblas"),
    ]
    _syms = (
        "openblas_set_num_threads",
        "scipy_openblas_set_num_threads",
        "scipy_openblas_set_num_threads64_",
    )
    for _libname in _cands:
        if not _libname:
            continue
        try:
            _lib = ctypes.CDLL(_libname)
            for _sym in _syms:
                if hasattr(_lib, _sym):
                    _fn = getattr(_lib, _sym)
                    _fn.argtypes = [ctypes.c_int]
                    _fn(1)
        except OSError:
            pass

from .stackup import ConductorLayer, DielectricLayer, Stackup, ViaSpec
from .green import LayeredGE
from .kernels import Panel, Filament, build_P, build_Lp, panel_z_planes_um, sibc_impedance
from .geometry import Trace, Plate, ViaArray, Port, Layout
from .mesher import MeshConfig, Mesh, Mesher
from .interp import adaptive_frequency_sample
from .metrics import (
    electrical_size_diagnostic, extract_balun_3port, extract_diff_2port,
    extract_inductor_2port, extract_tline_2port, find_srf_ghz,
)
from .gds_import import export_layout_to_gds, load_gds
from .solver import Solver, SolveResult

__version__ = "0.1.4"

__all__ = [
    "__version__",
    "DielectricLayer", "ConductorLayer", "ViaSpec", "Stackup",
    "LayeredGE",
    "Panel", "Filament", "build_P", "build_Lp", "panel_z_planes_um", "sibc_impedance",
    "Trace", "Plate", "ViaArray", "Port", "Layout",
    "MeshConfig", "Mesh", "Mesher",
    "adaptive_frequency_sample",
    "electrical_size_diagnostic", "extract_balun_3port", "extract_diff_2port",
    "extract_inductor_2port", "extract_tline_2port", "find_srf_ghz",
    "export_layout_to_gds", "load_gds",
    "Solver", "SolveResult",
]
