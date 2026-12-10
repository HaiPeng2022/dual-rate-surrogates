# -*- coding: utf-8 -*-
"""
Shared ONNX server for a three-material Abaqus UMAT (I/O fix, 8 cores).

Material routing
----------------
MAT0 / resin   : handled in Fortran; no Python request.
MAT1 / code C  : carbon-fibre/epoxy micro-RVE.
MAT2 / code A  : para-aramid-fibre/epoxy micro-RVE.

Both fibre systems use the SAME ONNX model and scalers.  The ONNX conditioning
vectors contain constituent-level properties (pure fibre + matrix + fibre
volume fraction).  They do NOT contain the homogenised tow constants.

The material-specific axial tensile failure check is independent of the ONNX
conditioning strengths.  It is calibrated from the uploaded homogenised
micro-RVE tensile curves:

  carbon RVE peak:  eps11 = 0.0183838, sigma11 = 3522.617707 MPa
  aramid RVE peak:  eps11 = 0.0334250, sigma11 = 2314.367368 MPa

Request payload (16 values)
---------------------------
material_id, six local maximum-envelope strains,
nine current/fallback homogenised engineering constants.

Response payload (10 values)
----------------------------
E1, E2, E3, G12, G13, G23, nu12, nu13, nu23,
material-specific axial tensile failure index.

The failure index is

  max(eps11 / eps11_peak, sigma11_pred / sigma11_peak)

for positive local axial strain.  If the ONNX bundle has only nine outputs and
therefore does not supply stress, the strain ratio alone is used.  Compression
failure is deliberately NOT added because no compression RVE curve was
provided.
"""

from __future__ import annotations

import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import onnxruntime as ort


# =============================================================================
# 1. Paths
# =============================================================================
ALG_DIR =  r"C:\paper\paperThree\V20\67_hf_proxy_grouped_split_retrain_20260819"
MODEL_PATH = os.path.join(ALG_DIR, "model.onnx")
INPUT_SCALER_PATH = os.path.join(ALG_DIR, "input_scaler.pkl")
OUTPUT_SCALER_PATH = os.path.join(ALG_DIR, "output_scaler.pkl")

RAM_DRIVE = r"R:"
DATA_DIR = os.path.join(RAM_DRIVE, "UMAT_Data")
REQ_DIR = os.path.join(DATA_DIR, "Requests")
RES_DIR = os.path.join(DATA_DIR, "Responses")

os.makedirs(REQ_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)


# =============================================================================
# 2. Workstation/server settings
# =============================================================================
# Fixed allocation for the 48-core workstation requested here:
#   Abaqus solver       : 32 logical CPUs (IDs 0-31, via launcher)
#   Python/ONNX service :  8 logical CPUs (IDs 32-39)
#   Reserved for system :  8 logical CPUs (IDs 40-47)
#
# Eight worker threads each run a single-thread ONNX call.  This mirrors the
# low-latency protocol in test.zip and avoids the former 4096-request serial
# fallback when the ONNX model has a static batch dimension of one.
CPU_COUNT = os.cpu_count() or 8
IO_WORKERS = 8
ORT_INTRA_OP_THREADS = 1
ORT_INTER_OP_THREADS = 1
MAX_SCAN_BATCH = 256
IDLE_SLEEP_SECONDS = 5.0e-4
STATS_INTERVAL_SECONDS = 10.0
INCOMPLETE_REQUEST_GRACE_SECONDS = 2.0
STALE_REQUEST_SECONDS = 120.0
STALE_RESPONSE_SECONDS = 30.0
CLEANUP_INTERVAL_SECONDS = 10.0

# Optional hard affinity for the Python process.  It uses only the Python
# standard library and is effective on Windows systems with <=64 logical CPUs
# in one processor group.  Set False if the workstation uses a different CPU
# numbering/topology.
PIN_PYTHON_PROCESS = True
PYTHON_CPU_IDS = tuple(range(32, 40))


def configure_python_affinity() -> None:
    if not PIN_PYTHON_PROCESS or os.name != "nt":
        return
    valid_ids = [cpu for cpu in PYTHON_CPU_IDS if 0 <= cpu < CPU_COUNT and cpu < 64]
    if len(valid_ids) != 8:
        print(
            ">>> Affinity not applied: expected CPU IDs 32-39, available CPUs=%d"
            % CPU_COUNT
        )
        return
    try:
        import ctypes
        from ctypes import wintypes

        mask = 0
        for cpu in valid_ids:
            mask |= 1 << cpu
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if not kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask)):
            raise OSError(ctypes.get_last_error(), "SetProcessAffinityMask failed")
        print(">>> Python affinity: logical CPUs %s" % (valid_ids,))
    except Exception as exc:
        print(">>> WARNING: Python affinity was not applied: %r" % (exc,))

# Use both the uploaded peak strain and, when available, the ONNX-predicted
# homogenised sigma11 divided by the uploaded RVE peak strength.
USE_RVE_TENSILE_FAILURE = True

# Audited axial strain range of the current shared surrogate database.  This is
# a diagnostic limit only: the runtime does not silently clamp the material
# state.  Aramid requests above this value are explicit model extrapolation.
MODEL_AXIAL_STRAIN_ABS_LIMIT = 0.020


# =============================================================================
# 3. Constituent-level ONNX conditioning vectors
# =============================================================================
# Feature order before the six local strain values (18 entries):
# [Vf,
#  E1f,E2f,E3f,nu12f,nu13f,nu23f,G12f,G13f,G23f,Xtf,Xcf,
#  Em,nu_m,sy0,H,Tm,Cm]
# Total model input width = 18 + 6 = 24.

# Keep this equal to the fibre volume fraction actually used to generate the
# micro-RVE training/input geometry.  The current declared project value is
# 0.7345.  The --check command prints a consistency warning because the newly
# supplied PBC E1 values imply a larger apparent longitudinal Vf under a simple
# Voigt check; the server never changes this value silently.
MICRO_FIBRE_VOLUME_FRACTION = 0.7345

# Matrix features are kept unchanged from the supplied server/model convention.
MATRIX_FEATURES = np.array(
    [3500.0, 0.35, 75.0, 1096.0, 80.0, 241.0], dtype=np.float64
)

# Pure carbon-fibre properties used only as ONNX input features.
CARBON_FIBRE_11 = np.array(
    [
        230000.0, 16000.0, 16000.0,
        0.30, 0.30, 0.31,
        27000.0, 27000.0, 6106.870229,
        4900.0, 2100.0,
    ],
    dtype=np.float64,
)

# Pure para-aramid-fibre properties used only as ONNX input features.
# nu12=nu13=0.36 is the corrected project value; the former 0.60 is not used.
ARAMID_FIBRE_11 = np.array(
    [
        84620.0, 1340.0, 1340.0,
        0.36, 0.36, 0.24,
        24400.0, 24400.0, 540.322581,
        3000.0, 680.0,
    ],
    dtype=np.float64,
)

CARBON_FRONT_18 = np.concatenate(
    (
        np.array([MICRO_FIBRE_VOLUME_FRACTION], dtype=np.float64),
        CARBON_FIBRE_11,
        MATRIX_FEATURES,
    )
)
ARAMID_FRONT_18 = np.concatenate(
    (
        np.array([MICRO_FIBRE_VOLUME_FRACTION], dtype=np.float64),
        ARAMID_FIBRE_11,
        MATRIX_FEATURES,
    )
)

assert CARBON_FRONT_18.size == 18
assert ARAMID_FRONT_18.size == 18


# =============================================================================
# 4. Uploaded homogenised PBC constants and tensile curves
# =============================================================================
# Order used by Fortran and the server:
# E1, E2, E3, G12, G13, G23, nu12, nu13, nu23
# G13 is the G31 value shown by the PBC property tool.
CARBON_PBC_9 = np.array(
    [195500.0, 12220.0, 12230.0, 11200.0, 11540.0, 4480.0,
     0.31, 0.31, 0.36],
    dtype=np.float64,
)
ARAMID_PBC_9 = np.array(
    [72260.0, 1570.0, 1571.0, 10700.0, 11000.0, 611.8,
     0.36, 0.36, 0.28],
    dtype=np.float64,
)

# Curves copied from the uploaded workbook.  They are embedded so that the
# runtime does not depend on Excel and cannot fail because a workbook is moved.
CARBON_RVE_STRAIN = np.array(
    [0.0, 0.00044, 0.00088, 0.00154, 0.00253, 0.004015,
     0.0062425, 0.00958375, 0.0139837, 0.0183838, 0.022],
    dtype=np.float64,
)
CARBON_RVE_STRESS = np.array(
    [0.0, 85.98019687653358, 171.87696660027134,
     300.56580352761176, 493.25077220634506,
     781.4901417395571, 1212.092607026356,
     1854.0631044138447, 2692.3385583557056,
     3522.617707341012, 2137.3285990589184],
    dtype=np.float64,
)
ARAMID_RVE_STRAIN = np.array(
    [0.0, 0.0008, 0.0016, 0.0028, 0.0046, 0.0073,
     0.01135, 0.017425, 0.025425, 0.033425, 0.04],
    dtype=np.float64,
)
ARAMID_RVE_STRESS = np.array(
    [0.0, 57.75554978205017, 115.39909355965474,
     201.6541092924569, 330.5649375018042,
     522.8832885886666, 809.012441904102,
     1233.001356773765, 1780.3123466412633,
     2314.3673681475707, 1398.4353800409917],
    dtype=np.float64,
)


def _curve_peak(strain: np.ndarray, stress: np.ndarray) -> Tuple[float, float]:
    idx = int(np.argmax(stress))
    return float(strain[idx]), float(stress[idx])


CARBON_PEAK_STRAIN, CARBON_TENSILE_STRENGTH = _curve_peak(
    CARBON_RVE_STRAIN, CARBON_RVE_STRESS
)
ARAMID_PEAK_STRAIN, ARAMID_TENSILE_STRENGTH = _curve_peak(
    ARAMID_RVE_STRAIN, ARAMID_RVE_STRESS
)

MATERIAL_ID_BY_CODE = {"C": 1, "A": 2}
FRONT_BY_CODE = {"C": CARBON_FRONT_18, "A": ARAMID_FRONT_18}
PBC_BY_CODE = {"C": CARBON_PBC_9, "A": ARAMID_PBC_9}
PEAK_STRAIN_BY_CODE = {"C": CARBON_PEAK_STRAIN, "A": ARAMID_PEAK_STRAIN}
TENSILE_STRENGTH_BY_CODE = {
    "C": CARBON_TENSILE_STRENGTH,
    "A": ARAMID_TENSILE_STRENGTH,
}


# =============================================================================
# 5. Engineering-constant validation
# =============================================================================
def valid_engineering_constants(params: np.ndarray) -> bool:
    """Check size, finiteness, positive moduli and compliance positive-definiteness."""
    p = np.asarray(params, dtype=np.float64).reshape(-1)
    if p.size != 9 or not np.isfinite(p).all():
        return False

    e1, e2, e3, g12, g13, g23, nu12, nu13, nu23 = p
    moduli = np.array([e1, e2, e3, g12, g13, g23], dtype=np.float64)
    if np.any(moduli <= 1.0e-6) or np.any(moduli >= 1.0e8):
        return False
    if max(abs(nu12), abs(nu13), abs(nu23)) >= 0.95:
        return False

    compliance = np.zeros((6, 6), dtype=np.float64)
    compliance[0, 0] = 1.0 / e1
    compliance[1, 1] = 1.0 / e2
    compliance[2, 2] = 1.0 / e3
    compliance[0, 1] = compliance[1, 0] = -nu12 / e1
    compliance[0, 2] = compliance[2, 0] = -nu13 / e1
    compliance[1, 2] = compliance[2, 1] = -nu23 / e2
    compliance[3, 3] = 1.0 / g12
    compliance[4, 4] = 1.0 / g13
    compliance[5, 5] = 1.0 / g23

    try:
        return bool(np.min(np.linalg.eigvalsh(compliance)) > 1.0e-14)
    except np.linalg.LinAlgError:
        return False


def safe_fallback(code: str, candidate: np.ndarray) -> np.ndarray:
    candidate = np.asarray(candidate, dtype=np.float64).reshape(-1)
    if valid_engineering_constants(candidate):
        return candidate.copy()
    return PBC_BY_CODE[code].copy()


# =============================================================================
# 6. One shared ONNX runtime
# =============================================================================
class SharedSurrogateRuntime:
    def __init__(self) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = ORT_INTRA_OP_THREADS
        opts.inter_op_num_threads = ORT_INTER_OP_THREADS
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass

        self.session = ort.InferenceSession(
            MODEL_PATH,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_scaler = joblib.load(INPUT_SCALER_PATH)
        self.output_scaler = joblib.load(OUTPUT_SCALER_PATH)
        self.batch_supported = True

        n_in = getattr(self.input_scaler, "n_features_in_", None)
        if n_in is not None and int(n_in) != 24:
            raise ValueError(
                "Input scaler expects %s features; server supplies 24." % n_in
            )

        model_shape = self.session.get_inputs()[0].shape
        if model_shape and model_shape[-1] not in (24, "24", None):
            raise ValueError(
                "ONNX input shape is %s; expected (*, 24)." % (model_shape,)
            )

        print(">>> Shared ONNX bundle loaded once")
        print("    model : %s" % MODEL_PATH)
        print("    input : %s" % INPUT_SCALER_PATH)
        print("    output: %s" % OUTPUT_SCALER_PATH)
        print("    shape : %s" % (model_shape,))
        self._print_conditioning_diagnostics()

    def _print_conditioning_diagnostics(self) -> None:
        for code in ("C", "A"):
            probe = np.concatenate((FRONT_BY_CODE[code], np.zeros(6))).reshape(1, -1)
            try:
                scaled = self.input_scaler.transform(probe)
                max_abs = float(np.max(np.abs(scaled)))
                print("    %s max |scaled zero-strain input| = %.3f" % (code, max_abs))
                if max_abs > 6.0:
                    print(
                        "    WARNING: %s constituent vector is far from the scaler centre; "
                        "verify the shared model training domain." % code
                    )
            except Exception as exc:
                print("    %s scaler diagnostic unavailable: %r" % (code, exc))

    @staticmethod
    def _extract_outputs(raw_output: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return homogenised stress (NaN if unavailable) and nine constants."""
        out = np.asarray(raw_output, dtype=np.float64)
        if out.ndim == 1:
            out = out.reshape(1, -1)
        if out.shape[1] == 9:
            stress = np.full((out.shape[0], 6), np.nan, dtype=np.float64)
            return stress, out
        if out.shape[1] >= 15:
            return out[:, 0:6], out[:, 6:15]
        raise ValueError("Unexpected inverse-scaled output shape: %s" % (out.shape,))

    def _infer_model_inputs(
        self, model_inputs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        model_inputs = np.asarray(model_inputs, dtype=np.float64).reshape(-1, 24)
        scaled = self.input_scaler.transform(model_inputs)
        ort_inputs = {self.input_name: scaled.astype(np.float32, copy=False)}
        output_scaled = self.session.run(None, ort_inputs)[0]
        output_scaled = np.asarray(output_scaled)
        if output_scaled.ndim == 1:
            output_scaled = output_scaled.reshape(1, -1)
        output = self.output_scaler.inverse_transform(output_scaled)
        return self._extract_outputs(output)

    def _failure_index(
        self,
        code: str,
        strain: np.ndarray,
        predicted_stress: np.ndarray,
    ) -> float:
        """Material-specific tensile failure index from the uploaded RVE data."""
        if not USE_RVE_TENSILE_FAILURE:
            return 0.0

        eps11 = float(strain[0])
        if not np.isfinite(eps11) or eps11 <= 0.0:
            # No compression threshold is invented from tensile-only data.
            return 0.0

        strain_index = eps11 / PEAK_STRAIN_BY_CODE[code]
        stress_index = 0.0
        if predicted_stress.size >= 1 and np.isfinite(predicted_stress[0]):
            stress_index = max(float(predicted_stress[0]), 0.0) / TENSILE_STRENGTH_BY_CODE[code]

        value = max(strain_index, stress_index)
        if not np.isfinite(value):
            return max(strain_index, 0.0)
        return max(value, 0.0)

    def predict_records(
        self,
        codes: List[str],
        strains: np.ndarray,
        fallbacks: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Predict both materials using one shared model."""
        strains = np.asarray(strains, dtype=np.float64).reshape(-1, 6)
        fallbacks = np.asarray(fallbacks, dtype=np.float64).reshape(-1, 9)
        n = len(codes)
        if strains.shape[0] != n or fallbacks.shape[0] != n:
            raise ValueError("codes/strains/fallbacks length mismatch")

        safe = np.vstack([safe_fallback(codes[i], fallbacks[i]) for i in range(n)])
        fronts = np.vstack([FRONT_BY_CODE[code] for code in codes])
        model_inputs = np.concatenate((fronts, strains), axis=1)
        if model_inputs.shape != (n, 24):
            raise ValueError(
                "Built input shape is %s, expected (%d, 24)"
                % (model_inputs.shape, n)
            )

        predictions = safe.copy()
        predicted_stresses = np.full((n, 6), np.nan, dtype=np.float64)
        inference_failure_mask = np.zeros(n, dtype=bool)
        invalid_output_mask = np.zeros(n, dtype=bool)

        try:
            if not self.batch_supported:
                raise RuntimeError("static-batch model")
            stress_batch, constant_batch = self._infer_model_inputs(model_inputs)
        except Exception:
            self.batch_supported = False
            stress_rows = []
            constant_rows = []
            for idx in range(n):
                try:
                    stress_row, constant_row = self._infer_model_inputs(
                        model_inputs[idx:idx + 1]
                    )
                    stress_rows.append(stress_row[0])
                    constant_rows.append(constant_row[0])
                except Exception:
                    stress_rows.append(np.full(6, np.nan, dtype=np.float64))
                    constant_rows.append(safe[idx])
                    inference_failure_mask[idx] = True
            stress_batch = np.vstack(stress_rows)
            constant_batch = np.vstack(constant_rows)

        for idx in range(n):
            candidate = constant_batch[idx]
            if inference_failure_mask[idx]:
                predictions[idx] = safe[idx]
            elif valid_engineering_constants(candidate):
                predictions[idx] = candidate
                predicted_stresses[idx] = stress_batch[idx]
            else:
                predictions[idx] = safe[idx]
                invalid_output_mask[idx] = True

        failure_indices = np.array(
            [
                self._failure_index(codes[i], strains[i], predicted_stresses[i])
                for i in range(n)
            ],
            dtype=np.float64,
        )

        fallback_mask = inference_failure_mask | invalid_output_mask
        return predictions, failure_indices, fallback_mask, invalid_output_mask

    def print_zero_strain_predictions(self) -> None:
        model_inputs = np.vstack(
            [
                np.concatenate((CARBON_FRONT_18, np.zeros(6))),
                np.concatenate((ARAMID_FRONT_18, np.zeros(6))),
            ]
        )
        stress, constants = self._infer_model_inputs(model_inputs)
        print("\n>>> Zero-strain shared-model predictions")
        print("    constant order: E1 E2 E3 G12 G13 G23 nu12 nu13 nu23")
        for idx, code in enumerate(("C", "A")):
            print("    %s predicted: %s" % (code, constants[idx]))
            print("    %s PBC init : %s" % (code, PBC_BY_CODE[code]))
            rel_e1 = abs(constants[idx, 0] - PBC_BY_CODE[code][0]) / PBC_BY_CODE[code][0]
            print("    %s E1 relative difference: %.3f%%" % (code, 100.0 * rel_e1))
            if rel_e1 > 0.10:
                print(
                    "    WARNING: %s ONNX zero-strain E1 differs from the supplied PBC E1 "
                    "by more than 10%%.  Verify Vf and constituent inputs." % code
                )
            if np.isfinite(stress[idx]).any():
                print("    %s predicted stress at zero strain: %s" % (code, stress[idx]))


# =============================================================================
# 7. Low-latency file protocol
# =============================================================================
class RequestRecord:
    __slots__ = (
        "entry_path", "filename", "material_code", "material_id",
        "strain", "fallback", "element_id",
    )

    def __init__(
        self,
        entry_path: str,
        filename: str,
        material_code: str,
        material_id: int,
        strain: np.ndarray,
        fallback: np.ndarray,
        element_id: int,
    ) -> None:
        self.entry_path = entry_path
        self.filename = filename
        self.material_code = material_code
        self.material_id = material_id
        self.strain = strain
        self.fallback = fallback
        self.element_id = element_id


def _file_age_seconds(path: str) -> float:
    try:
        return max(0.0, time.time() - os.path.getmtime(path))
    except OSError:
        return 0.0


def _remove_quietly(path: str) -> bool:
    try:
        os.remove(path)
        return True
    except OSError:
        return False


def parse_request_file(entry: os.DirEntry) -> Optional[RequestRecord]:
    """Read one complete 16-value request.

    Fortran creates the directory entry before the WRITE/CLOSE finishes.  A
    zero-byte request is therefore retried briefly, never interpreted as a
    material state, and removed only if it remains incomplete for two seconds.
    """
    filename = entry.name
    parts = filename.split("_")
    # req_C_step_inc_elem_npt_call_tick.txt
    if len(parts) < 8 or parts[0] != "req":
        return None

    code = parts[1].upper()
    if code not in MATERIAL_ID_BY_CODE:
        return None

    try:
        element_id = int(parts[4])
    except Exception:
        element_id = -1

    content = ""
    for _ in range(6):
        try:
            if os.path.getsize(entry.path) > 0:
                with open(entry.path, "r", encoding="ascii", errors="strict") as handle:
                    content = handle.read().strip()
                if content:
                    break
        except (OSError, UnicodeError):
            pass
        time.sleep(5.0e-4)

    if not content:
        if _file_age_seconds(entry.path) >= INCOMPLETE_REQUEST_GRACE_SECONDS:
            _remove_quietly(entry.path)
        return None

    values = np.fromstring(content.replace(",", " "), sep=" ", dtype=np.float64)
    if values.size != 16 or not np.isfinite(values).all():
        if _file_age_seconds(entry.path) >= INCOMPLETE_REQUEST_GRACE_SECONDS:
            _remove_quietly(entry.path)
        return None

    material_id = int(round(values[0]))
    if material_id != MATERIAL_ID_BY_CODE[code]:
        # A persistent material-ID mismatch is unsafe; discard the request so
        # Fortran falls back to its current material-specific constants.
        if _file_age_seconds(entry.path) >= INCOMPLETE_REQUEST_GRACE_SECONDS:
            _remove_quietly(entry.path)
        return None

    return RequestRecord(
        entry.path,
        filename,
        code,
        material_id,
        values[1:7].copy(),
        values[7:16].copy(),
        element_id,
    )


def write_response_file(
    record: RequestRecord,
    params: np.ndarray,
    failure_index: float,
) -> bool:
    """Atomically publish a response only while its request is still active."""
    # Fortran removes the request on its 60 s timeout.  Do not create a late
    # orphan response after that cancellation.
    if not os.path.exists(record.entry_path):
        return True

    res_filename = "res_" + record.filename[len("req_"):]
    res_path = os.path.join(RES_DIR, res_filename)
    tmp_path = res_path + ".tmp.%d.%d" % (os.getpid(), threading.get_ident())

    payload = np.concatenate(
        (np.asarray(params, dtype=np.float64).reshape(9),
         np.array([failure_index], dtype=np.float64))
    )
    output_text = " ".join("%.12e" % float(x) for x in payload)

    try:
        with open(tmp_path, "w", encoding="ascii", newline="") as handle:
            handle.write(output_text)
        # Recheck after inference/write: a timed-out Fortran caller may have
        # cancelled the request while this worker was running.
        if not os.path.exists(record.entry_path):
            _remove_quietly(tmp_path)
            return True
        os.replace(tmp_path, res_path)
    except OSError:
        _remove_quietly(tmp_path)
        return False

    _remove_quietly(record.entry_path)
    return True


def cleanup_protocol_files(remove_all: bool = False) -> Tuple[int, int]:
    """Remove cancelled/stale protocol files; optionally purge before a job."""
    now = time.time()
    removed_req = 0
    removed_res = 0

    for directory, kind in ((REQ_DIR, "req"), (RES_DIR, "res")):
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue

        for entry in entries:
            name = entry.name
            if not (
                name.startswith(kind + "_")
                or ".tmp." in name
                or name.endswith(".tmp")
            ):
                continue

            remove = remove_all
            if not remove:
                try:
                    age = now - entry.stat().st_mtime
                except OSError:
                    continue
                limit = STALE_REQUEST_SECONDS if kind == "req" else STALE_RESPONSE_SECONDS
                if ".tmp." in name or name.endswith(".tmp"):
                    limit = STALE_RESPONSE_SECONDS
                remove = age >= limit

            if remove and _remove_quietly(entry.path):
                if kind == "req":
                    removed_req += 1
                else:
                    removed_res += 1

    return removed_req, removed_res


# =============================================================================
# 8. Shared-model two-fibre server: eight low-latency workers
# =============================================================================
class SharedModelTwoFibreServer:
    def __init__(self) -> None:
        print(">>> Initialising RVE-calibrated one-model/two-fibre server")
        print("    MAT1/C = carbon-fibre/epoxy")
        print("    MAT2/A = para-aramid-fibre/epoxy")
        print("    ONNX inputs use pure-fibre constituent properties")
        print("    Failure check uses uploaded homogenised RVE tensile peaks")
        print(
            "    CPU=%d, workers=%d, ORT intra=%d, max scan=%d"
            % (CPU_COUNT, IO_WORKERS, ORT_INTRA_OP_THREADS, MAX_SCAN_BATCH)
        )

        self.runtime = SharedSurrogateRuntime()
        self.pool = ThreadPoolExecutor(max_workers=IO_WORKERS)
        self.stats_lock = threading.Lock()
        self.processed: Dict[str, int] = {"C": 0, "A": 0}
        self.fallback: Dict[str, int] = {"C": 0, "A": 0}
        self.invalid: Dict[str, int] = {"C": 0, "A": 0}
        self.failure_hits: Dict[str, int] = {"C": 0, "A": 0}
        self.write_failures = 0
        self.cancelled = 0
        self.last_stats_time = time.time()
        self.last_cleanup_time = 0.0
        print(">>> Server ready")

    def _scan(self) -> List[os.DirEntry]:
        candidates = []
        try:
            with os.scandir(REQ_DIR) as iterator:
                for entry in iterator:
                    if not (entry.name.startswith("req_") and entry.name.endswith(".txt")):
                        continue
                    try:
                        stat = entry.stat()
                    except OSError:
                        continue
                    if stat.st_size <= 0:
                        if time.time() - stat.st_mtime >= INCOMPLETE_REQUEST_GRACE_SECONDS:
                            _remove_quietly(entry.path)
                        continue
                    candidates.append((stat.st_mtime_ns, entry))
        except OSError:
            return []

        # Oldest first prevents starvation when 32 Abaqus threads continuously
        # create new requests.
        candidates.sort(key=lambda item: item[0])
        return [entry for _, entry in candidates[:MAX_SCAN_BATCH]]

    def _update_stats(
        self,
        code: str,
        failure_index: float,
        fallback: bool,
        invalid: bool,
        write_ok: bool,
    ) -> None:
        with self.stats_lock:
            self.processed[code] += 1
            if failure_index >= 1.0:
                self.failure_hits[code] += 1
            if fallback:
                self.fallback[code] += 1
            if invalid:
                self.invalid[code] += 1
            if not write_ok:
                self.write_failures += 1

    def _process_entry(self, entry: os.DirEntry) -> bool:
        record = parse_request_file(entry)
        if record is None:
            return False

        code = record.material_code
        try:
            params, failure_indices, fallback_mask, invalid_mask = (
                self.runtime.predict_records(
                    [code],
                    record.strain.reshape(1, 6),
                    record.fallback.reshape(1, 9),
                )
            )
            predicted = params[0]
            failure_index = float(failure_indices[0])
            used_fallback = bool(fallback_mask[0])
            invalid = bool(invalid_mask[0])
        except Exception:
            # A request-local failure must not stop the server.  Preserve the
            # material-specific Fortran/PBC constants and use the uploaded RVE
            # peak strain for the tensile index.
            predicted = safe_fallback(code, record.fallback)
            eps11 = max(float(record.strain[0]), 0.0)
            failure_index = eps11 / PEAK_STRAIN_BY_CODE[code]
            used_fallback = True
            invalid = True

        existed_before_write = os.path.exists(record.entry_path)
        write_ok = write_response_file(record, predicted, failure_index)
        if not existed_before_write:
            with self.stats_lock:
                self.cancelled += 1
        self._update_stats(code, failure_index, used_fallback, invalid, write_ok)
        return write_ok

    def _print_stats(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last_stats_time < STATS_INTERVAL_SECONDS:
            return
        self.last_stats_time = now
        with self.stats_lock:
            print(
                ">>> Stats | C=%d (fail=%d, fallback=%d, invalid=%d) | "
                "A=%d (fail=%d, fallback=%d, invalid=%d) | "
                "write_fail=%d cancelled=%d"
                % (
                    self.processed["C"], self.failure_hits["C"],
                    self.fallback["C"], self.invalid["C"],
                    self.processed["A"], self.failure_hits["A"],
                    self.fallback["A"], self.invalid["A"],
                    self.write_failures, self.cancelled,
                )
            )

    def run(self) -> None:
        print(">>> Listening: %s" % REQ_DIR)
        while True:
            now = time.time()
            if now - self.last_cleanup_time >= CLEANUP_INTERVAL_SECONDS:
                self.last_cleanup_time = now
                cleanup_protocol_files(remove_all=False)

            entries = self._scan()
            if not entries:
                self._print_stats()
                time.sleep(IDLE_SLEEP_SECONDS)
                continue

            # The entire scan batch is handled by eight workers.  Each ONNX
            # call has intra_op_num_threads=1, so the service is capped to the
            # eight CPUs assigned to this process and never enters the former
            # one-thread loop over thousands of static-batch requests.
            list(self.pool.map(self._process_entry, entries))
            self._print_stats()


# =============================================================================
# 9. Diagnostics
# =============================================================================
def print_material_summary() -> None:
    np.set_printoptions(precision=8, suppress=True)
    print("Carbon pure-fibre 11:")
    print(CARBON_FIBRE_11)
    print("Aramid pure-fibre 11:")
    print(ARAMID_FIBRE_11)
    print("Carbon PBC 9:")
    print(CARBON_PBC_9)
    print("Aramid PBC 9:")
    print(ARAMID_PBC_9)
    print(
        "Carbon RVE peak: eps11=%.8f, sigma11=%.6f MPa"
        % (CARBON_PEAK_STRAIN, CARBON_TENSILE_STRENGTH)
    )
    print(
        "Aramid RVE peak: eps11=%.8f, sigma11=%.6f MPa"
        % (ARAMID_PEAK_STRAIN, ARAMID_TENSILE_STRENGTH)
    )

    carbon_initial_slope = (
        CARBON_RVE_STRESS[1] - CARBON_RVE_STRESS[0]
    ) / (CARBON_RVE_STRAIN[1] - CARBON_RVE_STRAIN[0])
    aramid_initial_slope = (
        ARAMID_RVE_STRESS[1] - ARAMID_RVE_STRESS[0]
    ) / (ARAMID_RVE_STRAIN[1] - ARAMID_RVE_STRAIN[0])
    print("Carbon first-segment slope: %.6f MPa" % carbon_initial_slope)
    print("Aramid first-segment slope: %.6f MPa" % aramid_initial_slope)

    em = MATRIX_FEATURES[0]
    vf_c = (CARBON_PBC_9[0] - em) / (CARBON_FIBRE_11[0] - em)
    vf_a = (ARAMID_PBC_9[0] - em) / (ARAMID_FIBRE_11[0] - em)
    print("Declared micro Vf: %.6f" % MICRO_FIBRE_VOLUME_FRACTION)
    print("Apparent Vf from carbon E1 Voigt check: %.6f" % vf_c)
    print("Apparent Vf from aramid E1 Voigt check: %.6f" % vf_a)
    if (
        abs(vf_c - MICRO_FIBRE_VOLUME_FRACTION) > 0.03
        or abs(vf_a - MICRO_FIBRE_VOLUME_FRACTION) > 0.03
    ):
        print(
            "WARNING: the supplied PBC E1 values are not consistent with the "
            "declared Vf and the current pure-fibre E1 values under the "
            "longitudinal Voigt upper-bound check.  Confirm the Vf and fibre "
            "properties actually used in the two PBC RVE runs."
        )

    print("Audited shared-model |eps11| limit: %.6f" % MODEL_AXIAL_STRAIN_ABS_LIMIT)
    if CARBON_PEAK_STRAIN > MODEL_AXIAL_STRAIN_ABS_LIMIT:
        print("WARNING: carbon RVE peak strain exceeds the shared-model range.")
    if ARAMID_PEAK_STRAIN > MODEL_AXIAL_STRAIN_ABS_LIMIT:
        print(
            "WARNING: aramid RVE peak strain %.6f exceeds the shared-model "
            "axial range %.6f; the interval above the limit is extrapolation."
            % (ARAMID_PEAK_STRAIN, MODEL_AXIAL_STRAIN_ABS_LIMIT)
        )


if __name__ == "__main__":
    configure_python_affinity()

    if "--clean-start" in sys.argv:
        n_req, n_res = cleanup_protocol_files(remove_all=True)
        print(">>> Clean start: removed %d requests and %d responses" % (n_req, n_res))

    if "--check" in sys.argv:
        print_material_summary()
        server = SharedModelTwoFibreServer()
        server.runtime.print_zero_strain_predictions()
        server._print_stats(force=True)
        sys.exit(0)

    SharedModelTwoFibreServer().run()
