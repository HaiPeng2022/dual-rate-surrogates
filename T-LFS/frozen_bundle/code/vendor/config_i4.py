"""Central configuration for V20 Gate I4.

Edit paths here, then run ``run_single_graph_preflight.py`` from PyCharm.
No command-line arguments are required.
"""
from pathlib import Path


# =============================================================================
# 0. CONFIGURATION
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
OUTPUT_DIR = SCRIPT_DIR / "outputs"

CLEAN_MANIFEST = PROJECT_ROOT / "V20/01_clean_training_manifest/outputs/training_manifest_v20_clean.csv"
I1_REPORT = PROJECT_ROOT / "V20/04_physical_data_adapter/outputs/physical_recovery_report.json"
I2_REPORT = PROJECT_ROOT / "V20/05_train_only_scalers/outputs/v20_scaler_report.json"
P1_REPORT = PROJECT_ROOT / "V20/06_pbc_validation/outputs/pbc_graph_report.json"
P2_REPORT = PROJECT_ROOT / "V20/06_pbc_validation/outputs/pbc_displacement_report.json"
I3_REPORT = PROJECT_ROOT / "V20/07_differentiable_kinematics/outputs/kinematics_report.json"

NODE_COORDINATES_CSV = Path(r"H:\node_coordinates.csv")
ELEMENT_CONNECTIVITY_CSV = Path(r"H:\element_connectivity.csv")
PHYSICAL_EDGES_CSV = PROJECT_ROOT / "V20/06_pbc_validation/outputs/unique_physical_edges.csv"
INCIDENCE_CSV = PROJECT_ROOT / "V20/06_pbc_validation/outputs/node_element_incidence.csv"
PBC_DIRECTED_CSV = PROJECT_ROOT / "V20/06_pbc_validation/outputs/pbc_relations_directed.csv"

LEGACY_SCALER_DIR = Path(r"H:\processed_dataset_all_models\scalers")
LEGACY_MACRO_SCALER = LEGACY_SCALER_DIR / "macro_scaler.pkl"
LEGACY_U_SCALER = LEGACY_SCALER_DIR / "micro_u_scaler.pkl"
LEGACY_S_SCALER = LEGACY_SCALER_DIR / "micro_s_scaler.pkl"
LEGACY_LE_SCALER = LEGACY_SCALER_DIR / "micro_le_scaler.pkl"
V20_U_SCALER = PROJECT_ROOT / "V20/05_train_only_scalers/outputs/v20_u_scaler.pkl"
V20_MACRO_SCALER = PROJECT_ROOT / "V20/05_train_only_scalers/outputs/v20_macro_scaler.pkl"
V20_LOSS_SCALES = PROJECT_ROOT / "V20/05_train_only_scalers/outputs/v20_loss_scales.json"

PHYSICAL_ADAPTER_DIR = PROJECT_ROOT / "V20/04_physical_data_adapter"
KINEMATICS_DIR = PROJECT_ROOT / "V20/07_differentiable_kinematics"
NUMPY_GEOMETRY_DIR = PROJECT_ROOT / "V19/02_forward_kinematics"
ORIENTATION_UTILS_DIR = PROJECT_ROOT / "V19/04_orientation_library"

DEVICE = "cuda"
RANDOM_SEED = 42
KINEMATICS_CHUNK_SIZE = 32768
EIGENVALUE_FLOOR = 1.0e-12
DEFORMATION_DET_FLOOR = 1.0e-12
JACOBIAN_DET_FLOOR = 1.0e-12
JACOBIAN_CONDITION_MAX = 1.0e10

NODE_LATENT_DIM = 48
ELEMENT_LATENT_DIM = 48
MACRO_LATENT_DIM = 48
PROCESSOR_BLOCKS = 2
SLOT_EMBED_DIM = 8
MESSAGE_HIDDEN_DIM = 96
TYPE_EMBED_DIM = 4
USE_PBC_MESSAGE = True
USE_MACRO_PBC_LOSS = False
USE_SUPERVISED_PBC_JUMP_LOSS = False

# The relative floor is an I4 numerical preflight setting, not a final training
# weight.  For each entity: max(raw_scale, max(raw_scales)*ratio, absolute floor).
LOW_VARIANCE_PROTECTION = True
SCALE_FLOOR_MODE = "relative"
SCALE_FLOOR_RATIO = 1.0e-3
SCALE_FLOOR_ABSOLUTE = 1.0e-12
LOSS_WEIGHTS = {"U": 1.0, "delta_U": 1.0, "grad_U": 1.0,
                "H_global": 1.0, "H_local": 1.0}

SELECTION_FRAME_LOCAL_IDX = 2
SELECTION_SCAN_LIMIT = 32
NONZERO_MACRO_SHEAR_THRESHOLD = 1.0e-10
RUN_OPTIONAL_SECOND_SAMPLE_SELECTION = True

# Each available configuration is isolated and OOM is recorded rather than
# aborting the whole gate. Physics is always forced to FP32 by the runner.
RUN_FP32 = True
RUN_AMP_FP16 = True
RUN_AMP_BF16 = True
RUN_CHECKPOINTING = True
RUN_NO_PBC_COMPARISON = True
MEMORY_SAFETY_FRACTION = 0.90
CHECKPOINT_U_MAX_ABS_TOL = 2.0e-6
CHECKPOINT_LOSS_REL_TOL = 1.0e-3
CHECKPOINT_GRADIENT_REL_L2_TOL = 5.0e-2

EXPECTED_NODES = 169680
EXPECTED_ELEMENTS = 156000
EXPECTED_PHYSICAL_EDGES = 495139
EXPECTED_PBC_DIRECTED = 28698
EXPECTED_INCIDENCE = 1248000

EXPECTED_VERDICTS = {
    "i1": "PASS_V20_PHYSICAL_RECOVERY",
    "i2": "PASS_V20_TRAIN_ONLY_SCALERS",
    "p1": "PASS_V20_PBC_GRAPH",
    "i3": "PASS_V20_DIFFERENTIABLE_KINEMATICS",
}
