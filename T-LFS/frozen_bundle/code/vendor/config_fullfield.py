"""Central configuration for Exact-V8+SDV full-field experiments."""
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
OUTPUT_DIR = SCRIPT_DIR / "outputs"
SCALER_DIR = OUTPUT_DIR / "train_only_scalers"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"

MANIFEST = PROJECT_ROOT / "V20/01_clean_training_manifest/outputs/training_manifest_v20_clean.csv"
PREFLIGHT_GROUPS = PROJECT_ROOT / "V20/10_stage_a_pilot/outputs/pilot_group_manifest.csv"
PREFLIGHT_PTS = PROJECT_ROOT / "V20/10_stage_a_pilot/outputs/pilot_pt_manifest.csv"
V20_U_SCALER = PROJECT_ROOT / "V20/05_train_only_scalers/outputs/v20_u_scaler.pkl"
V20_MACRO_SCALER = PROJECT_ROOT / "V20/05_train_only_scalers/outputs/v20_macro_scaler.pkl"

LEGACY_RUN = Path(r"H:\gnn_training_runs_continuous_multihead_v8_weak_component_specialists_FINAL\paper3_meshgraphnet_v8_weak_component_specialists_FINAL_20260621_134111")
LEGACY_SOURCE = LEGACY_RUN / "training_script_used.py"
LEGACY_CHECKPOINT_POINTER = LEGACY_RUN / "final_evaluation_checkpoint_used.txt"
LEGACY_CHECKPOINT = LEGACY_RUN / "checkpoints/best_min_component_r2.ckpt"
LEGACY_DIMENSIONS = LEGACY_RUN / "model_dimensions.json"
LEGACY_SCALER_STATS = LEGACY_RUN / "deployment_artifacts/scaler_stats.json"
LEGACY_SPLIT = LEGACY_RUN / "split_by_mid_group.json"
LEGACY_ARCHITECTURE = "MeshGraphNet-V8-WeakComponentSpecialists-v1"

FULLFIELD_SCALERS = SCALER_DIR / "v20_fullfield_train_only_scalers.joblib"
FULLFIELD_SCALER_REPORT = SCALER_DIR / "v20_fullfield_scaler_report.json"
PHASE_VALIDITY = OUTPUT_DIR / "material_phase_channel_validity.csv"

SEED = 20260703
DEVICE = "cuda"
USE_BF16 = True
BATCH_SIZE = 1
BASE_LR = 2.0e-4
WEIGHT_DECAY = 1.0e-6
GRADIENT_CLIP_NORM = 10.0

PREFLIGHT_EPOCHS = 5
PILOT_GROUPS = 512
PILOT_TRAIN_FRACTION = 0.80
PILOT_MAX_EPOCHS = 50
PILOT_MIN_STEPS = 5000
LIGHT_EVERY = 2
FULL_EVERY = 5
FULL_PATIENCE = 5

FINETUNE_BACKBONE_LR = 5.0e-6
FINETUNE_HEAD_LR = 2.0e-5
FINETUNE_MAX_EPOCHS = 30
FINETUNE_FULL_EVERY = 2
FINETUNE_PATIENCE = 5

U_NAMES = ["U1", "U2", "U3"]
S_NAMES = ["S11", "S22", "S33", "S12", "S13", "S23"]
MISES_NAME = "Mises"
LE_NAMES = ["LE11", "LE22", "LE33", "LE12", "LE13", "LE23"]
SDV_NAMES = ["SDV1", "SDV13", "SDV14", "SDV15", "SDV16"]
ALL_FREE_NAMES = U_NAMES + S_NAMES + LE_NAMES + SDV_NAMES

GROUP_WEIGHTS = {"U": 1.0, "S": 1.0, "LE": 1.0, "SDV": 1.0}
U_COMPONENT_WEIGHTS = [1.0, 1.0, 1.0]
S_COMPONENT_WEIGHTS = [1.0] * 6
LE_COMPONENT_WEIGHTS = [2.5, 3.0, 3.0, 5.0, 5.0, 6.0]
SDV_COMPONENT_WEIGHTS = [1.0] * 5

