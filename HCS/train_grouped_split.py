import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader


SEED = 42
SOURCE = Path(r"C:\paper\paper2\machineLearningALG")
OUT = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(8 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest().upper()


def atomic_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_legacy_trainer():
    sys.path.insert(0, str(OUT))
    import legacy_pinn

    return legacy_pinn


def build_split(input_df):
    raw_output = pd.read_csv(SOURCE / "output.csv")
    retained = (
        raw_output[["v12", "v13", "v23"]].ge(0.15)
        & raw_output[["v12", "v13", "v23"]].le(0.499)
    ).all(axis=1)
    raw_index = np.flatnonzero(retained.to_numpy())
    if len(raw_index) != len(input_df):
        raise RuntimeError("Filtered data cannot be mapped exactly to raw rows")

    # Original three-state trajectory identity.
    source_group = raw_index // 3

    # Stronger physical-condition identity: exact Vf/material parameter tuple
    # (first 18 inputs). This also binds the 80 sets of duplicated trajectories
    # so identical input rows cannot leak across train/validation/test.
    physical_key = pd.MultiIndex.from_frame(input_df.iloc[:, :18])
    physical_group, _ = pd.factorize(physical_key, sort=True)
    physical_group = physical_group.astype(np.int64)

    source_mapping = pd.DataFrame(
        {"source": source_group, "physical": physical_group}
    ).groupby("source")["physical"].nunique()
    if int(source_mapping.max()) != 1:
        raise RuntimeError("A three-state source trajectory crosses physical groups")

    groups, row_counts = np.unique(physical_group, return_counts=True)
    strata = np.where(row_counts > 3, "repeated_condition", "single_trajectory")
    train_groups, hold_groups = train_test_split(
        groups,
        test_size=0.20,
        random_state=SEED,
        shuffle=True,
        stratify=strata,
    )
    stratum_by_group = dict(zip(groups.tolist(), strata.tolist()))
    hold_strata = np.asarray([stratum_by_group[int(g)] for g in hold_groups])
    val_groups, test_groups = train_test_split(
        hold_groups,
        test_size=0.50,
        random_state=SEED,
        shuffle=True,
        stratify=hold_strata,
    )

    split_by_group = {}
    for split, selected in (
        ("train", train_groups),
        ("validation", val_groups),
        ("test", test_groups),
    ):
        split_by_group.update({int(group): split for group in selected})
    split = np.asarray([split_by_group[int(group)] for group in physical_group])

    manifest = pd.DataFrame(
        {
            "filtered_row_index": np.arange(len(input_df)),
            "raw_row_index": raw_index,
            "source_trajectory_group_id": source_group,
            "physical_condition_group_id": physical_group,
            "split": split,
        }
    )
    manifest.to_csv(OUT / "split_manifest.csv", index=False)

    def identity_sets(column):
        return {
            name: set(manifest.loc[manifest.split == name, column].astype(int))
            for name in ("train", "validation", "test")
        }

    physical_sets = identity_sets("physical_condition_group_id")
    source_sets = identity_sets("source_trajectory_group_id")
    exact_keys = input_df.astype(str).agg("|".join, axis=1)
    exact_sets = {
        name: set(exact_keys[manifest.split == name])
        for name in ("train", "validation", "test")
    }
    overlaps = {}
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlaps[f"{left}_{right}"] = {
            "physical_condition_groups": len(physical_sets[left] & physical_sets[right]),
            "source_trajectory_groups": len(source_sets[left] & source_sets[right]),
            "exact_input_keys": len(exact_sets[left] & exact_sets[right]),
        }
    if any(n for pair in overlaps.values() for n in pair.values()):
        raise RuntimeError(f"Split overlap is not zero: {overlaps}")

    summary = {
        "seed": SEED,
        "strategy": "physical-condition-group stratified 80/10/10",
        "physical_condition_key": "exact first 18 input columns (Vf + material parameters)",
        "source_trajectory_key": "retained raw row index // 3",
        "total_rows": int(len(manifest)),
        "total_source_trajectory_groups": int(manifest.source_trajectory_group_id.nunique()),
        "total_physical_condition_groups": int(manifest.physical_condition_group_id.nunique()),
        "splits": {},
        "pairwise_overlap": overlaps,
    }
    for name in ("train", "validation", "test"):
        part = manifest[manifest.split == name]
        summary["splits"][name] = {
            "rows": int(len(part)),
            "row_fraction": float(len(part) / len(manifest)),
            "source_trajectory_groups": int(part.source_trajectory_group_id.nunique()),
            "physical_condition_groups": int(part.physical_condition_group_id.nunique()),
        }
    atomic_json(OUT / "split_summary.json", summary)
    return manifest, summary


def predict(model, scaled_x, scaler, device):
    model.eval()
    pieces = []
    with torch.no_grad():
        for start in range(0, len(scaled_x), 4096):
            x = torch.tensor(
                scaled_x[start : start + 4096], dtype=torch.float32, device=device
            )
            pieces.append(model(x).cpu().numpy())
    return scaler.inverse_transform(np.concatenate(pieces))


def metric_rows(split, truth, prediction, columns):
    rows = []
    for i, component in enumerate(columns):
        rows.append(
            {
                "split": split,
                "component": component,
                "rows": len(truth),
                "r2": r2_score(truth[:, i], prediction[:, i]),
                "rmse": mean_squared_error(
                    truth[:, i], prediction[:, i], squared=False
                ),
                "mae": mean_absolute_error(truth[:, i], prediction[:, i]),
            }
        )
    rows.append(
        {
            "split": split,
            "component": "UNIFORM_AVERAGE_15_OUTPUTS",
            "rows": len(truth),
            "r2": r2_score(truth, prediction, multioutput="uniform_average"),
            "rmse": float(np.mean(np.sqrt(np.mean((truth - prediction) ** 2, axis=0)))),
            "mae": float(np.mean(np.abs(truth - prediction))),
        }
    )
    return rows


def output_manifest():
    rows = []
    for path in sorted(OUT.iterdir(), key=lambda p: p.name.lower()):
        if path.is_file() and path.name != "output_sha256_manifest.csv":
            rows.append(
                {
                    "relative_path": path.name,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "output_sha256_manifest.csv", index=False)


def main():
    legacy = load_legacy_trainer()
    legacy.set_seed(SEED)
    started = time.time()

    input_df = pd.read_csv(SOURCE / "filtered_input.csv")
    output_df = pd.read_csv(SOURCE / "filtered_output.csv")
    if input_df.shape != (24455, 24) or output_df.shape != (24455, 15):
        raise RuntimeError(f"Unexpected data shapes: {input_df.shape}, {output_df.shape}")
    manifest, split_summary = build_split(input_df)

    x = input_df.to_numpy(float)
    y = output_df.to_numpy(float)
    index = {
        name: np.flatnonzero(manifest.split.to_numpy() == name)
        for name in ("train", "validation", "test")
    }

    input_scaler = StandardScaler().fit(x[index["train"]])
    output_scaler = StandardScaler().fit(y[index["train"]])
    joblib.dump(input_scaler, OUT / "input_scaler.pkl")
    joblib.dump(output_scaler, OUT / "output_scaler.pkl")
    scaled_x = {name: input_scaler.transform(x[idx]) for name, idx in index.items()}
    scaled_train_y = output_scaler.transform(y[index["train"]])

    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        legacy.CompositeDataset(scaled_x["train"], scaled_train_y),
        batch_size=256,
        shuffle=True,
        generator=generator,
    )
    model = legacy.CompositeANN(input_size=24, output_size=15)
    parameter_count = sum(p.numel() for p in model.parameters())
    if parameter_count != 36431:
        raise RuntimeError(f"Architecture drift: {parameter_count}")

    run_manifest = {
        "seed": SEED,
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "parameter_count": parameter_count,
        "architecture": "unchanged 24-[64,128,128,64]-15 LayerNorm/GELU MLP",
        "source_sha256": {
            name: sha256(SOURCE / name)
            for name in (
                "PINN.py",
                "filtered_input.csv",
                "filtered_output.csv",
                "output.csv",
            )
        },
        "unchanged_training_contract": {
            "epochs": 1000,
            "lr": 0.002,
            "patience": 150,
            "batch_size": 256,
            "optimizer": "AdamW weight_decay=1e-3",
            "scheduler": "CosineAnnealingLR T_max=1000 eta_min=1e-6",
            "loss": "historical PhysicsInformedLoss",
        },
        "only_change": "row-random 80/20 replaced by physical-group 80/10/10; validation selects checkpoint; test untouched until checkpoint freeze",
    }
    atomic_json(OUT / "run_manifest.json", run_manifest)

    # The unchanged legacy function calls its holdout argument 'test'. Here it
    # receives validation only. The true test indices are not passed to it.
    train_losses, validation_losses = legacy.train_model(
        model,
        train_loader,
        scaled_x["validation"],
        y[index["validation"]],
        output_scaler,
        epochs=1000,
        lr=0.002,
        patience=150,
    )
    if (OUT / "test_losses.npy").exists():
        os.replace(OUT / "test_losses.npy", OUT / "validation_losses.npy")
    history = pd.read_csv(OUT / "loss_history_detailed.csv")
    history = history.rename(columns={"Test_Loss": "Validation_Loss"})
    history.to_csv(OUT / "loss_history_detailed.csv", index=False)

    best_model = torch.load(OUT / "full_model.pt", map_location="cpu")
    torch.save(best_model.state_dict(), OUT / "best_validation_state_dict.pt")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_model.to(device)

    rows = []
    digests = {}
    for name in ("train", "validation", "test"):
        prediction = predict(best_model, scaled_x[name], output_scaler, device)
        rows.extend(metric_rows(name, y[index[name]], prediction, output_df.columns))
        digests[name] = hashlib.sha256(
            np.ascontiguousarray(prediction.astype(np.float32)).tobytes()
        ).hexdigest().upper()
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "split_metrics.csv", index=False)

    best_model = best_model.to("cpu").eval()
    torch.onnx.export(
        best_model,
        torch.randn(1, 24),
        OUT / "model.onnx",
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )

    best_epoch = int(history.loc[history.Validation_Loss.idxmin(), "Epoch"])
    test_r2 = float(
        metrics.loc[
            (metrics.split == "test")
            & (metrics.component == "UNIFORM_AVERAGE_15_OUTPUTS"),
            "r2",
        ].iloc[0]
    )
    report = {
        "status": "PASS",
        "split_summary": split_summary,
        "epochs_completed": len(train_losses),
        "best_epoch": best_epoch,
        "best_validation_loss": float(history.Validation_Loss.min()),
        "test_access_count_during_training": 0,
        "test_access_count_after_checkpoint_freeze": 1,
        "test_uniform_average_15_output_r2": test_r2,
        "prediction_sha256": digests,
        "wall_seconds": time.time() - started,
    }
    atomic_json(OUT / "final_report.json", report)
    atomic_json(
        OUT / "PASS_HF_PHYSICAL_GROUP_SPLIT_RETRAIN.gate",
        {
            "status": "PASS",
            "physical_group_overlap": 0,
            "source_trajectory_overlap": 0,
            "exact_input_overlap": 0,
            "test_access_during_training": 0,
            "best_epoch": best_epoch,
        },
    )
    output_manifest()
    print("GROUPED SPLIT RETRAIN COMPLETE", flush=True)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
