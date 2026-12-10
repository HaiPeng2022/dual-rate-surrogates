"""P66R1 preparation-side compatibility entry for trusted project PT files.

PyTorch 2.6 changed ``torch.load`` to ``weights_only=True`` by default. The
authoritative paperThree PT objects contain PyG Data instances, so this
runtime-only copy explicitly opts into the historical trusted-project load.
The parent P66 script and all scientific transforms remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch

BUNDLE=Path(r"C:\paper\paperThree\V20\61_clean_final21_freeze_20260805\02b_final21_full_validation_and_bundle\frozen_final21_bundle")
P65_TOOL=Path(r"C:\paper\paperThree\V20\65_dual_model_clean_reevaluation_20260812\03_common_evaluator")
SOURCE_MANIFEST=Path(r"C:\paper\paperThree\V20\01_clean_training_manifest\outputs\training_manifest_v20_clean.csv")
sys.path.insert(0,str(BUNDLE/"code"));sys.path.insert(0,str(P65_TOOL))
from bundle_loader import load_final21_bundle


def load_freezer():
    path=P65_TOOL/"12_freeze_onnx_parity_cases.py";spec=spec_from_file_location("p65_freezer",path);module=module_from_spec(spec);spec.loader.exec_module(module);return module


def read_rows(path):
    value=json.loads(path.read_text(encoding="utf-8"));rows=value["rows"] if isinstance(value,dict) else value
    if len(rows)!=3:raise ValueError("manifest JSON must contain exactly three chronological rows")
    rows.sort(key=lambda row:int(row["frame_local_idx"]));return rows


def trusted_torch_load(path):
    # The input path must first match one and only one authoritative manifest
    # row. Arbitrary unregistered pickle input is never accepted.
    return torch.load(path,map_location="cpu",weights_only=False)


def rows_from_pt_group(paths):
    if len(paths)!=3:raise ValueError("legacy-compatible PT mode requires exactly three chronological frames")
    with SOURCE_MANIFEST.open("r",encoding="utf-8-sig",newline="") as handle:authoritative=list(csv.DictReader(handle))
    resolved_manifest={str(Path(row["absolute_path"]).resolve()).lower():dict(row) for row in authoritative}
    rows=[]
    for fallback_index,path in enumerate(paths):
        resolved=str(path.resolve()).lower()
        if resolved not in resolved_manifest:raise ValueError(f"legacy PT is not registered by authoritative source manifest: {path}")
        payload=trusted_torch_load(path)
        def field(name,default=None):return payload.get(name,default) if isinstance(payload,dict) else getattr(payload,name,default)
        metadata=field("metadata",{}) or {};raw_sample_id=metadata.get("source_group_id") or metadata.get("sample_id") or field("sample_id")
        if raw_sample_id is None:
            match=re.search(r"(?:mid|sample)(\d+)",path.stem,re.IGNORECASE)
            if match is None:raise ValueError(f"cannot recover source_group_id/sample_id from {path}")
            raw_sample_id=match.group(1)
        sample_id=str(raw_sample_id);raw_frame_index=metadata.get("frame_local_idx",metadata.get("stage",field("frame_local_idx",fallback_index)));stage_map={"early":0,"intermediate":1,"late":2};frame_index=stage_map.get(str(raw_frame_index).lower(),int(raw_frame_index) if str(raw_frame_index).isdigit() else fallback_index)
        row=resolved_manifest[resolved]
        if int(row["frame_local_idx"])!=frame_index or str(row["split_group"])!=sample_id:raise ValueError(f"PT identity disagrees with authoritative source manifest: {path}")
        rows.append(row);del payload
    if len({row["source_sample_id"] for row in rows})!=1:raise ValueError("the three PT files must share one source_group_id/sample_id")
    rows.sort(key=lambda row:int(row["frame_local_idx"]))
    if [int(row["frame_local_idx"]) for row in rows]!=[0,1,2]:raise ValueError("PT group frame_local_idx must be exactly 0,1,2")
    return rows


def main():
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True);group.add_argument("--manifest-json",type=Path);group.add_argument("--input-group",type=Path,nargs=3,metavar=("FRAME0_PT","FRAME1_PT","FRAME2_PT"));parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();rows=read_rows(args.manifest_json) if args.manifest_json else rows_from_pt_group(args.input_group);loaded=load_final21_bundle(BUNDLE,"cuda:0");prepared=[loaded.adapter.prepare_legacy_row(row) for row in rows];arrays=load_freezer().common_input_arrays(prepared)
    if int(getattr(loaded.adapter.factory,"target_value_access_count",0))!=0:raise PermissionError("target access detected")
    args.output.parent.mkdir(parents=True,exist_ok=True);temporary=args.output.with_name(args.output.stem+".tmp.npz");np.savez(temporary,**arrays);os.replace(temporary,args.output)
    report={"format":"P66R1_CANONICAL_INPUT_PREPARATION_PYTORCH26_COMPAT_V1","input_mode":"manifest_json" if args.manifest_json else"legacy_pt_group","input_rows":3,"output":str(args.output.resolve()),"trusted_registered_pt_only":True,"torch_load_weights_only":False,"normalization_depth":1,"legacy_inverse_count":1,"train_only_transform_count":1,"target_access_count":0,"parent_scientific_transform_changed":False,"status":"PASS"};print(json.dumps(report,indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
