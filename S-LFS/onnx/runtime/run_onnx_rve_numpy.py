from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from onnx_rve_runtime import infer_canonical_npz


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest().upper()


def main():
    parser=argparse.ArgumentParser(description="P66 pure ONNX Runtime RVE inference")
    parser.add_argument("--model",choices=("v60","shared"),required=True)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--provider",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--include-final21",action="store_true")
    args=parser.parse_args();started=time.perf_counter()
    result=infer_canonical_npz(args.input,args.model,args.provider)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    arrays={"scientific19":result["scientific19"],"node_ids":result["node_ids"],"graph_indices":result["graph_indices"]}
    if args.include_final21:arrays["final21"]=result["final21"]
    temporary=args.output.with_name(args.output.stem+".tmp.npz");np.savez_compressed(temporary,**arrays);os.replace(temporary,args.output)
    metadata={"format":"P66_RVE_ONNX_RESULT_V1","model":args.model,"provider_requested":args.provider,"provider_trace":result["trace"],"input":str(args.input.resolve()),"input_sha256":sha256(args.input),"output":str(args.output.resolve()),"output_sha256":sha256(args.output),"scientific19_shape":list(result["scientific19"].shape),"final21_included":args.include_final21,"normalization_depth":1,"target_access_count":0,"elapsed_seconds":time.perf_counter()-started}
    metadata_path=args.output.with_suffix(".metadata.json");temporary_json=metadata_path.with_suffix(".json.tmp");temporary_json.write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8");os.replace(temporary_json,metadata_path)
    print(json.dumps(metadata,indent=2));return 0


if __name__=="__main__":raise SystemExit(main())
