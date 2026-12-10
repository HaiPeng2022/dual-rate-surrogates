from __future__ import annotations
import sys
from run_onnx_rve_numpy import main
if "--model" not in sys.argv: sys.argv[1:1] = ["--model", "shared"]
if __name__ == "__main__": raise SystemExit(main())
