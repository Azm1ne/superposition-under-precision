"""E5 QAT remedies (D24) for all seeds of one config on a Kaggle GPU. Placeholders are filled by kernels/run_kernel.py:
the git SHA, the account, the config, and the exact repo modules (base64 JSON)."""
import base64, json, os, sys

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"          # needed for deterministic cuBLAS
os.environ["E1_COMMIT"], os.environ["E1_OWNER"] = "__GIT_SHA__", "__KAGGLE_OWNER__"
os.makedirs("/tmp/src", exist_ok=True)
for name, code in json.loads(base64.b64decode("__SOURCES__")).items():
    open(f"/tmp/src/{name}", "w").write(code)
sys.path.insert(0, "/tmp/src")

import torch
torch.use_deterministic_algorithms(True)
assert torch.cuda.is_available(), "GPU not visible"
cap = "sm_%d%d" % torch.cuda.get_device_capability(0)
assert cap in torch.cuda.get_arch_list(), f"torch {torch.__version__} has no kernels for {cap}"
print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)

import e5
e5.run("__CONFIG__", "/kaggle/working", device="cuda")
