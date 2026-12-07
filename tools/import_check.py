# Import check for SGNN modules; run with the SGNN_work folder as working directory
import importlib
import os
import sys
import traceback
sys.path.insert(0, os.getcwd())
for name in ["models.SGNN.models", "dataloader.hetero_loader", "train.train_common"]:
    try:
        importlib.import_module(name)
        print(f"IMPORT OK   {name}")
    except Exception:
        print(f"IMPORT FAIL {name}")
        traceback.print_exc(limit=3)
