# -*- coding: utf-8 -*-
# Task 2, step 3: run preprocessing steps first..last in order, each in its own process,
# one log file per step in D:\BitcoinAML_SGNN\logs. Stops at the first failing step.
# Usage: python run_pipeline.py <first_step> <last_step>
import subprocess
import sys
import os

PY = r'D:\BitcoinAML_SGNN\venv\Scripts\python.exe'
TOOLS = r'D:\BitcoinAML_SGNN\tools\task02'
LOGS = r'D:\BitcoinAML_SGNN\logs'
NAMES = {1: 'json2csv', 2: 'in_out_value_repeat', 3: 'tx_by_address', 4: 'tx_edge_feature_by_tx',
         5: 'addrTx_txAddr_value', 6: 'address_edge_new', 7: 'addr_feature_with_tx_feature',
         8: 'addr_feature_with_tx_feature_mean', 9: 'get_all_np_list'}

first, last = int(sys.argv[1]), int(sys.argv[2])
env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONIOENCODING='utf-8')
for step in range(first, last + 1):
    log_path = os.path.join(LOGS, f'task02_step3_{step}_{NAMES[step]}.log')
    with open(log_path, 'w', encoding='utf-8') as log:
        rc = subprocess.call([PY, os.path.join(TOOLS, 'run_step.py'), str(step)],
                             stdout=log, stderr=subprocess.STDOUT, env=env)
        log.flush()
        subprocess.call([PY, os.path.join(TOOLS, 'check_outputs.py'), str(step)],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f'step {step} exit code {rc}, log {log_path}', flush=True)
    if rc != 0:
        sys.exit(rc)
print('pipeline finished', flush=True)
