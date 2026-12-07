# -*- coding: utf-8 -*-
# Task 2, step 3: run one SGNN preprocessing step in this process and report
# wall time and peak memory (Windows PeakWorkingSetSize and PeakPagefileUsage).
# Usage: python run_step.py <step_number>
# The SGNN code itself is not changed by this script; it only imports and calls the repo functions.
import ctypes
import ctypes.wintypes
import json
import os
import runpy
import sys
import time
import traceback

SGNN_WORK = r'D:\BitcoinAML_SGNN\baseline\SGNN_work'
PREPROCESS_DIR = os.path.join(SGNN_WORK, 'dataloader', 'preprocess')

# step number -> (working directory, list of calls); a call is ('script', path) or ('func', module, function)
STEPS = {
    1: (PREPROCESS_DIR, [('script', os.path.join(PREPROCESS_DIR, 'json2csv.py'))]),
    2: (SGNN_WORK, [('func', 'dataloader.preprocess.process_value', 'process_in_out_value_repeat_address')]),
    3: (SGNN_WORK, [('func', 'dataloader.preprocess.process_tx', 'get_tx_by_address')]),
    4: (SGNN_WORK, [('func', 'dataloader.preprocess.process_tx', 'get_tx_edge_feature_by_tx')]),
    5: (SGNN_WORK, [('func', 'dataloader.preprocess.process_value', 'addrTxValue'),
                    ('func', 'dataloader.preprocess.process_value', 'txAddrValue')]),
    6: (SGNN_WORK, [('func', 'dataloader.preprocess.process_address', 'get_address_edge_new')]),
    7: (SGNN_WORK, [('func', 'dataloader.preprocess.process_address', 'get_address_feature_with_tx_feature_repeat')]),
    8: (SGNN_WORK, [('func', 'dataloader.preprocess.process_address', 'get_addr_feature_with_tx_feature_mean')]),
    9: (SGNN_WORK, [('func', 'utils.dataset_utils', 'get_all_np_list')]),
}


class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    # Layout of the Win32 PROCESS_MEMORY_COUNTERS structure
    _fields_ = [('cb', ctypes.wintypes.DWORD),
                ('PageFaultCount', ctypes.wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t),
                ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t),
                ('PeakPagefileUsage', ctypes.c_size_t)]


def peak_memory():
    # Returns (peak working set bytes, peak private commit bytes) of this process
    counters = PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    # Declare the handle type so the 64-bit pseudo handle is not truncated to a 32-bit int
    kernel32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
    kernel32.K32GetProcessMemoryInfo.argtypes = [ctypes.wintypes.HANDLE,
                                                 ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                                                 ctypes.wintypes.DWORD]
    kernel32.K32GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
    ok = kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        raise OSError(ctypes.get_last_error(), 'K32GetProcessMemoryInfo failed')
    return counters.PeakWorkingSetSize, counters.PeakPagefileUsage


def main():
    step = int(sys.argv[1])
    cwd, calls = STEPS[step]
    os.chdir(cwd)
    sys.path.insert(0, SGNN_WORK)
    print(f'[run_step] step {step}, cwd = {os.getcwd()}', flush=True)
    t0 = time.time()
    status = 'ok'
    try:
        for call in calls:
            t1 = time.time()
            if call[0] == 'script':
                print(f'[run_step] running script {call[1]} as __main__', flush=True)
                runpy.run_path(call[1], run_name='__main__')
            else:
                print(f'[run_step] calling {call[1]}.{call[2]}()', flush=True)
                module = __import__(call[1], fromlist=[call[2]])
                getattr(module, call[2])()
            print(f'[run_step] call finished in {time.time() - t1:.1f} s', flush=True)
    except Exception:
        status = 'failed'
        traceback.print_exc()
    elapsed = time.time() - t0
    peak_ws, peak_commit = peak_memory()
    result = {'step': step, 'status': status, 'seconds': round(elapsed, 1),
              'peak_working_set_gb': round(peak_ws / 1024 ** 3, 2),
              'peak_private_commit_gb': round(peak_commit / 1024 ** 3, 2)}
    print('[run_step] RESULT ' + json.dumps(result), flush=True)
    sys.exit(0 if status == 'ok' else 1)


if __name__ == '__main__':
    main()
