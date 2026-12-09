# -*- coding: utf-8 -*-
# Task 10: memory guard (standard library only). A run may start only if at least 4 GB of RAM are free (rule of the user) and
# at least 4 GB of memory can still be committed (RAM + page file; the first out-of-memory crash of task 10 was of this kind).
import ctypes
import time

MIN_GB = 4.0
WAIT_S = 300


class _Status(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong)] + [
        (k, ctypes.c_ulonglong) for k in ('TotalPhys', 'AvailPhys', 'TotalPageFile', 'AvailPageFile', 'TotalVirtual',
                                          'AvailVirtual', 'AvailExtended')]


def free_gb():
    s = _Status()
    s.dwLength = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        raise ctypes.WinError()
    return s.AvailPhys / 2 ** 30, s.AvailPageFile / 2 ** 30


def ok():
    return min(free_gb()) >= MIN_GB


def wait():
    while not ok():
        print('memory guard: free RAM %.1f GB, free commit %.1f GB; waiting 5 minutes' % free_gb(), flush=True)
        time.sleep(WAIT_S)
