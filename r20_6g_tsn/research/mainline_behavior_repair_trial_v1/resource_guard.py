"""Read only process working set; supervisor handles only its own child PID."""
import ctypes
from ctypes import wintypes
import os


def working_set(pid):
    if os.name!='nt':
        with open('/proc/'+str(pid)+'/status',encoding='ascii') as f:
            for line in f:
                if line.startswith('VmRSS:'):return int(line.split()[1])*1024
        raise RuntimeError('process RSS unavailable')
    class Memory(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD),
                  ('PeakWorkingSetSize',ctypes.c_size_t),('WorkingSetSize',ctypes.c_size_t),
                  ('QuotaPeakPagedPoolUsage',ctypes.c_size_t),('QuotaPagedPoolUsage',ctypes.c_size_t),
                  ('QuotaPeakNonPagedPoolUsage',ctypes.c_size_t),('QuotaNonPagedPoolUsage',ctypes.c_size_t),
                  ('PagefileUsage',ctypes.c_size_t),('PeakPagefileUsage',ctypes.c_size_t),('PrivateUsage',ctypes.c_size_t)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True);psapi=ctypes.WinDLL('psapi',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD];kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE];kernel.CloseHandle.restype=wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype=wintypes.BOOL
    handle=kernel.OpenProcess(0x1000|0x0010,False,pid)
    if not handle:raise OSError(ctypes.get_last_error(),'OpenProcess for owned-worker RSS')
    try:
        value=Memory();value.cb=ctypes.sizeof(value)
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(value),value.cb):raise OSError(ctypes.get_last_error(),'GetProcessMemoryInfo')
        return int(value.WorkingSetSize)
    finally:kernel.CloseHandle(handle)
