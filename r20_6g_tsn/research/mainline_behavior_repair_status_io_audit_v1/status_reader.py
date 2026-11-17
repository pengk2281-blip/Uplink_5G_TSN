"""Windows read-only handle that permits the writer to atomically replace its path."""
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import json
import os


def api():
    if os.name!='nt':raise NotImplementedError('registered Windows interface only')
    dll=ctypes.WinDLL('kernel32',use_last_error=True)
    dll.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,ctypes.c_void_p,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    dll.CreateFileW.restype=wintypes.HANDLE
    dll.ReadFile.argtypes=[wintypes.HANDLE,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),ctypes.c_void_p]
    dll.ReadFile.restype=wintypes.BOOL
    dll.CloseHandle.argtypes=[wintypes.HANDLE];dll.CloseHandle.restype=wintypes.BOOL
    return dll


@contextmanager
def opened(path,*,share_delete=True):
    dll=api();share=1|2|(4 if share_delete else 0)
    handle=dll.CreateFileW(str(path),0x80000000,share,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    def contents():
        blocks=[];buffer=ctypes.create_string_buffer(65536);count=wintypes.DWORD()
        while True:
            if not dll.ReadFile(handle,buffer,len(buffer),ctypes.byref(count),None):raise ctypes.WinError(ctypes.get_last_error())
            if count.value==0:break
            blocks.append(buffer.raw[:count.value])
        return b''.join(blocks)
    try:yield contents
    finally:
        if not dll.CloseHandle(handle):raise ctypes.WinError(ctypes.get_last_error())


def read_status(path):
    with opened(path) as contents:return json.loads(contents().decode('utf-8-sig'))
