"""Job leases shared with the JDLL coordinator and read-only resident index views."""

import json
import mmap
import os
import threading
import weakref


_leases = weakref.WeakValueDictionary()
_lock = threading.Lock()


class _Lease:
    def __init__(self, path):
        self.file = path.open("rb")
        try:
            if os.name == "nt":
                import ctypes
                import msvcrt
                from ctypes import wintypes

                class Overlapped(ctypes.Structure):
                    _fields_ = [("internal", ctypes.c_size_t), ("internal_high", ctypes.c_size_t),
                                ("offset", wintypes.DWORD), ("offset_high", wintypes.DWORD),
                                ("event", wintypes.HANDLE)]

                offset = Overlapped(offset=1)
                lock = ctypes.WinDLL("kernel32", use_last_error=True).LockFileEx
                lock.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD,
                                 wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(Overlapped)]
                if not lock(msvcrt.get_osfhandle(self.file.fileno()), 1, 0, 1, 0, ctypes.byref(offset)):
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                import fcntl
                fcntl.lockf(self.file, fcntl.LOCK_SH | fcntl.LOCK_NB, 1, 1)
            self.file.seek(8)
            if self.file.read(64).decode() != path.parent.name:
                raise ValueError(f"Inactive annotation cache: {path.parent}")
            # A worker can outlive its coordinator. Pin all resident sections
            # before using this job, including indices it will first visit later.
            self.buffers = {ref.name: resident_buffer(ref) for ref in path.parent.glob("labels-*.jref")}
        except BaseException:
            self.file.close()
            raise


def job_lease(directory):
    marker = directory / ".jdll-roi-job"
    if not directory.name.startswith("job-") or not marker.is_file():
        return None
    with _lock:
        key = (os.getpid(), marker.resolve())
        lease = _leases.get(key)
        if lease is None:
            lease = _leases[key] = _Lease(marker)
        return lease


def resident_buffer(path):
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    name, size = descriptor["name"], descriptor["size"]
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenFileMappingW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.OpenFileMappingW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenFileMappingW(4, False, name)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return mmap.mmap(-1, size, tagname=name, access=mmap.ACCESS_READ)
        finally:
            kernel.CloseHandle(handle)
    import _posixshmem
    fd = _posixshmem.shm_open("/" + name, os.O_RDONLY, 0)
    try:
        return mmap.mmap(fd, size, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)
