"""Windows job-object and named-mutex slot ownership for local AI workers."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import time


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("process_time", ctypes.c_int64),
        ("job_time", ctypes.c_int64),
        ("flags", wintypes.DWORD),
        ("min_working_set", ctypes.c_size_t),
        ("max_working_set", ctypes.c_size_t),
        ("active_limit", wintypes.DWORD),
        ("affinity", ctypes.c_size_t),
        ("priority", wintypes.DWORD),
        ("scheduling", wintypes.DWORD),
    ]


class _IOCounters(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint64)
        for name in ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("basic", _BasicLimits),
        ("io", _IOCounters),
        ("process_memory", ctypes.c_size_t),
        ("job_memory", ctypes.c_size_t),
        ("peak_process_memory", ctypes.c_size_t),
        ("peak_job_memory", ctypes.c_size_t),
    ]


class _Accounting(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_int64) for name in ("user", "kernel", "period_user", "period_kernel")
    ] + [
        (name, wintypes.DWORD) for name in ("faults", "total", "active", "terminated")
    ]


class _Kernel:
    def __init__(self) -> None:
        self.dll = ctypes.WinDLL("kernel32", use_last_error=True)
        self.ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
        signatures = {
            "CreateJobObjectW": ([ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE),
            "SetInformationJobObject": ([wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD], wintypes.BOOL),
            "QueryInformationJobObject": (
                [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p],
                wintypes.BOOL,
            ),
            "AssignProcessToJobObject": ([wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL),
            "TerminateJobObject": ([wintypes.HANDLE, wintypes.UINT], wintypes.BOOL),
            "CloseHandle": ([wintypes.HANDLE], wintypes.BOOL),
            "CreateMutexW": ([ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR], wintypes.HANDLE),
            "WaitForSingleObject": ([wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD),
            "ReleaseMutex": ([wintypes.HANDLE], wintypes.BOOL),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.dll, name)
            function.argtypes, function.restype = args, result
        self.ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        self.ntdll.NtResumeProcess.restype = ctypes.c_long

    def check(self, value):
        if not value:
            raise OSError("windows_ownership_failed")
        return value

    def create(self):
        return self.check(self.dll.CreateJobObjectW(None, None))

    def limits(self, handle) -> None:
        limits = _ExtendedLimits()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        self.check(self.dll.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)))

    def assign(self, job, handle) -> None:
        self.check(self.dll.AssignProcessToJobObject(job, handle))

    def resume(self, handle) -> None:
        if self.ntdll.NtResumeProcess(handle) != 0:
            raise OSError("windows_resume_failed")

    def terminate(self, job) -> None:
        self.check(self.dll.TerminateJobObject(job, 1))

    def active(self, job):
        info = _Accounting()
        self.check(self.dll.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None))
        return info.active

    def close(self, handle) -> None:
        self.check(self.dll.CloseHandle(handle))


class WindowsJob:
    def __init__(self, kernel=None) -> None:
        self.kernel = kernel or _Kernel()
        self.handle = self.kernel.create()
        try:
            self.kernel.limits(self.handle)
        except BaseException:
            self.kernel.close(self.handle)
            self.handle = None
            raise

    def attach_and_resume(self, process_handle) -> None:
        self.kernel.assign(self.handle, process_handle)
        self.kernel.resume(process_handle)

    def close(self) -> None:
        if self.handle is None:
            return
        self.kernel.terminate(self.handle)
        deadline = time.monotonic() + 5
        while self.kernel.active(self.handle):
            if time.monotonic() >= deadline:
                raise RuntimeError("process_tree_cleanup_failed")
            time.sleep(0.01)
        self.kernel.close(self.handle)
        self.handle = None


class WindowsSlot:
    def __init__(self, mutex_name: str = "Global\\RadForgeLocalAi") -> None:
        self.kernel = _Kernel()
        self.handle = self.kernel.check(self.kernel.dll.CreateMutexW(None, False, mutex_name))
        self.owned = False

    def acquire(self) -> bool:
        status = self.kernel.dll.WaitForSingleObject(self.handle, 0)
        if status == 0:
            self.owned = True
            return True
        if status == 0x80:
            self.owned = True
            raise RuntimeError("abandoned_inference_slot")
        if status == 0x102:
            return False
        raise OSError("windows_ownership_failed")

    def close(self) -> None:
        if self.handle is not None:
            if self.owned:
                self.kernel.check(self.kernel.dll.ReleaseMutex(self.handle))
            self.kernel.close(self.handle)
            self.handle = None
