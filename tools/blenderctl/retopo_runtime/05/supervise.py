"""Windows 10+ offline worker. The kernel records peak working set in MiB.

Only handles from our own CreateProcessW are used. A non-inheritable, unnamed
kill-on-close Job is attached at creation, before the worker can execute.
"""
import ctypes as C
from ctypes import wintypes as W
from contextlib import contextmanager, ExitStack
import math
import msvcrt
import os
from pathlib import Path
import subprocess
import time


DLL = C.WinDLL("kernel32", use_last_error=True)
P, D, H, S = C.c_void_p, W.DWORD, W.HANDLE, C.c_size_t
MIB = 1024 * 1024


def _api(name, *args, result=W.BOOL):
    fn = getattr(DLL, name)
    fn.argtypes = args
    fn.restype = result
    return fn


_make = _api("CreateJobObjectW", P, W.LPCWSTR, result=H)
_set = _api("SetInformationJobObject", H, D, P, D)
_query = _api("QueryInformationJobObject", H, D, P, D, P)
_port = _api("CreateIoCompletionPort", H, H, S, D, result=H)
_event = _api("GetQueuedCompletionStatus", H, P, P, P, D)
_terminate = _api("TerminateJobObject", H, D)
_init = _api("InitializeProcThreadAttributeList", P, D, D, P)
_update = _api("UpdateProcThreadAttribute", P, D, S, P, S, P, P)
_delete = _api("DeleteProcThreadAttributeList", P, result=None)
_spawn = _api("CreateProcessW", W.LPCWSTR, W.LPWSTR, P, P, W.BOOL, D, P, W.LPCWSTR, P, P)
_wait = _api("WaitForSingleObject", H, D, result=D)
_exit = _api("GetExitCodeProcess", H, P)
_memory = _api("K32GetProcessMemoryInfo", H, P, D)
_close = _api("CloseHandle", H)


class _Basic(C.Structure):
    _fields_ = [("times", C.c_int64 * 2), ("flags", D), ("low", S), ("high", S),
                ("count", D), ("affinity", S), ("priority", D), ("scheduling", D)]


class _Limits(C.Structure):
    _fields_ = [("basic", _Basic), ("io", C.c_uint64 * 6), ("process_limit", S),
                ("job_limit", S), ("process_peak", S), ("job_peak", S)]


class _Accounting(C.Structure):
    _fields_ = [("times", C.c_int64 * 4), ("faults", D), ("total", D),
                ("active", D), ("terminated", D)]


class _Counters(C.Structure):
    _fields_ = [("size", D), ("faults", D), ("peak_ws", S), ("working_set", S),
                ("quota", S * 4), ("pagefile", S), ("peak_pagefile", S)]


class _Startup(C.Structure):
    _fields_ = [("cb", D), ("reserved", P), ("desktop", P), ("title", P),
                ("geometry", D * 7), ("flags", D), ("show", W.WORD),
                ("size", W.WORD), ("extra", P), ("stdin", H), ("stdout", H),
                ("stderr", H), ("attributes", P)]


class _Info(C.Structure):
    _fields_ = [("process", H), ("thread", H), ("pid", D), ("tid", D)]


def _check(ok):
    if not ok:
        raise C.WinError(C.get_last_error())
    return ok


def _bind(job, limit_bytes, port):
    limits = _Limits()
    limits.basic.flags = 0x2000 | 0x200  # KILL_ON_JOB_CLOSE | JOB_MEMORY
    limits.job_limit = limit_bytes
    _check(_set(job, 9, C.byref(limits), C.sizeof(limits)))
    connection = (H * 2)(1, port)
    _check(_set(job, 7, connection, C.sizeof(connection)))  # AssociateCompletionPort


def _memory_refused(port):
    # Job high-water marks can include denied requests. Use the actual limit event.
    msg, key, pointer = D(), S(), P()
    while _event(port, C.byref(msg), C.byref(key), C.byref(pointer), 0):
        if msg.value in (9, 10):  # PROCESS_MEMORY_LIMIT / JOB_MEMORY_LIMIT
            return True
    _check(C.get_last_error() == 258)  # WAIT_TIMEOUT, no more messages
    return False


def _job_info(job, kind, cls):
    value = cls()
    _check(_query(job, kind, C.byref(value), C.sizeof(value), None))
    return value


@contextmanager
def _startup(job, log):
    size = S()
    _init(None, 2, 0, C.byref(size))
    _check(size.value > 0)
    attributes = C.create_string_buffer(size.value)
    with open(os.devnull, "rb") as null, Path(log).open("xb") as stream, ExitStack() as cleanup:
        _check(_init(attributes, 2, 0, C.byref(size)))
        cleanup.callback(_delete, attributes)
        handles = (H * 2)(*[msvcrt.get_osfhandle(f.fileno()) for f in (null, stream)])
        for handle in handles:
            os.set_handle_inheritable(handle, True)
            cleanup.callback(os.set_handle_inheritable, handle, False)
        owner = H(job)
        # PROC_THREAD_ATTRIBUTE_JOB_LIST and HANDLE_LIST. Never expose the job.
        _check(_update(attributes, 0, 0x2000D, C.byref(owner), C.sizeof(owner), None, None))
        _check(_update(attributes, 0, 0x20002, handles, C.sizeof(handles), None, None))
        st = _Startup()
        st.cb = C.sizeof(st)
        st.flags = 0x101  # USESTDHANDLES | USESHOWWINDOW, SW_HIDE
        st.stdin, st.stdout, st.stderr = handles[0], handles[1], handles[1]
        st.attributes = C.addressof(attributes)
        yield st


def _ready(handle, milliseconds):
    value = _wait(handle, milliseconds)
    _check(value in (0, 258))
    return value == 0


def _finish(job, handle):
    if not _ready(handle, 0) or _job_info(job, 1, _Accounting).active:
        _check(_terminate(job, 125))
    deadline = time.monotonic() + 10
    if not _ready(handle, 10000):
        raise TimeoutError("worker exit was not confirmed")
    while _job_info(job, 1, _Accounting).active:
        if time.monotonic() >= deadline:
            raise TimeoutError("worker job still has active processes")
        time.sleep(0.02)


def run(argv, *, cwd, env, log, cancel, limit_mb, timeout_s, on_tick):
    """Launch one direct command with a new log. Callback failures propagate after cleanup.

    limit_mb is a hard private-commit cap on the entire worker job in MiB.
    peak_mb is the main process's actual peak working set, measured from
    the kernel after exit. job_commit_mb and peak_process_mb are reported
    job and single-process commit high-water marks, which may include denied
    requests. Each invocation owns only its own job.
    """
    if not argv or isinstance(argv, (str, bytes)) or not Path(argv[0]).is_absolute():
        raise ValueError("expected an argv list with an absolute executable")
    if not all(math.isfinite(x) and x > 0 for x in (limit_mb, timeout_s)):
        raise ValueError("positive finite memory and time limits required")
    if not 1 <= int(limit_mb * MIB) < 2 ** (8 * C.sizeof(S)):
        raise ValueError("invalid memory limit")
    command = subprocess.list2cmdline([str(a) for a in argv])
    if "\0" in command or any(not k or "=" in k or "\0" in k or "\0" in str(v) for k, v in env.items()):
        raise ValueError("invalid argument or environment")
    envtext = "\0".join(f"{k}={v}" for k, v in sorted(env.items(), key=lambda x: x[0].upper()))
    environment = C.create_unicode_buffer(envtext + "\0\0")
    start = time.monotonic()
    if cancel():
        return dict(status="cancelled", exit_code=None, pid=None, elapsed_s=0.0,
                    peak_mb=0.0, peak_process_mb=0.0, job_commit_mb=0.0)
    with ExitStack() as handles:
        port = _check(_port(H(-1), None, 0, 1))
        handles.callback(_close, port)
        job = _check(_make(None, None))
        handles.callback(_close, job)
        _bind(job, int(limit_mb * MIB), port)
        info = _Info()
        with _startup(job, log) as startup:
            flags = subprocess.CREATE_NO_WINDOW | 0x80000 | 0x400  # STARTUPINFOEX, UNICODE
            _check(_spawn(str(argv[0]), C.create_unicode_buffer(command), None, None, True,
                          flags, environment, str(cwd), C.byref(startup), C.byref(info)))
            handles.callback(_close, info.process)
            _close(info.thread)

        def snapshot():
            limits = _job_info(job, 9, _Limits)
            stats = _Counters()
            stats.size = C.sizeof(stats)
            _check(_memory(info.process, C.byref(stats), stats.size))
            return dict(pid=info.pid, elapsed_s=round(time.monotonic() - start, 4),
                        peak_mb=round(stats.peak_ws / MIB, 4),
                        job_commit_mb=round(limits.job_peak / MIB, 4),
                        peak_process_mb=round(limits.process_peak / MIB, 4))

        status = None
        next_tick = start
        try:
            while True:
                now = time.monotonic()
                if now >= next_tick:
                    on_tick(snapshot())
                    next_tick = now + 0.25
                if _memory_refused(port):
                    status = "memory"
                elif cancel():
                    status = "cancelled"
                remaining = timeout_s - (time.monotonic() - start)
                if status:
                    break
                if remaining <= 0:
                    status = "timeout"
                    break
                if _ready(info.process, min(75, math.ceil(remaining * 1000))):
                    break
        finally:
            _finish(job, info.process)
        code = D()
        _check(_exit(info.process, C.byref(code)))
        if not status and _memory_refused(port):
            status = "memory"
        if not status:
            status = "ok" if code.value == 0 else "error"
        return dict(snapshot(), status=status, exit_code=code.value)
