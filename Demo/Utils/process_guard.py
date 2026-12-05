"""
Helpers that keep the pipeline's child processes from outliving the GUI.

`daemon=True` multiprocessing children are only cleaned up when the parent
Python interpreter exits normally. If the GUI crashes, is killed, or aborts,
they keep running and keep holding FIFOs and ports (e.g. the WebRTC server
on 8889). The kernel's parent-death signal (Linux prctl PR_SET_PDEATHSIG)
closes that gap: the child gets SIGTERM as soon as its parent dies.

Note: the signal fires when the *thread* that created the child exits, so
start children from a long-lived thread (the GUI main thread, or a child
process's main thread) — which is what the pipeline does.
"""

import ctypes
import os
import signal
import sys

_PR_SET_PDEATHSIG = 1

try:
    # Bind prctl now, in the parent: the Popen preexec hook then runs no
    # dlopen() between fork() and exec().
    _prctl = ctypes.CDLL(None, use_errno=True).prctl if sys.platform.startswith("linux") else None
except Exception:
    _prctl = None


def set_parent_death_signal(sig=signal.SIGTERM):
    """Ask the kernel to send `sig` to this process when its parent dies."""
    if _prctl is None:
        return False
    try:
        return _prctl(_PR_SET_PDEATHSIG, int(sig), 0, 0, 0) == 0
    except Exception:
        return False


def die_with_parent(sig=signal.SIGTERM):
    """
    Call first thing in a multiprocessing child target. Also exits right away
    if the parent already died before the request took effect.
    """
    set_parent_death_signal(sig)
    try:
        import multiprocessing

        parent = multiprocessing.parent_process()
        if parent is not None and os.getppid() != parent.pid:
            os._exit(0)
    except Exception:
        pass


def popen_die_with_parent_kwargs():
    """
    Extra subprocess.Popen kwargs so the child gets SIGTERM if we die.
    Empty on platforms without prctl.
    """
    if _prctl is None:
        return {}
    parent_pid = os.getpid()
    prctl = _prctl

    def _preexec():
        prctl(_PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
        if os.getppid() != parent_pid:  # parent died between fork and prctl
            os._exit(0)

    return {"preexec_fn": _preexec}


def wake_fifo_reader(path):
    """
    Unblock a process stuck in open(path, 'r') on a FIFO that has no writer:
    briefly open (and close) the write end. The reader's open() returns and
    its next read() sees EOF, so it gets back to checking its stop flag.
    Harmless if nobody is waiting or a real writer is connected.
    """
    try:
        fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return False  # ENXIO: no reader waiting; ENOENT: no FIFO
    os.close(fd)
    return True


def terminate_tree(pid, timeout=2.0, include_root=False):
    """SIGTERM the descendants of `pid` (and optionally pid), SIGKILL stragglers."""
    try:
        import psutil

        root = psutil.Process(pid)
        procs = root.children(recursive=True)
        if include_root:
            procs.append(root)
    except Exception:
        return []
    return _terminate(procs, timeout)


def terminate_child_processes(timeout=2.0, exclude=("resource_tracker",)):
    """
    Last-resort sweep: stop every remaining descendant of this process
    (except multiprocessing's resource tracker, which exits on its own).
    Returns descriptions of the processes that had to be stopped.
    """
    try:
        import psutil

        procs = []
        for proc in psutil.Process().children(recursive=True):
            try:
                cmdline = " ".join(proc.cmdline())
            except Exception:
                cmdline = ""
            if any(token in cmdline for token in exclude):
                continue
            procs.append(proc)
    except Exception:
        return []
    return _terminate(procs, timeout)


def _terminate(procs, timeout):
    import psutil

    described = []
    for proc in procs:
        try:
            described.append(f"{proc.pid} {' '.join(proc.cmdline())[:100]}")
            proc.terminate()
        except psutil.NoSuchProcess:
            pass
        except Exception:
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for proc in alive:
        try:
            proc.kill()
        except Exception:
            pass
    if alive:
        psutil.wait_procs(alive, timeout=1.0)
    return described
