"""How many threads or processes a stage uses, and one BLAS thread in each of them."""
import contextlib
import os


def workers(jobs=0):
    """How many threads or processes: `jobs`, or with 0 or less every CPU this process may use."""
    if int(jobs) > 0:
        return int(jobs)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:                                # not Linux
        return os.cpu_count() or 1


def one_blas_thread():
    """A context in which every BLAS call uses the thread it is called from.  Threads or processes that each start a BLAS
    of as many threads as the machine has cores spend their time waiting for one another, and OMP_NUM_THREADS set from
    inside a program changes nothing once numpy is loaded."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(limits=1)


def worker_init():
    """For a pool of processes: one BLAS thread in each, for as long as it lives."""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass
