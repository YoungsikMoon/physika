#!/usr/bin/env python3
"""Tests side by side on a large machine: each on 16 cores, or TEST_CORES, those with the least to do.

cores.py COMMAND ... runs a command so, few() this process. The cloth library takes a thread for each core that it may use,
whatever OMP_NUM_THREADS says, so a dozen tests started a dozen times all there are."""
import os
import random
import sys
import time


def quiet(n):
    """The n cores that did least in the last moment."""
    def idle():
        rows = [r.split() for r in open('/proc/stat') if r.startswith('cpu') and r[3].isdigit()]
        return {int(r[0][3:]): int(r[4]) + int(r[5]) for r in rows}
    may = os.sched_getaffinity(0)
    if len(may) <= n:
        return may
    a = idle()
    time.sleep(.2 + .2 * random.random()) # those started together don't all see the same
    b = idle()
    return set(sorted(may, key=lambda k: (a.get(k, 0) - b.get(k, 0), random.random()))[:n])


def few():
    if not hasattr(os, 'sched_setaffinity'): # Mac, Windows
        return
    n = int(os.environ.get('TEST_CORES', 16))
    cores = quiet(n)
    for thread in os.listdir('/proc/self/task'): # Blender has started some already
        try:
            os.sched_setaffinity(int(thread), cores)
        except ProcessLookupError:
            pass
    os.environ.setdefault('OMP_NUM_THREADS', str(n))


if __name__ == '__main__':
    few()
    os.execvp(sys.argv[1], sys.argv[1:])
