"""Framework HCCL group for MC2: one driver process per rank.

    python -m tilelang.ascend.distributed.mc2_group --devices 0 1 \
        --driver testing/ascend/target/test_mc2_all_reduce.py -- --engine aicpu_ts

Every rank reads TL_MC2_DEVICES, TL_MC2_RANK and TL_MC2_RENDEZVOUS, so a driver
can also be started by hand or by a scheduler that sets those variables itself.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

from ._mc2_host import HcclGroup

ATTEMPT_TIMEOUT = float(os.environ.get("TL_MC2_ATTEMPT_TIMEOUT", "60"))
MAX_ATTEMPTS = max(1, int(os.environ.get("TL_MC2_ATTEMPTS", "5")))


def _run_attempt(devices, driver, driver_args, rendezvous):
    processes = []
    try:
        for rank in range(len(devices)):
            env = dict(
                os.environ,
                TL_MC2_DEVICES=",".join(str(device) for device in devices),
                TL_MC2_RANK=str(rank),
                TL_MC2_RENDEZVOUS=rendezvous,
            )
            processes.append(
                subprocess.Popen(
                    [sys.executable, driver, "--group", "tilelang.ascend.distributed.mc2_group", *driver_args],
                    env=env,
                    start_new_session=True,
                )
            )
        codes = [None] * len(processes)
        deadline = time.monotonic() + ATTEMPT_TIMEOUT
        failed = False
        while True:
            for index, process in enumerate(processes):
                if codes[index] is not None:
                    continue
                code = process.poll()
                if code is not None:
                    codes[index] = code
                    if code != 0:
                        failed = True
            if all(code is not None for code in codes):
                return codes
            if failed or time.monotonic() >= deadline:
                break
            time.sleep(0.2)
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()
        for index, process in enumerate(processes):
            if codes[index] is None:
                codes[index] = process.wait()
        return codes
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()


def make_group():
    """Create this process's HCCL group from the environment."""
    devices = [int(value) for value in os.environ.get("TL_MC2_DEVICES", "0,1").split(",")]
    rank = int(os.environ.get("TL_MC2_RANK", "0"))
    rendezvous = os.environ.get("TL_MC2_RENDEZVOUS") or tempfile.mkdtemp(prefix="tl_mc2_")
    return HcclGroup(devices, rank, rendezvous)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--driver", required=True, help="driver script that takes --group MODULE[:FACTORY]")
    parser.add_argument("driver_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    driver_args = [arg for arg in options.driver_args if arg != "--"]

    codes = [1]
    for attempt in range(1, MAX_ATTEMPTS + 1):
        rendezvous = tempfile.mkdtemp(prefix="tl_mc2_")
        try:
            codes = _run_attempt(options.devices, options.driver, driver_args, rendezvous)
        finally:
            shutil.rmtree(rendezvous, ignore_errors=True)
        if max(codes) == 0:
            break
        if attempt < MAX_ATTEMPTS:
            print(
                f"[mc2_group] attempt {attempt}/{MAX_ATTEMPTS} failed "
                f"(codes={codes}), retrying",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(1.0)
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
