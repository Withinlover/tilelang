"""Framework HCCL group for MC2: one driver process per rank.

    python -m tilelang.ascend.distributed.mc2_group --devices 0 1 \
        --driver mc2_all_reduce_distributed.py -- --engine aicpu_ts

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

from ._mc2_host import HcclGroup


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

    rendezvous = tempfile.mkdtemp(prefix="tl_mc2_")
    processes = []
    try:
        for rank in range(len(options.devices)):
            env = dict(
                os.environ,
                TL_MC2_DEVICES=",".join(str(device) for device in options.devices),
                TL_MC2_RANK=str(rank),
                TL_MC2_RENDEZVOUS=rendezvous,
            )
            processes.append(
                subprocess.Popen([sys.executable, options.driver, "--group", "tilelang.ascend.distributed.mc2_group", *driver_args], env=env)
            )
        codes = [process.wait() for process in processes]
    finally:
        shutil.rmtree(rendezvous, ignore_errors=True)
    sys.exit(max(codes))


if __name__ == "__main__":
    main()
