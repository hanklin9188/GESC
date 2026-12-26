"""Collect real NCU local traffic and shared memory metrics when permitted."""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


def kernel():
    import torch as t

    from gesc.cache import Cache
    from gesc.metric import spin

    x = t.randn(1, 1, 8192, 128, device="cuda")
    v = t.randn_like(x, dtype=t.bfloat16)
    omega = t.logspace(0, -4, 64, device="cuda")
    g = spin(
        t.randn(384, 128, device="cuda"), t.ones(128, device="cuda"), omega, 1, 8192
    )
    cache = Cache(g, omega, 512, 64, "triton")
    cache.push(x.bfloat16(), v, x.bfloat16())
    t.cuda.synchronize()


if __name__ == "__main__":
    if sys.argv[1] == "kernel":
        kernel()
    else:
        out = Path(sys.argv[1])
        out.mkdir(parents=True, exist_ok=True)
        metrics = [
            "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
            "launch__shared_mem_per_block",
        ]
        data = {"status": "unavailable"}
        if shutil.which("ncu"):
            cmd = [
                "ncu",
                "--csv",
                "--page",
                "raw",
                "--print-units",
                "base",
                "--kernel-name",
                "regex:.*_tile.*",
                "--launch-count",
                "1",
                "--metrics",
                ",".join(metrics),
                sys.executable,
                "-m",
                "scripts.profile",
                "kernel",
            ]
            proc = subprocess.run(
                cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
            (out / "ncu.csv").write_text(proc.stdout)
            if "ERR_NVGPUCTRPERM" in proc.stdout:
                data["reason"] = "ERR_NVGPUCTRPERM"
            if proc.returncode == 0:
                rows = list(csv.reader(proc.stdout.splitlines()))
                for i, r in enumerate(rows):
                    if all(m in r for m in metrics):
                        for a in rows[i + 1 :]:
                            try:
                                vals = [
                                    float(a[r.index(m)].replace(",", ""))
                                    for m in metrics
                                ]
                                data = dict(
                                    status="ok",
                                    local_sector_bytes=sum(vals[:2]) * 32,
                                    shared_bytes=vals[2],
                                )
                                break
                            except (ValueError, IndexError):
                                continue
        print("NCU", data)
        (out / "profile.json").write_text(json.dumps(data))
