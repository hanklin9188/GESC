"""Optional NVIDIA counters. Failure to access hardware never counts as zero spills."""

import json
import shutil
import subprocess
import sys
from pathlib import Path


def workload():
    import torch as t

    from gesc.cache import Options, append, compact
    from gesc.kernels.attention import decode

    k, v = t.randn(2, 1, 8, 4096, 128, device="cuda", dtype=t.bfloat16)
    q = t.randn(1, 24, 64, 128, device="cuda", dtype=t.bfloat16)
    x, _ = compact(append(None, k, v), q, Options(512, tile=64))
    decode(q[:, :, -1:], x.k, x.v, x.n.float().log())
    t.cuda.synchronize()


def run(out):
    if not shutil.which("ncu"):
        return dict(status="ncu unavailable")
    cmd = [
        "ncu",
        "--csv",
        "--print-units",
        "base",
        "--kernel-name",
        "regex:.*(_reduce|_decode|_level).*",
        "--launch-count",
        "1",
        "--mode",
        "launch-and-attach",
        "--metrics",
        ",".join(
            [
                "launch__registers_per_thread",
                "launch__shared_mem_per_block",
                "sm__warps_active.avg.pct_of_peak_sustained_active",
                "dram__bytes.sum",
                "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
                "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
            ]
        ),
        sys.executable,
        "-m",
        "scripts.profile",
        "kernel",
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out / "ncu.csv").write_text(p.stdout)
    if "ERR_NVGPUCTRPERM" in p.stdout:
        return dict(status="ERR_NVGPUCTRPERM")
    return dict(
        status="inspect ncu.csv" if p.returncode == 0 else "ncu failed",
        code=p.returncode,
    )


if __name__ == "__main__":
    if sys.argv[1] == "kernel":
        workload()
    else:
        out = Path(sys.argv[1])
        (out / "profile.json").write_text(json.dumps(run(out)))
