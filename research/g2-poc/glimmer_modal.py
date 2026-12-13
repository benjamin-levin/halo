"""opt-meta workload B split over two Modal workspaces: one arm per job on 8x H200 (GPU 0 the vLLM server, GPUs 1-7
the full fine-tune trainer, as on HF h200x8), each job running hfjob_run.py exactly as an HF job does, then judged
with kit/judge_split.py --screen. Base (plain) and head (dflash_auto) run the same staged trees and the same image.

    python glimmer_modal.py --arm base                       # FREE: the plan and the cost
    G2_STAGE=<dir> modal run glimmer_modal.py::prefetch      # CPU only (cents): the weights onto the hf-cache volume
    G2_STAGE=<dir> G2_OUT=<dir> modal run glimmer_modal.py::main --arm base --go   # PAID: needs Ben's OK

G2_STAGE is hf_jobs.sh's staging directory (its up/ holds head.tgz and base.tgz, as the HF job's /repo); sh /tmp/gsplit.sh
drives all of it (MODAL_PROFILE picks the workspace).
"""

from __future__ import annotations

import base64
import gzip
import json
import os
import pathlib
import re
import subprocess
import sys

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"  # e2e_common.HALO_IMAGE: the layer both workspaces cached
CAP_MIN = 24  # the split settings' cap_min (asserted below, where the kit is importable)
ARMS = {"base": ("glimmer_fullB_base", "plain"), "head": ("glimmer_fullB_head", "dflash_auto")}
GPUS, CPU, MEM_GIB = 8, 48, 256
H200_PER_HOUR, CPU_CORE_PER_HOUR, MEM_GIB_PER_HOUR = 4.99, 0.0473, 0.008  # fastmodal / g2_poc.py list prices
RATE = GPUS * H200_PER_HOUR + CPU * CPU_CORE_PER_HOUR + MEM_GIB * MEM_GIB_PER_HOUR
REPOS = (("meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"),
         ("meta-models/Muse-Glimmer-30B-assistant", "c676cce91658f9568aaf264a416211e2782735b7"))

HERE = pathlib.Path(__file__).resolve().parent
if (HERE / "kit").is_dir():  # locally: the plan must match the kit's settings
    sys.path.insert(0, str(HERE / "kit"))
    os.environ.setdefault("G2_TARGET", "glimmer")
    import e2e_common as ec  # noqa: E402

    assert ec.HALO_IMAGE == HALO_IMAGE
    assert (ec.MODEL, ec.MODEL_REV) == REPOS[0], (ec.MODEL, ec.MODEL_REV)
    for _s, _arm in ARMS.values():
        assert ec.SETTINGS[_s]["cap_min"] == CAP_MIN and [a for a, _ in ec.SETTINGS[_s]["sequence"]] == [_arm], _s
        assert ec.SETTINGS[_s]["trainer_gpus"] + 1 == GPUS, _s

STAGE = os.environ.get("G2_STAGE", "")
# The same first layers as g2_poc.py's image (a cache hit in both workspaces), then the staged tarballs at /repo.
image = (modal.Image.from_registry(HALO_IMAGE).entrypoint([])
         .run_commands('command -v python >/dev/null || ln -sf "$(command -v python3)" /usr/local/bin/python'))
if STAGE:
    image = image.add_local_dir(f"{STAGE}/up", "/repo")
app = modal.App("glimmer-split")
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
_SPEC = dict(image=image, volumes={"/cache": hf_cache}, max_containers=1)


def _job(setting: str) -> dict:
    """hfjob_run.py as the HF job runs it, the weights read from the volume; the full log back to the caller."""
    cmd = ("mkdir -p /work/head && tar -xzf /repo/head.tgz -C /work/head && "
           f"python3 -u /work/head/research/g2-poc/hfjob_run.py {setting} {CAP_MIN}")
    p = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "G2_HF_HOME": "/cache/hf"})
    lines = []
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return {"rc": p.wait(), "log": "".join(lines)}


@app.function(gpu=f"H200:{GPUS}", cpu=CPU, memory=MEM_GIB * 1024, timeout=CAP_MIN * 60, **_SPEC)
def split_base() -> dict:
    return _job(ARMS["base"][0])


@app.function(gpu=f"H200:{GPUS}", cpu=CPU, memory=MEM_GIB * 1024, timeout=CAP_MIN * 60, **_SPEC)
def split_head() -> dict:
    return _job(ARMS["head"][0])


@app.function(cpu=4, memory=16 * 1024, timeout=1500, **_SPEC)
def prefetch_weights() -> str:
    os.environ["HF_HOME"] = "/cache/hf"
    from huggingface_hub import snapshot_download

    paths = [snapshot_download(r, revision=v, ignore_patterns=["consolidated*"]) for r, v in REPOS]
    hf_cache.commit()
    return "\n".join(paths)


def plan(arm: str) -> str:
    setting = ARMS[arm][0]
    return (f"PLAN: {setting} ({ARMS[arm][1]}) on {GPUS}x H200 + {CPU} cores + {MEM_GIB} GiB at ${RATE:.2f}/h, "
            f"hard timeout {CAP_MIN} min -> worst case ${CAP_MIN / 60 * RATE:.2f}; expected ~12 min -> ~${12 / 60 * RATE:.2f}")


def save(res: dict, out: pathlib.Path) -> None:
    """job.log (tokens filtered) and, from the BLOB hfjob_run.py prints, result.json in hfjob_collect.py's shape."""
    out.mkdir(parents=True, exist_ok=True)
    log = "\n".join(l for l in res["log"].splitlines() if not re.search(r"token|secret", l, re.I))
    (out / "job.log").write_text(log)
    m = re.search(r"BLOB_BEGIN (\S+) \d+\n(.*?)\nBLOB_END", log, re.S)
    if m:
        obj = json.loads(gzip.decompress(base64.b64decode("".join(m.group(2).split()))))
        (out / "result.json").write_text(json.dumps(obj, indent=1))
        print("saved", out / "result.json", "runs", sorted(obj["runs"]))
    else:
        print("no BLOB in the log:", out / "job.log")


@app.local_entrypoint()
def prefetch():
    print(prefetch_weights.remote())


@app.local_entrypoint()
def main(arm: str = "base", go: bool = False):
    if arm not in ARMS:
        raise SystemExit(f"--arm from {sorted(ARMS)}")
    print(plan(arm))
    if not go:
        print("dry run only: add --go to launch (paid; needs Ben's OK)")
        return
    if not STAGE or not os.path.isfile(f"{STAGE}/up/head.tgz") or not os.path.isfile(f"{STAGE}/up/base.tgz"):
        raise SystemExit("set G2_STAGE to hf_jobs.sh's staging directory (up/head.tgz, up/base.tgz)")
    res = (split_base if arm == "base" else split_head).remote()
    save(res, pathlib.Path(os.environ.get("G2_OUT", str(HERE / "results" / f"glimmer-fullB-{arm}"))))
    print(f"[split] {arm} rc={res['rc']}")
    if res["rc"]:
        raise SystemExit(res["rc"])


if __name__ == "__main__":
    for a in ARMS:
        print(plan(a))
