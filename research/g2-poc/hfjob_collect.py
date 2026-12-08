"""Fetch an HF Jobs log of the hfjob_run.py driver and save it: results/<target>-<stage>/{job.log,result.json}.
Usage: python3 hfjob_collect.py <target> <stage> <job id>   (the hf CLI prints the log; the BLOB is the compact result)"""
import base64, gzip, json, pathlib, re, subprocess, sys

target, stage, job = sys.argv[1], sys.argv[2], sys.argv[3]
out = pathlib.Path(__file__).resolve().parent / "results" / f"{target}-{stage}"
out.mkdir(parents=True, exist_ok=True)
log = subprocess.run(["/var/tmp/powerhouse/magi-venv/bin/hf", "jobs", "logs", job], capture_output=True, text=True, timeout=300).stdout
log = "\n".join(l for l in log.splitlines() if not re.search(r"token|secret", l, re.I))
(out / "job.log").write_text(log)
m = re.search(r"BLOB_BEGIN (\S+) \d+\n(.*?)\nBLOB_END", log, re.S)
if m:
    obj = json.loads(gzip.decompress(base64.b64decode("".join(m.group(2).split()))))
    (out / "result.json").write_text(json.dumps(obj, indent=1))
    print("saved", out / "result.json", "runs", sorted(obj["runs"]))
else:
    print("no BLOB in log; ROW lines:", sum(l.startswith("ROW ") for l in log.splitlines()))
