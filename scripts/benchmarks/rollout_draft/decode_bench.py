#!/usr/bin/env python3
"""Rollout-server decode throughput with and without a speculative draft, at an RL recipe's rollout shape.

A round is one on-policy GRPO generation: ``concurrency / generations_per_prompt`` prompts, each sampled
``generations_per_prompt`` times, all sent at once and waited for, so the batch drains as sequences finish, as it
does in training. A repeat is ``rounds_per_repeat`` rounds over the same fixed prompts and per-request seeds; tok/s is
the repeat's completion tokens over its wall time. Acceptance comes from the engine's own counters (vLLM ``/metrics``)
read around each repeat. Standard library only, so it runs on the host, in the Halo image or in the vLLM image.

    python decode_bench.py measure --config C --url http://127.0.0.1:8000 --out plain.json [--label plain]
    python decode_bench.py ab --config C --out-dir DIR [--launcher compose|process] [--mode decode|e2e]
    python decode_bench.py compare plain.json draft.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_METRIC_LINE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>\S+)")
_LABEL = re.compile(r'(\w+)="([^"]*)"')
_DRAFTS = "vllm:spec_decode_num_drafts_total"
_DRAFT_TOKENS = "vllm:spec_decode_num_draft_tokens_total"
_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
_ACCEPTED_PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
_GENERATED = "vllm:generation_tokens_total"
# Per-sequence latency histograms (``_sum`` and ``_count``): the interval between a request's output steps, and each
# request's whole decode phase. Round tok/s hides the steady state, as a round drains to its longest completions.
_ITL = "vllm:inter_token_latency_seconds"
_DECODE_TIME = "vllm:request_decode_time_seconds"
_FINISHED = "vllm:request_success_total"
_HISTOGRAMS = tuple(f"{name}_{part}" for name in (_ITL, _DECODE_TIME) for part in ("sum", "count"))
# Defaults of the config's ``request_timeout_s`` and ``ready_timeout_s``: a drafter that hangs the engine (one did, at
# k=8) fails the run by name instead of holding the GPU.
_REQUEST_TIMEOUT_S = 900
_READY_TIMEOUT_S = 900
# A short generation every launch must finish before measuring, since /health answers while decode is wedged.
_PROBE_TOKENS = 32
_PROBE_TIMEOUT_S = 120


# ---------------------------------------------------------------------------------------------------------------
# One server
# ---------------------------------------------------------------------------------------------------------------
def _http_json(url: str, payload: dict | None = None, timeout: float = 60) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read())


def read_spec_counters(url: str) -> dict[str, float]:
    """The engine's draft counters summed over engines and models; per-position ones keyed ``<name>/<position>``."""
    with urllib.request.urlopen(f"{url}/metrics", timeout=30) as reply:
        text = reply.read().decode()
    counters: dict[str, float] = {}
    for line in text.splitlines():
        match = _METRIC_LINE.match(line)
        if match is None or line.startswith("#"):
            continue
        name = match["name"]
        if name not in (_DRAFTS, _DRAFT_TOKENS, _ACCEPTED, _ACCEPTED_PER_POS, _GENERATED, _FINISHED, *_HISTOGRAMS):
            continue
        labels = dict(_LABEL.findall(match["labels"] or ""))
        key = f"{name}/{labels['position']}" if name == _ACCEPTED_PER_POS else name
        counters[key] = counters.get(key, 0.0) + float(match["value"])
    return counters


def latency_from(before: dict[str, float], after: dict[str, float]) -> dict:
    """The server's own per-sequence view of one window: mean inter-token latency (an output step, which carries the
    accepted draft too) and decode milliseconds per generated token, each ``None`` where the server reports none."""

    def delta(key: str) -> float:
        return after.get(key, 0.0) - before.get(key, 0.0)

    itl = delta(f"{_ITL}_sum") / delta(f"{_ITL}_count") * 1e3 if delta(f"{_ITL}_count") > 0 else None
    decoded = delta(_GENERATED) - delta(_FINISHED)
    per_token = (
        delta(f"{_DECODE_TIME}_sum") / decoded * 1e3 if decoded > 0 and delta(f"{_DECODE_TIME}_count") else None
    )
    return {"server_itl_ms": itl, "decode_ms_per_token": per_token}


def acceptance_from(before: dict[str, float], after: dict[str, float]) -> dict:
    """Mean acceptance length (1 + accepted per draft) and per-position acceptance over one window; empty when the
    server drafted nothing."""
    drafts = after.get(_DRAFTS, 0.0) - before.get(_DRAFTS, 0.0)
    if drafts <= 0:
        return {}
    accepted = after.get(_ACCEPTED, 0.0) - before.get(_ACCEPTED, 0.0)
    positions = sorted(int(key.rsplit("/", 1)[1]) for key in after if key.startswith(_ACCEPTED_PER_POS + "/"))
    per_position = [
        (after[f"{_ACCEPTED_PER_POS}/{p}"] - before.get(f"{_ACCEPTED_PER_POS}/{p}", 0.0)) / drafts for p in positions
    ]
    draft_tokens = after.get(_DRAFT_TOKENS, 0.0) - before.get(_DRAFT_TOKENS, 0.0)
    return {
        "acceptance_length": 1.0 + accepted / drafts,
        "per_position": per_position,
        "draft_acceptance_rate": accepted / draft_tokens if draft_tokens else None,
        "drafts": drafts,
    }


def load_prompts(config: dict) -> list[str]:
    path = REPO_ROOT / config["prompts"]
    return [json.loads(line)["question"] for line in path.read_text().splitlines() if line.strip()]


def _round_requests(config: dict, prompts: list[str], round_index: int, offset: int) -> list[dict]:
    """The chat requests of one round; seeds depend only on the prompt's index, so both sides sample the same way."""
    per_round = config["concurrency"] // config["generations_per_prompt"]
    requests = []
    for slot in range(per_round):
        index = offset + round_index * per_round + slot
        messages = [{"role": "user", "content": prompts[index % len(prompts)]}]
        if config.get("system_prompt"):
            messages.insert(0, {"role": "system", "content": config["system_prompt"]})
        requests.append(
            {
                "model": config["served_model"],
                "messages": messages,
                "n": config["generations_per_prompt"],
                "temperature": config["temperature"],
                "top_p": config.get("top_p", 1.0),
                "max_tokens": config["max_tokens"],
                "seed": config["seed"] + index,
            }
        )
    return requests


def run_round(url: str, requests: list[dict], timeout: float = _REQUEST_TIMEOUT_S) -> tuple[int, float, list[int]]:
    """Completion tokens, wall seconds and each completion's length of one round sent at once."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        replies = list(pool.map(lambda r: _http_json(f"{url}/v1/chat/completions", r, timeout=timeout), requests))
    seconds = time.perf_counter() - started
    lengths = []
    for reply in replies:
        choices = reply["choices"]
        total = reply["usage"]["completion_tokens"]
        lengths.extend([total / len(choices)] * len(choices))
    return sum(int(reply["usage"]["completion_tokens"]) for reply in replies), seconds, lengths


def measure(config: dict, url: str, label: str) -> dict:
    """``warmup_rounds`` on other prompts, then ``repeats`` timed repeats of the same ``rounds_per_repeat`` rounds."""
    prompts = load_prompts(config)
    timeout = config.get("request_timeout_s", _REQUEST_TIMEOUT_S)
    probe = {**_round_requests(config, prompts, 0, offset=0)[0], "n": 1, "max_tokens": _PROBE_TOKENS}
    _http_json(f"{url}/v1/chat/completions", probe, timeout=_PROBE_TIMEOUT_S)
    per_round = config["concurrency"] // config["generations_per_prompt"]
    timed_prompts = per_round * config["rounds_per_repeat"]
    for round_index in range(config["warmup_rounds"]):
        run_round(url, _round_requests(config, prompts, round_index, offset=timed_prompts), timeout)
    repeats = []
    for repeat in range(config["repeats"]):
        before = read_spec_counters(url)
        tokens, seconds, lengths = 0, 0.0, []
        for round_index in range(config["rounds_per_repeat"]):
            round_tokens, round_seconds, round_lengths = run_round(
                url, _round_requests(config, prompts, round_index, offset=0), timeout
            )
            tokens, seconds = tokens + round_tokens, seconds + round_seconds
            lengths += round_lengths
        after = read_spec_counters(url)
        row = {
            "repeat": repeat,
            "tokens": tokens,
            "seconds": seconds,
            "tok_s": tokens / seconds,
            "mean_completion_tokens": statistics.fmean(lengths),
            **latency_from(before, after),
            **acceptance_from(before, after),
        }
        repeats.append(row)
        print(f"[{label}] repeat {repeat}: {row['tok_s']:.1f} tok/s, {json.dumps(row)}", flush=True)
    rates = [row["tok_s"] for row in repeats]
    return {
        "label": label,
        "config": config,
        "repeats": repeats,
        "tok_s_mean": statistics.fmean(rates),
        "tok_s_stdev": statistics.stdev(rates) if len(rates) > 1 else 0.0,
    }


# ---------------------------------------------------------------------------------------------------------------
# Launching a server per side
# ---------------------------------------------------------------------------------------------------------------
def _extra_args(config: dict) -> list[str]:
    """Flags both launchers pass on top of the compose file's own: the recipe's and the pinned revision."""
    return [*config.get("server_args", []), *(["--revision", config["revision"]] if config.get("revision") else [])]


def _process_args(config: dict, draft: dict | None) -> list[str]:
    """``vllm serve`` flags matching ``docker-compose.vllm.yml``'s load-bearing ones. Prefix caching is off on both
    sides, as speculation needs it off, so the comparison isolates the draft."""
    args = [
        *("--port", str(config["port"]), "--dtype", "auto"),
        *("--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton"),
        *("--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--no-enable-prefix-caching"),
        *_extra_args(config),
    ]
    return args + (["--speculative-config", json.dumps(draft)] if draft is not None else [])


def _wait_ready(url: str, process: subprocess.Popen | None, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"the server exited with {process.returncode} before it was ready")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(5)
    raise TimeoutError(f"{url} was not ready within {timeout:.0f}s (the config's ready_timeout_s)")


class _Server:
    """``process``: ``vllm serve`` as a child (inside the vLLM image, e.g. a Modal or HF Jobs container).
    ``compose``: the repo's vLLM compose service on this host's GPUs (the judges' one-node rerun)."""

    def __init__(self, config: dict, draft: dict | None, launcher: str, log_path: Path):
        self.url = f"http://127.0.0.1:{config['port']}"
        self._launcher, self._log = launcher, log_path
        if launcher == "process":
            env = {**os.environ, "VLLM_SERVER_DEV_MODE": "1", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
            self._process = subprocess.Popen(
                ["vllm", "serve", config["model"], *_process_args(config, draft)],
                stdout=log_path.open("w"),
                stderr=subprocess.STDOUT,
                env=env,
            )
        else:
            self._process = None
            env = {
                **os.environ,
                "VLLM_MODEL": config["model"],
                "VLLM_PORT": str(config["port"]),
                "VLLM_PREFIX_CACHING_FLAG": "--no-enable-prefix-caching",
                "VLLM_EXTRA_ARGS": shlex.join(_extra_args(config)),
                "VLLM_TOOL_CALLING_FLAGS": "",
                # Empty drops the compose file's --speculative-config slot.
                "VLLM_SPECULATIVE_CONFIG": "" if draft is None else json.dumps(draft, separators=(",", ":")),
            }
            self._compose = ["docker", "compose", "-f", str(REPO_ROOT / "docker-compose.vllm.yml")]
            self._env = env
            subprocess.run([*self._compose, "up", "-d", "vllm-server"], check=True, env=env, cwd=REPO_ROOT)
        try:
            _wait_ready(self.url, self._process, config.get("ready_timeout_s", _READY_TIMEOUT_S))
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        else:
            with self._log.open("w") as log:
                subprocess.run([*self._compose, "logs", "vllm-server"], stdout=log, env=self._env, cwd=REPO_ROOT)
            subprocess.run([*self._compose, "down"], check=True, env=self._env, cwd=REPO_ROOT)


def _run_e2e(config: dict, side: str, draft: dict | None, out_dir: Path) -> dict:
    """The reference GRPO row's trainer against the running server, with its phase timers on; the kit's own
    ``rl_metrics.py`` reads the run. The draft side adds the matching ``rollout_draft_*`` keys."""
    e2e = config["e2e"]
    run_dir = out_dir / f"e2e-{side}"
    run_dir.mkdir(parents=True, exist_ok=True)
    overrides = list(e2e.get("overrides", []))
    if draft is not None:
        overrides += e2e.get("draft_overrides", [])
    command = [
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "--network=host",
        "--shm-size=64g",
        "-e",
        f"CUDA_VISIBLE_DEVICES={e2e['trainer_devices']}",
        "-e",
        "HF_HOME=/hf",
        "-v",
        f"{REPO_ROOT}:/workspace",
        "-v",
        f"{os.environ['HF_HOME']}:/hf",
        "-v",
        f"{run_dir}:{run_dir}",
        "-w",
        "/workspace",
        e2e["train_image"],
        "bash",
        "-lc",
        shlex.join(
            [
                "torchrun",
                f"--nproc_per_node={e2e['nproc']}",
                "scripts/training/grpo/online.py",
                e2e["config"],
                f"--output_dir={run_dir}",
                f"--vllm_server_port={config['port']}",
                *overrides,
            ]
        )
        + f" > {run_dir}/run.log 2>&1",
    ]
    subprocess.run(command, check=True)
    result = run_dir / "result.json"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/benchmarks/reference/rl_metrics.py"),
            "grpo-online",
            str(run_dir),
            "--config",
            str(REPO_ROOT / e2e["config"]),
            "--gpus",
            str(e2e["gpus"]),
            "--log",
            str(run_dir / "run.log"),
            "--out",
            str(result),
        ],
        check=True,
    )
    return json.loads(result.read_text())


def run_ab(config: dict, out_dir: Path, launcher: str, mode: str) -> dict:
    """``launches`` server launches per side, the side that starts first alternating per launch."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sides = {"plain": None, "draft": config["draft"]}
    results: dict[str, list] = {"plain": [], "draft": []}
    for launch in range(config["launches"]):
        order = ["plain", "draft"] if launch % 2 == 0 else ["draft", "plain"]
        for side in order:
            server = _Server(config, sides[side], launcher, out_dir / f"server-{side}-{launch}.log")
            try:
                if mode == "decode":
                    results[side].append(measure(config, server.url, f"{side}#{launch}"))
                else:
                    results[side].append(_run_e2e(config, f"{side}-{launch}", sides[side], out_dir))
            finally:
                server.stop()
    report = {"mode": mode, "config": config, "results": results}
    (out_dir / "ab.json").write_text(json.dumps(report, indent=1))
    if mode == "decode":
        print(summarize(results["plain"], results["draft"]))
    return report


# ---------------------------------------------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------------------------------------------
def _rates(runs: list[dict]) -> list[float]:
    return [row["tok_s"] for run in runs for row in run["repeats"]]


def summarize(plain: list[dict], draft: list[dict]) -> str:
    """Every repeat of both sides, the ratio of means and a Welch-style 95% band on it (delta method)."""
    base, head = _rates(plain), _rates(draft)
    lines = [
        f"plain tok/s: {', '.join(f'{r:.1f}' for r in base)}",
        f"draft tok/s: {', '.join(f'{r:.1f}' for r in head)}",
    ]
    ratio = statistics.fmean(head) / statistics.fmean(base)
    if len(base) > 1 and len(head) > 1:
        rel = (
            (statistics.variance(head) / len(head)) / statistics.fmean(head) ** 2
            + (statistics.variance(base) / len(base)) / statistics.fmean(base) ** 2
        ) ** 0.5
        lines.append(f"speedup {ratio:.3f}x (95% band {ratio * (1 - 1.96 * rel):.3f}-{ratio * (1 + 1.96 * rel):.3f})")
    else:
        lines.append(f"speedup {ratio:.3f}x")
    accepted = [row for run in draft for row in run["repeats"] if "acceptance_length" in row]
    if accepted:
        length = statistics.fmean(row["acceptance_length"] for row in accepted)
        depth = min(len(row["per_position"]) for row in accepted)
        per_position = [statistics.fmean(row["per_position"][p] for row in accepted) for p in range(depth)]
        lines.append(f"acceptance length {length:.3f}; per position {', '.join(f'{p:.3f}' for p in per_position)}")
    for side, runs in (("plain", plain), ("draft", draft)):
        per_token = [
            row["decode_ms_per_token"] for run in runs for row in run["repeats"] if row.get("decode_ms_per_token")
        ]
        itl = [row["server_itl_ms"] for run in runs for row in run["repeats"] if row.get("server_itl_ms")]
        if per_token:
            lines.append(
                f"{side} steady state: {statistics.fmean(per_token):.2f} ms per token per sequence"
                + (f", server ITL {statistics.fmean(itl):.2f} ms" if itl else "")
            )
    lengths = [statistics.fmean(row["mean_completion_tokens"] for row in run["repeats"]) for run in plain + draft]
    lines.append(f"mean completion tokens per launch (plain..., draft...): {', '.join(f'{x:.0f}' for x in lengths)}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("measure", help="measure a running server")
    one.add_argument("--config", type=Path, required=True)
    one.add_argument("--url", default=None)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--label", default="server")
    ab = sub.add_parser("ab", help="launch the server plain and with the draft, and measure both")
    ab.add_argument("--config", type=Path, required=True)
    ab.add_argument("--out-dir", type=Path, required=True)
    ab.add_argument("--launcher", choices=("compose", "process"), default="compose")
    ab.add_argument("--mode", choices=("decode", "e2e"), default="decode")
    both = sub.add_parser("compare", help="compare two measure results")
    both.add_argument("plain", type=Path)
    both.add_argument("draft", type=Path)
    cli = parser.parse_args()
    if cli.command == "compare":
        print(summarize([json.loads(cli.plain.read_text())], [json.loads(cli.draft.read_text())]))
        return
    config = json.loads(cli.config.read_text())
    if cli.command == "measure":
        result = measure(config, cli.url or f"http://127.0.0.1:{config['port']}", cli.label)
        cli.out.write_text(json.dumps(result, indent=1))
    else:
        run_ab(config, cli.out_dir, cli.launcher, cli.mode)


if __name__ == "__main__":
    main()
