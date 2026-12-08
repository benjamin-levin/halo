# opt-gemma: Gemma 4 26B-A4B, MTP drafter + one-step async GRPO

google/gemma-4-26B-A4B-it (rev 4d7ae498), online GRPO with LoRA (r 16) on GSM8K, 16 completions a step (4 prompts x 4), up to 1024 tokens, lr 1e-5, 12 steps, measured on steps 3 to 12. 2x H200 on Hugging Face Jobs: GPU 0 serves rollouts (vLLM 0.32.0), GPU 1 trains. Every arm runs `scripts/benchmarks/rollout_draft/configs/gemma4-26b-a4b-online-grpo-lora12.yaml`. Base = the unchanged base commit `db5cca3f` with a plain server. Draft = Google's released MTP drafter `google/gemma-4-26B-A4B-it-assistant` (rev 6e5aaaf4), frozen, 3 tokens deep (vLLM `gemma4_mtp`).

## Judged pairs (kit `judge_rl_point`, medians, 3 interleaved launches a side, one job each)

| Pair | Base | Head | Speedup | Noise margin | Reward (head / floor) | Logprob gap (head / ceiling) | Length (head / floor) |
|---|---|---|---|---|---|---|---|
| MTP drafter + async vs plain (headline, HF job `6b179f96ee3e16bc21b57651`) | 0.6631 | 1.3417 | **2.02x** | 0.104 | 0.800 / 0.755 pass | 0.00776 / 0.00856 pass | 729 / 684 pass |
| MTP drafter alone, sync (on-policy) vs plain (HF job `6b179f9fd4e4160c7621023d`) | 0.6542 | 0.9212 | 1.41x | 0.031 | 0.781 / 0.738 pass | 0.00776 / 0.00876 pass | 724 / 687 pass |

Workload passes in both pairs (same config file and training arguments). Means: plain 0.660 ± 0.005 and 0.653 ± 0.006, drafter + async 1.343 ± 0.054, drafter alone 0.923 ± 0.006 samples/s/GPU.

## Where the speedup comes from
- The released MTP drafter alone, on-policy: 1.41x. Serving it is a server flag the base commit already supports.
- The one-step async overlap on top: 1.46x more (0.921 -> 1.342), our change; 2.02x over plain in total.

## Launch times and the judges' 2+2 rerun
Server and trainer start together. Per launch (headline job): plain 400 s cold (download + compile), 258-262 s warm; drafter + async 242 s cold, 182-188 s warm. Base, base, head, head: about 18 minutes.

## Smoke (earlier, 4 steps, n=1)
`results/gemma-smoke/`: 1.85x, acceptance 3.3-3.5 of 4, gap 0.0086 vs 0.0090.

## Cost
Smoke about $2.2, headline job 27 min about $4.4, drafter-only job 29 min about $4.9 (h200x2 at $10/h): about $11.5.
