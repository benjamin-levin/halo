"""CPU checks for opt-gpt-oss (image python, cwd = the tree under test). Usage: gptoss_probe.py <head dir or id> [rev]
Run as G2_TARGET=gptoss. Checks: the config parses with each arm's HALO_ROLLOUT_DRAFT, the draft request is accepted for
the gpt_oss config, the public head loads strictly (single model.safetensors, expected keys, vocab == the model's), a CPU
forward, the tokenizer/chat template renders, and the harness's server command and plan."""
import json
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_halo as ph  # noqa: E402
import e2e_common as ec  # noqa: E402


def head(src, rev):
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from halo.models.draft.eagle3_head import load_eagle3_head

    cfg = AutoConfig.from_pretrained(ec.MODEL, revision=ec.MODEL_REV)
    tv = cfg.vocab_size
    h, config = load_eagle3_head(src, rev, target_vocab=tv)
    taps = h.tap_layers
    n = sum(p.numel() for p in h.parameters())
    print(f"PASS head loads strictly: {n / 1e6:.1f}M params, taps {taps}, arch {config.get('architectures')}, head vocab {config.get('vocab_size')} == target {tv}: {config.get('vocab_size') == tv}")
    t = h.draft_target_ids()
    ok = bool((t >= 0).all() and (t < tv).all() and t.unique().numel() == t.numel())
    print("PASS" if ok else "FAIL", "d2t maps draft ids to distinct in-vocabulary target ids", int(h.d2t.numel()))
    hs = cfg.hidden_size
    with torch.no_grad():
        out = h(torch.randn(1, 8, 3 * hs), torch.randn(1, 8, hs), torch.arange(8)[None], torch.ones(1, 8, dtype=torch.bool))
    print("PASS head forward on CPU ->", tuple(out.shape), "target layers", cfg.num_hidden_layers, "hidden", hs)
    print("INFO pushed tensor names:", [k for k, _ in h.named_engine_tensors()])
    tok = AutoTokenizer.from_pretrained(ec.MODEL, revision=ec.MODEL_REV)
    tpl = open("jinja-templates/gpt-oss/gpt-oss-harmony.jinja").read()
    r = tok.apply_chat_template([{"role": "system", "content": "S"}, {"role": "user", "content": "2+2?"}], tokenize=False,
                                add_generation_prompt=True, chat_template=tpl)
    print("PASS harmony template renders:", repr(r[-160:]), "| len(tokenizer)", len(tok), "<= vocab", tv)


if __name__ == "__main__":
    src = sys.argv[1]
    rev = sys.argv[2] if len(sys.argv) > 2 else None
    cfgp = ec.GPTOSS_CONFIG
    ph.section("stack")
    ph.guarded(ph.stack)
    ph.section("script imports")
    ph.guarded(ph.script_imports)
    arms = {}
    for arm, sp in ec.GPTOSS_ARM_SPECS.items():
        env_draft = sp["draft"]
        ph.section(f"config {arm} (HALO_ROLLOUT_DRAFT={env_draft})")
        if env_draft:
            os.environ["HALO_ROLLOUT_DRAFT"] = env_draft
        else:
            os.environ.pop("HALO_ROLLOUT_DRAFT", None)
        ph.guarded(ph.parse_arm, cfgp, arm, [])
    os.environ.pop("HALO_ROLLOUT_DRAFT", None)
    ph.section("data")
    ph.guarded(ph.data, cfgp)
    ph.section("eagle3 head")
    ph.guarded(head, src, rev)
    ph.section("server commands")
    for arm, sp in ec.GPTOSS_ARM_SPECS.items():
        print(arm, " ".join(ec.server_cmd("plain" if not sp["server"] else arm, sp["server"] or "zhuyksir", max_len=2048)))
