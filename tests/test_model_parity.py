"""Packed multi-adapter forward/backward == HF Qwen3 + PEFT, adapter by adapter (CPU, fp32)."""
import pytest
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from service.engine import Adapter
from service.formatting import Formatter
from service.model import Base, Batch, Forward

ROWS = [
    {"instruction": "Name three colours.", "output": "Red, green and blue."},
    {"instruction": "Summarise", "input": "The cat sat on the mat and looked at the dog for a long time.",
     "output": "A cat stared at a dog."},
    {"instruction": "What is 2+2?", "output": "4"},
    {"instruction": "Translate to French: good morning", "output": "Bonjour"},
    {"instruction": "Write a haiku about rain", "output": "Soft rain on the roof\nwhispers to the sleeping town\nmorning comes washed clean"},
]


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    path = snapshot_download("Qwen/Qwen3-0.6B")
    tok = AutoTokenizer.from_pretrained(path)
    base = Base(path, torch.device("cpu"), torch.float32)
    hf = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    return path, tok, base, hf


def ref_loss_and_grads(hf, ad: Adapter, rows, targets, r, alpha):
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0, task_type="CAUSAL_LM")
    pm = get_peft_model(hf, cfg, adapter_name="x")
    sd = {k.replace("lora_A.weight", "lora_A.x.weight").replace("lora_B.weight", "lora_B.x.weight"): v
          for k, v in ad.state_for_export().items()}
    missing = pm.load_state_dict(sd, strict=False)
    assert not [k for k in missing.unexpected_keys]
    L = max(len(i) for i, _ in rows)
    ids = torch.zeros(len(rows), L, dtype=torch.long)
    att = torch.zeros(len(rows), L, dtype=torch.long)
    lab = torch.full((len(rows), L), -100)
    for b, (i, l) in enumerate(rows):
        ids[b, :len(i)], att[b, :len(i)], lab[b, :len(l)] = torch.tensor(i), 1, torch.tensor(l)
    lg = pm(input_ids=ids, attention_mask=att).logits[:, :-1]
    tl = lab[:, 1:]
    loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tl.reshape(-1), ignore_index=-100, reduction="sum") / (tl != -100).sum()
    loss.backward()
    grads = {}
    for n, p in pm.named_parameters():
        if p.grad is not None:
            grads[n.replace("lora_A.x.weight", "lora_A.weight").replace("lora_B.x.weight", "lora_B.weight")] = p.grad.clone()
    pm.unload()
    return loss.item(), grads


def test_packed_multi_adapter_matches_peft(setup):
    path, tok, base, hf = setup
    fmt = Formatter(tok)
    enc = fmt.encode_many(ROWS, 64)
    specs = [(8, 16, ["q_proj", "v_proj"], 1), (4, 8, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 2)]
    adapters, groups = {}, {0: enc[:3], 1: enc[3:]}
    for slot, (r, alpha, tg, seed) in enumerate(specs):
        a = Adapter(r, alpha, tg, 1e-4, seed, base)
        with torch.no_grad():
            for k in a.B:
                a.B[k].normal_(0, 0.02)
        adapters[slot] = a
    ntok = {s: sum(sum(1 for x in l[1:] if x != -100) for _, l in g) for s, g in groups.items()}
    rows = [(s, i, l) for s in (0, 1) for i, l in groups[s]]
    fwd = Forward(base, ce_chunk=7)
    for a in adapters.values():
        a.cast()
    bt = Batch(rows, {s: 1.0 / ntok[s] for s in ntok}, adapters, torch.device("cpu"))
    losses = fwd.token_losses(bt)
    (losses * bt.wts).sum().backward()
    for slot, (r, alpha, tg, _) in enumerate(specs):
        ours = sum(float(x) for x, s in zip(losses, bt.slot_of_pred) if s == slot) / ntok[slot]
        a = adapters[slot]
        a.uncast()
        ref, grads = ref_loss_and_grads(hf, a, groups[slot], tg, r, alpha)
        assert abs(ours - ref) < 1e-4, (ours, ref)
        names = list(a.state_for_export())
        ours_g = a.grads_for_export()
        assert set(ours_g) == set(grads) == set(names)
        for k, g in grads.items():
            rel = (ours_g[k] - g).norm() / (g.norm() + 1e-12)
            assert rel < 1e-3, (k, float(rel))


def test_batched_bmm_multi_adapter_matches_peft(setup):
    """Exercise N=4 >= LORA_BMM_MIN with mixed ranks, target subsets, and multi-tile segments."""
    path, tok, base, hf = setup
    fmt = Formatter(tok)
    enc = fmt.encode_many(ROWS, 64)
    specs = [
        (8, 16, ["q_proj", "v_proj"], 11),
        (4, 8, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 12),
        (16, 32, ["q_proj", "k_proj", "v_proj", "o_proj"], 13),
        (4, 8, ["q_proj", "v_proj", "down_proj"], 14),
    ]
    groups = {0: enc[:2], 1: [enc[2]], 2: [enc[3]], 3: [enc[4]]}
    adapters = {}
    for slot, (r, alpha, tg, seed) in enumerate(specs):
        a = Adapter(r, alpha, tg, 1e-4, seed, base)
        with torch.no_grad():
            for k in a.B:
                a.B[k].normal_(0, 0.02)
        adapters[slot] = a
    ntok = {s: sum(sum(1 for x in l[1:] if x != -100) for _, l in g) for s, g in groups.items()}
    rows = [(s, i, l) for s in range(len(specs)) for i, l in groups[s]]
    fwd = Forward(base, ce_chunk=3)
    for a in adapters.values():
        a.cast()
    bt = Batch(rows, {s: 1.0 / ntok[s] for s in ntok}, adapters, torch.device("cpu"))
    assert len(bt.target_group["q_proj"].adapters) == 4
    losses = fwd.token_losses(bt)
    (losses * bt.wts).sum().backward()
    for slot, (r, alpha, tg, _) in enumerate(specs):
        ours = sum(float(x) for x, s in zip(losses.detach(), bt.slot_of_pred) if s == slot) / ntok[slot]
        a = adapters[slot]
        a.uncast()
        ref, grads = ref_loss_and_grads(hf, a, groups[slot], tg, r, alpha)
        assert abs(ours - ref) < 1e-4, (slot, ours, ref)
        ours_g = a.grads_for_export()
        assert set(ours_g) == set(grads)
        for k, g in grads.items():
            rel = (ours_g[k] - g).norm() / (g.norm() + 1e-12)
            assert rel < 1e-3, (slot, k, float(rel))


def test_single_adapter_layer_matches_peft(setup):
    """Exercise len(segments) == 1 path (both standard and split _pre_single/_post_single) with ATTN subset."""
    path, tok, base, hf = setup
    fmt = Formatter(tok)
    enc = fmt.encode_many(ROWS, 64)
    tg = ["q_proj", "k_proj", "v_proj", "o_proj"]
    a = Adapter(8, 16, tg, 1e-4, 21, base)
    with torch.no_grad():
        for k in a.B:
            a.B[k].normal_(0, 0.02)
    ntok = sum(sum(1 for x in l[1:] if x != -100) for _, l in enc)
    rows = [(0, i, l) for i, l in enc]
    for use_split in (False, True):
        fwd = Forward(base, ce_chunk=5)
        fwd._use_single_split = use_split
        a.cast()
        bt = Batch(rows, {0: 1.0 / ntok}, {0: a}, torch.device("cpu"))
        assert len(bt.segments) == 1
        losses = fwd.token_losses(bt)
        (losses * bt.wts).sum().backward()
        ours = float(losses.detach().sum()) / ntok
        a.uncast()
        ref, grads = ref_loss_and_grads(hf, a, enc, tg, 8, 16)
        assert abs(ours - ref) < 1e-4, (use_split, ours, ref)
        ours_g = a.grads_for_export()
        assert set(ours_g) == set(grads)
        for k, g in grads.items():
            rel = (ours_g[k] - g).norm() / (g.norm() + 1e-12)
            assert rel < 1e-3, (use_split, k, float(rel))
        for p in a.params:
            p.grad = None
