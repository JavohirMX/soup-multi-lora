import collections
import json
import random

import pytest
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels
from service.formatting import Formatter


@pytest.fixture(scope="module")
def tok():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")


@pytest.fixture(scope="module")
def dolly():
    p = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset")
    by = collections.defaultdict(list)
    for line in open(p):
        r = json.loads(line)
        row = {"instruction": r["instruction"], "output": r["response"]}
        if r["context"].strip():
            row["input"] = r["context"]
        by[r["category"]].append(row)
    return by


def test_matches_soup_reference(tok, dolly):
    fmt = Formatter(tok)
    rng = random.Random(0)
    rows = [r for rs in dolly.values() for r in rng.sample(rs, 60)]
    rows += [{"instruction": "x", "input": None, "output": "y"}, {"instruction": " a ", "input": "  b\n", "output": "c"}]
    for max_len in (128, 256, 512, 1024):
        ours = fmt.encode_many(rows, max_len)
        for row, (ids, lab) in zip(rows, ours):
            ref = build_assistant_only_labels(format_to_messages(row, "alpaca")["messages"], tok, max_length=max_len)
            assert ids == ref["input_ids"]
            assert lab == ref["labels"]
