"""Alpaca -> Qwen3 chat tokens with assistant-only labels, identical to soup-cli 0.78.0.

soup_cli.data.loss_mask.build_assistant_only_labels falls back to incremental rendering for Qwen3 (its template
has no {% generation %} markers): the labelled span is the token delta between rendering [user] and
[user, assistant], i.e. the assistant header, the empty think block, the answer, <|im_end|> and the newline.
The same delta is computed here from two string renders and one batched tokenizer call.
"""
from __future__ import annotations

IGNORE = -100


def to_messages(row: dict) -> list[dict]:
    instruction = row["instruction"]
    input_text = row.get("input") or ""
    user = f"{instruction}\n{input_text}".strip() if input_text else instruction
    return [{"role": "user", "content": user}, {"role": "assistant", "content": row["output"]}]


class Formatter:
    def __init__(self, tokenizer):
        self.tok = tokenizer

    def _render(self, messages):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    def encode_many(self, rows: list[dict], max_len: int) -> list[tuple[list[int], list[int]]]:
        """-> [(input_ids, labels)], both truncated to max_len."""
        texts = []
        for row in rows:
            m = to_messages(row)
            texts.append(self._render(m[:1]))
            texts.append(self._render(m))
        enc = self.tok(texts, add_special_tokens=False)["input_ids"]
        out = []
        for k in range(len(rows)):
            user, full = enc[2 * k], enc[2 * k + 1]
            if full[:len(user)] != user:
                out.append(self._reference(rows[k], max_len))
                continue
            labels = [IGNORE] * len(user) + full[len(user):]
            out.append((full[:max_len], labels[:max_len]))
        return out

    def _reference(self, row, max_len):
        from soup_cli.data.loss_mask import build_assistant_only_labels
        r = build_assistant_only_labels(to_messages(row), self.tok, max_length=max_len)
        return r["input_ids"], r["labels"]
