"""Shared VLM loading and signature-pair scoring.

Works with the Qwen vision-language checkpoints that transformers exposes through
AutoModelForImageTextToText (Qwen2-VL, Qwen2.5-VL, Qwen3-VL, Qwen3.5/3.6/3.8)
and with Inkling 2 Mini (Thinking Machines; AutoModelForMultimodalLM).

Instead of generating text and parsing it, the model is scored directly: one
forward pass, then P(genuine) = softmax over the logits of the two answer words
at the first answer position. That gives a continuous score for ROC/AUC/EER and
for the "uncertain -> human review" band, at the cost of a single forward pass.
"""

import torch
from transformers import (AutoConfig, AutoModelForImageTextToText, AutoProcessor,
                          LogitsProcessor, LogitsProcessorList, StoppingCriteria,
                          StoppingCriteriaList)

import re

from task import EXPLAIN_PROMPT, LABELS, PROMPT, REASON_PROMPT, ROOT, load_image  # noqa: F401  (re-exported)

DEFAULT_MODEL = "Qwen/Qwen2-VL-2B-Instruct"

# Inkling's chat template ends the prompt after the user turn and does not open
# the model's turn. Even at reasoning effort "none" the model then starts a
# thinking block (<|content_thinking|>). Prefilling the model turn *and* its
# text part makes the next token the answer (answer mass 1.000 on 16 val
# pairs, 2026-11-24).
INKLING_ANSWER = "<|message_model|><|content_text|>"


def is_inkling(processor) -> bool:
    return "<|content_text|>" in processor.tokenizer.get_vocab()


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_id: str = DEFAULT_MODEL, adapter: str | None = None):
    device = pick_device()
    # bf16 on NVIDIA; fp16 on Apple MPS (the setup the 2B baseline was run on).
    dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device, torch.float32)
    if AutoConfig.from_pretrained(model_id).model_type.startswith("inkling"):
        from transformers import AutoModelForMultimodalLM

        # The checkpoint stores experts in NVFP4; transformers skips the
        # "modelopt" quantization config and loads them decoded to bf16 (54 GB).
        model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype)
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, dtype=dtype, attn_implementation="sdpa"
        )
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.to(device).eval()
    processor = AutoProcessor.from_pretrained(model_id)
    return model, processor, device


def task_prompt(processor) -> str:
    """The one-word prompt for every model. EXPLAIN_PROMPT (verdict, then an
    explanation) was tried on Inkling zero-shot on 2026-11-24 and dropped: the
    model then called every pair genuine (val AUC 0.62 vs 0.75) and stopped
    right after the verdict word instead of explaining."""
    return PROMPT


def build_messages(prompt: str = PROMPT) -> list:
    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def prompt_text(processor) -> str:
    """The prompt after which the next token is the verdict."""
    if is_inkling(processor):
        return processor.apply_chat_template(
            build_messages(task_prompt(processor)), tokenize=False, add_generation_prompt=True,
            reasoning_effort="none",
        ) + INKLING_ANSWER
    # enable_thinking=False: Qwen3.5+ templates otherwise open a <think> block
    # and the first generated token is reasoning, not the verdict. Templates
    # without thinking support ignore the flag.
    return processor.apply_chat_template(
        build_messages(task_prompt(processor)), tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_images(processor, images: list, answer: str | None = None):
    """Tokenize [reference, query] images. With `answer`, the label is appended
    after the assistant turn (training)."""
    text = prompt_text(processor) + (answer or "")
    return processor(text=[text], images=images, return_tensors="pt")


def encode(processor, ref: str, query: str, answer: str | None = None):
    """Tokenize one pair from image paths (no augmentation)."""
    return encode_images(processor, [load_image(ref), load_image(query)], answer)


def answer_token_ids(processor) -> dict:
    """First-token ids for each label, lower- and capitalized.

    On Qwen tokenizers "genuine" -> "g"+"enuine" and "forged" -> "forg"+"ed",
    so these are {g, G} vs {forg, Forg}. On Inkling, {genuine, Genu} vs
    {for, For} ("forged" -> "for"+"ged"; P("ged" | "for") = 1.000 on val).
    Leading-space variants are left out: the answer follows a newline (Qwen)
    or the answer-slot token (Inkling), and " For" is a common word on its own.
    """
    tok = processor.tokenizer
    ids = {}
    for lab in LABELS:
        variants = {lab, lab.capitalize()}
        ids[lab] = sorted({tok.encode(v, add_special_tokens=False)[0] for v in variants})
    overlap = set(ids["genuine"]) & set(ids["forged"])
    assert not overlap, f"answer words share first tokens {overlap}"
    return ids


@torch.no_grad()
def score_pair(model, processor, device: str, ref: str, query: str,
               token_ids: dict) -> dict:
    inputs = encode(processor, ref, query).to(device)
    logp = model(**inputs).logits[0, -1].float().log_softmax(-1)
    lg = torch.logsumexp(logp[token_ids["genuine"]], 0)
    lf = torch.logsumexp(logp[token_ids["forged"]], 0)
    return {
        "p_genuine": torch.sigmoid(lg - lf).item(),
        # probability mass on the two answers; near 1 means the model is
        # actually answering the question rather than starting other text
        "answer_mass": (lg.exp() + lf.exp()).item(),
    }


class _StopAfterAnswerOpens(StoppingCriteria):
    """Stop once one token has been generated after <|content_text|>: the
    logits of that step are the answer distribution."""

    def __init__(self, token_id: int, n_prompt: int):
        self.token_id, self.n_prompt = token_id, n_prompt

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[1] < self.n_prompt + 2:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        return input_ids[:, -2] == self.token_id


def _verdict(logits, token_ids: dict) -> dict:
    logp = logits.float().log_softmax(-1)
    lg = torch.logsumexp(logp[token_ids["genuine"]], 0)
    lf = torch.logsumexp(logp[token_ids["forged"]], 0)
    return {"p_genuine": torch.sigmoid(lg - lf).item(),
            "answer_mass": (lg.exp() + lf.exp()).item()}


@torch.no_grad()
def score_pair_thinking(model, processor, device: str, ref: str, query: str,
                        token_ids: dict, effort: str = "high",
                        max_think: int = 1024) -> dict:
    """Inkling only: let the model think first (greedy), then score the answer.

    The model opens its turn and writes a thinking block; when it opens the
    answer (<|content_text|>), the next-token distribution is scored exactly
    like score_pair. If it hits `max_think` tokens (or stops) without opening
    the answer, the block is closed for it and the answer is scored with one
    extra forward pass.
    """
    assert is_inkling(processor), "thinking mode is implemented for Inkling only"
    tok = processor.tokenizer
    content_text = tok.convert_tokens_to_ids("<|content_text|>")
    text = processor.apply_chat_template(
        build_messages(task_prompt(processor)), tokenize=False, add_generation_prompt=True,
        reasoning_effort=effort,
    ) + "<|message_model|>"
    images = [load_image(ref), load_image(query)]
    inputs = processor(text=[text], images=images, return_tensors="pt").to(device)
    n_prompt = inputs["input_ids"].shape[1]
    out = model.generate(
        **inputs, max_new_tokens=max_think + 1, do_sample=False,
        stopping_criteria=StoppingCriteriaList([_StopAfterAnswerOpens(content_text, n_prompt)]),
        output_logits=True, return_dict_in_generate=True,
    )
    gen = out.sequences[0, n_prompt:].tolist()
    opened = len(gen) >= 2 and gen[-2] == content_text
    if opened:
        thinking_ids = gen[:-1]  # up to and including <|content_text|>
        s = _verdict(out.logits[-1][0], token_ids)
    else:
        thinking_ids = gen
        # the cap can land right on <|content_text|>; otherwise close the block
        suffix = "" if gen and gen[-1] == content_text else "<|end_message|>" + INKLING_ANSWER
        closed = text + tok.decode(gen, skip_special_tokens=False) + suffix
        inputs = processor(text=[closed], images=images, return_tensors="pt").to(device)
        s = _verdict(model(**inputs).logits[0, -1], token_ids)
    return {**s, "answer_opened": opened, "think_tokens": len(thinking_ids),
            "thinking": tok.decode(thinking_ids, skip_special_tokens=False)}


class _CaptureAnswerLogits(LogitsProcessor):
    """Records, per row, the raw next-token logits at the step right after the
    row generated <|content_text|> (the answer distribution). Keeps memory
    small compared with output_logits over a whole batch of long generations."""

    def __init__(self, token_id: int):
        self.token_id, self.captured = token_id, {}

    def __call__(self, input_ids, scores):
        for i in (input_ids[:, -1] == self.token_id).nonzero().flatten().tolist():
            self.captured.setdefault(i, scores[i].detach().float().clone())
        return scores


@torch.no_grad()
def score_pairs_thinking(model, processor, device: str, pairs: list, token_ids: dict,
                         effort: str = "high", max_think: int = 1024) -> list:
    """Batched score_pair_thinking: one greedy generate() for several pairs
    (left padding). Rows that never open the answer are closed and scored one
    by one, as in score_pair_thinking."""
    assert is_inkling(processor), "thinking mode is implemented for Inkling only"
    tok = processor.tokenizer
    content_text = tok.convert_tokens_to_ids("<|content_text|>")
    text = processor.apply_chat_template(
        build_messages(task_prompt(processor)), tokenize=False, add_generation_prompt=True,
        reasoning_effort=effort,
    ) + "<|message_model|>"
    images = [[load_image(p["ref"]), load_image(p["query"])] for p in pairs]
    tok.padding_side = "left"
    inputs = processor(text=[text] * len(pairs), images=images, padding=True,
                       return_tensors="pt").to(device)
    n_prompt = inputs["input_ids"].shape[1]
    capture = _CaptureAnswerLogits(content_text)
    seqs = model.generate(
        **inputs, max_new_tokens=max_think + 1, do_sample=False,
        logits_processor=LogitsProcessorList([capture]),
        stopping_criteria=StoppingCriteriaList([_StopAfterAnswerOpens(content_text, n_prompt)]),
        pad_token_id=tok.pad_token_id,
    )
    out = []
    for i, p in enumerate(pairs):
        gen = seqs[i, n_prompt:].tolist()
        if content_text in gen and i in capture.captured:
            thinking_ids = gen[:gen.index(content_text) + 1]
            s = _verdict(capture.captured[i], token_ids)
            opened = True
        else:
            thinking_ids = [t for t in gen if t != tok.pad_token_id]
            suffix = "" if thinking_ids and thinking_ids[-1] == content_text else "<|end_message|>" + INKLING_ANSWER
            closed = text + tok.decode(thinking_ids, skip_special_tokens=False) + suffix
            one = processor(text=[closed], images=images[i], return_tensors="pt").to(device)
            s = _verdict(model(**one).logits[0, -1], token_ids)
            opened = False
        out.append({**s, "answer_opened": opened, "think_tokens": len(thinking_ids),
                    "thinking": tok.decode(thinking_ids, skip_special_tokens=False)})
    return out


@torch.no_grad()
def score_pairs(model, processor, device: str, pairs: list, token_ids: dict) -> list:
    """Batched score_pair (no thinking), left padding."""
    tok = processor.tokenizer
    tok.padding_side = "left"
    images = [[load_image(p["ref"]), load_image(p["query"])] for p in pairs]
    inputs = processor(text=[prompt_text(processor)] * len(pairs), images=images,
                       padding=True, return_tensors="pt").to(device)
    logits = model(**inputs).logits[:, -1]
    return [_verdict(logits[i], token_ids) for i in range(len(pairs))]


# ---- Reason first, then answer (GRPO, 2026-11-26) -------------------------

# "Answer: genuine", also "**Answer:** genuine" or "answer : Forged".
ANSWER_RE = re.compile(r"answer\s*\**\s*:\s*\**", re.IGNORECASE)
VERDICT_RE = re.compile(r"answer\s*\**\s*:\s*\**\s*(genuine|forged)\b", re.IGNORECASE)


def reasoning_prompt_text(processor) -> str:
    """REASON_PROMPT in the chat template, model turn opened, thinking off
    (the comparison is written as ordinary text, capped by max_new_tokens).
    Inkling: the model's text part is prefilled, as in prompt_text, so it
    writes the comparison as its answer instead of opening a thinking block."""
    if is_inkling(processor):
        return processor.apply_chat_template(
            build_messages(REASON_PROMPT), tokenize=False, add_generation_prompt=True,
            reasoning_effort="none",
        ) + INKLING_ANSWER
    return processor.apply_chat_template(
        build_messages(REASON_PROMPT), tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )


def parse_verdict(text: str, min_words: int = 8) -> dict:
    """The last "Answer: <verdict>" in a completion, and whether at least
    `min_words` words of comparison come before it."""
    m = list(VERDICT_RE.finditer(text))
    if not m:
        return {"verdict": None, "reasoned": False}
    return {"verdict": m[-1].group(1).lower(),
            "reasoned": len(text[:m[-1].start()].split()) >= min_words}


def verdict_token_ids(processor) -> dict:
    """First-token ids of the verdict right after "Answer:": with and without
    a leading space, lower- and capitalized."""
    tok = processor.tokenizer
    ids = {}
    for lab in LABELS:
        variants = {lab, lab.capitalize(), " " + lab, " " + lab.capitalize()}
        ids[lab] = sorted({tok.encode(v, add_special_tokens=False)[0] for v in variants})
    overlap = set(ids["genuine"]) & set(ids["forged"])
    assert not overlap, f"verdict words share first tokens {overlap}"
    return ids


@torch.no_grad()
def score_pair_reasoning(model, processor, device: str, ref: str, query: str,
                         verdict_ids: dict, max_new: int = 128) -> dict:
    """Greedy comparison (at most max_new tokens), then P(genuine) from the
    token after the last "Answer:". If the model never wrote "Answer:" (cut
    off by the cap), "\nAnswer:" is appended for it and the verdict scored
    from there, like score_pair_thinking does for an unclosed block."""
    text = reasoning_prompt_text(processor)
    images = [load_image(ref), load_image(query)]
    inputs = processor(text=[text], images=images, return_tensors="pt").to(device)
    n_prompt = inputs["input_ids"].shape[1]
    seq = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)[0, n_prompt:]
    completion = processor.tokenizer.decode(seq, skip_special_tokens=True)
    m = list(ANSWER_RE.finditer(completion))
    prefix = completion[:m[-1].end()].rstrip() if m else completion.rstrip() + "\nAnswer:"
    one = processor(text=[text + prefix], images=images, return_tensors="pt").to(device)
    return {**_verdict(model(**one).logits[0, -1], verdict_ids),
            "answered": bool(m), "completion_tokens": int(len(seq)),
            "stated_verdict": parse_verdict(completion)["verdict"],
            "completion": completion}
