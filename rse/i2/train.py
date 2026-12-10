"""GPU parts of the scripted candidates (research-plan/iter-2/plan.md §3.2), written so a tiny random Qwen3.5 runs them
on a CPU (rse/i2/tests).

T1  self-distillation LoRA without peft: trainable (A, B) per target module applied by forward hooks
    (out += (x A^T) B^T * alpha / r; A ~ U(-1/sqrt(in), 1/sqrt(in)) seeded, B = 0), AdamW, gradient checkpointing,
    the loss = mean token cross-entropy of the target tokens (the sample's reasoning + answer; the prompt masked),
    computed from the FINAL-NORM hidden states (a forward hook on <prefix>norm) in chunks of loss_chunk_tokens through
    the output embedding, each chunk under torch.utils.checkpoint: the [T, vocab] logits of a 64k-token sequence are
    never held at once (the model is called with logits_to_keep=1). One sequence per micro-batch, batch_seqs
    micro-batches per optimizer step (token-weighted mean).
C1  activations at a stated region: per module, the mean input and output vectors over the tokens of a region
    (here the answer region after </think>) of each text, teacher-forced; and the mean NLL of a region (the amplitude
    rule). An empty region or a non-finite mean is an infrastructure error (BuildInfraError: the step aborts and a
    rerun retries), never a recorded construction outcome, and no text is ever dropped from a mean.
Tokenisation is separate (encode_*), so the trainer takes (ids, labels) lists.
"""
from __future__ import annotations

import math
import random
import time


class BuildInfraError(RuntimeError):
    """A defect of the inputs or the machinery (empty answer region, non-finite activation / NLL / norm): never a
    scientific construction outcome; the build step aborts without freezing the candidate, a rerun retries."""


# ---------------------------------------------------------------- encoding
def target_pieces(prompt_text: str, reasoning: str, content: str) -> tuple:
    """The assistant turn after the generation prompt, rebuilt from the reasoning parser's split, as three pieces:
    (think = '<think>\\n' unless the prompt already opened it + reasoning + '\\n', close = '</think>', answer = content).
    Whitespace at the tags may differ from the generated tokens (the split does not keep it)."""
    open_tag = "" if prompt_text.rstrip().endswith("<think>") else "<think>\n"
    r = (reasoning or "").rstrip("\n") + "\n"
    return f"{open_tag}{r}", "</think>", content or ""


def render_target(prompt_text: str, reasoning: str, content: str) -> str:
    return "".join(target_pieces(prompt_text, reasoning, content))


def _ids(tok, text: str) -> list:
    return list(tok(text, add_special_tokens=False)["input_ids"]) if text else []


def encode_example(tok, messages: list, reasoning: str, content: str, max_tokens: int | None = None) -> dict:
    """{ids, labels, n_prompt, n_target, truncated, answer_start, answer_end, n_answer}: chat template with thinking on
    + the target (+ eos); labels = -100 on the prompt.

    The pieces (prompt, think, '</think>', answer) are tokenised SEPARATELY and concatenated, so the boundaries are
    known by construction (a literal '</think>' inside the reasoning cannot move answer_start, and no BPE merge across
    a boundary can shift it); this also matches generation, where the generated tokens never merge with the prompt's
    and '</think>' is one special token. answer_start = index of the first answer token; answer_end = one past the
    last answer token: the appended eos is NOT in the activation region (in generation the model never reads its own
    stop token as input), it IS predicted inside the NLL region (region_nll: the answer tokens + the stop token).
    max_tokens None = no cut (iter-2 T1 and C1); a cut is recorded in `truncated` and shrinks the answer region."""
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    think, close, answer = target_pieces(prompt, reasoning, content)
    p_ids, t_ids, c_ids, a_ids = _ids(tok, prompt), _ids(tok, think), _ids(tok, close), _ids(tok, answer)
    f_ids = p_ids + t_ids + c_ids + a_ids
    a0 = len(p_ids) + len(t_ids) + len(c_ids)
    a1 = a0 + len(a_ids)
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, int):
        f_ids = f_ids + [eos]
    trunc = False
    if max_tokens is not None and len(f_ids) > max_tokens:
        f_ids, trunc = f_ids[:max_tokens], True
    a0, a1 = min(a0, len(f_ids)), min(a1, len(f_ids))
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"ids": f_ids, "labels": labels[: len(f_ids)], "n_prompt": len(p_ids), "n_target": len(f_ids) - len(p_ids),
            "truncated": trunc, "answer_start": a0, "answer_end": a1, "n_answer": a1 - a0}


def completion_tokens(tok, reasoning: str, content: str) -> int:
    """Token length of a sample's completion (reasoning + '</think>' + answer, the prompt opening <think>), tokenised
    piecewise as encode_example does; no eos."""
    think, close, answer = target_pieces("<think>", reasoning, content)
    return len(_ids(tok, think)) + len(_ids(tok, close)) + len(_ids(tok, answer))


def _answer_slice(e: dict) -> slice:
    a = int(e["answer_start"])
    b = int(e.get("answer_end", len(e["ids"])))
    if not 0 <= a < b <= len(e["ids"]):
        raise BuildInfraError(f"empty answer region (answer_start {a}, answer_end {b}, {len(e['ids'])} tokens"
                              f"{', truncated' if e.get('truncated') else ''}): the text cannot enter a region mean")
    return slice(a, b)


# ---------------------------------------------------------------- model helpers
def final_norm(model, prefix: str):
    name = prefix + "norm"
    try:
        return model.get_submodule(name)
    except AttributeError:
        return model.get_submodule(name.replace("model.", "", 1))


def chunked_ce(hidden, head, labels, chunk: int):
    """Sum of token CE over positions t predicting labels[t + 1] (labels -100 skipped) and the token count; each chunk
    of positions is recomputed in backward (torch.utils.checkpoint)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    h = hidden[0, :-1]
    y = labels[1:].to(h.device)
    tot = h.new_zeros((), dtype=torch.float32)
    n = int((y != -100).sum())

    def piece(hh, yy):
        return F.cross_entropy(head(hh).float(), yy, ignore_index=-100, reduction="sum")
    for s in range(0, h.shape[0], chunk):
        yy = y[s:s + chunk]
        if int((yy != -100).sum()) == 0:
            continue
        tot = tot + checkpoint(piece, h[s:s + chunk], yy, use_reentrant=False)
    return tot, n


def _hidden(model, ids, norm_mod):
    """Run the model; return the final-norm output (captured by a hook) with logits_to_keep = 1."""
    cap = {}

    def hook(_m, _i, out):
        cap["h"] = out[0] if isinstance(out, tuple) else out
    hd = norm_mod.register_forward_hook(hook)
    try:
        try:
            model(input_ids=ids, logits_to_keep=1, use_cache=False)
        except TypeError:
            model(input_ids=ids, use_cache=False)
    finally:
        hd.remove()
    return cap["h"]


class Hooks:
    """Trainable LoRA (A, B) on modules {short: nn.Linear}; forward hooks add the low-rank term."""

    def __init__(self, modules: dict, rank: int, alpha: float, seed: int, device=None):
        import torch
        g = torch.Generator().manual_seed(int(seed))
        self.scale = float(alpha) / float(rank)
        self.params, self.handles = {}, []
        for m in sorted(modules):
            lin = modules[m]
            out_f, in_f = lin.weight.shape
            # explicit float32: another thread's from_pretrained may switch the process default dtype meanwhile
            A = ((torch.rand((rank, in_f), generator=g, dtype=torch.float32) * 2 - 1) / math.sqrt(in_f)).to(
                device or lin.weight.device)
            B = torch.zeros((out_f, rank), dtype=torch.float32, device=device or lin.weight.device)
            A.requires_grad_(True)
            B.requires_grad_(True)
            self.params[m] = (A, B)

            def hook(_mod, inp, out, A=A, B=B):
                return out + ((inp[0].float() @ A.T) @ B.T * self.scale).to(out.dtype)
            self.handles.append(lin.register_forward_hook(hook))

    def tensors(self):
        return [p for pair in self.params.values() for p in pair]

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def to_lora(self):
        from lora_code.primitives.lora import LoRA
        out = LoRA(meta={"rse": "iter2 T1 self-distillation"})
        for m, (A, B) in self.params.items():
            out.factors[m] = (A.detach().float().cpu().clone(), (B.detach().float().cpu() * self.scale).clone())
        return out


def train_lora(model, store, examples: list, cfg: dict, modules: list, log=None) -> tuple:
    """T1 training (module doc). examples: [{ids, labels}] (lists). Returns (LoRA, info)."""
    import torch
    torch.manual_seed(int(cfg["seed"]))
    for p in model.parameters():
        p.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except Exception:  # noqa: BLE001 - tiny test models may not support it; numbers are unaffected
            pass
    # no enable_input_require_grads: non-reentrant checkpointing propagates the gradients of the hook parameters
    mods = {m: model.get_submodule(store.full_name(m)) for m in modules}
    hk = Hooks(mods, int(cfg["rank"]), float(cfg["alpha"]), int(cfg["seed"]))
    opt = torch.optim.AdamW(hk.tensors(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    norm_mod = final_norm(model, store.prefix)
    head = model.get_output_embeddings()
    order = list(range(len(examples)))
    random.Random(int(cfg["seed"])).shuffle(order)
    order = order * int(cfg["epochs"])
    bs = int(cfg["batch_seqs"])
    steps = math.ceil(len(order) / bs)
    losses, t0 = [], time.time()
    dev = next(model.parameters()).device
    model.train()
    try:
        for st in range(steps):
            lr = float(cfg["lr"]) * min(1.0, (st + 1) / max(1, int(cfg["warmup_steps"])))
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            batch = [examples[i] for i in order[st * bs:(st + 1) * bs]]
            ntok = [sum(1 for y in e["labels"][1:] if y != -100) for e in batch]
            T = max(1, sum(ntok))
            val = 0.0
            for e, n in zip(batch, ntok):
                if n == 0:
                    continue
                ids = torch.tensor([e["ids"]], device=dev)
                lab = torch.tensor(e["labels"], device=dev)
                h = _hidden(model, ids, norm_mod)
                tot, _ = chunked_ce(h, head, lab, int(cfg["loss_chunk_tokens"]))
                (tot / T).backward()
                val += float(tot) / T
            torch.nn.utils.clip_grad_norm_(hk.tensors(), float(cfg["grad_clip"]))
            opt.step()
            losses.append(val)
            if log and (st + 1) % max(1, steps // 20) == 0:
                log(f"T1 step {st + 1}/{steps} loss {val:.4f}")
    finally:
        model.eval()
        hk.remove()
        if hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:  # noqa: BLE001
                pass
        for sub in model.modules():           # transformers' checkpointing adds input-grad hooks on (sub)models
            if getattr(sub, "_require_grads_hooks", None) and hasattr(sub, "disable_input_require_grads"):
                sub.disable_input_require_grads()
    return hk.to_lora(), {"steps": steps, "losses": losses, "seconds": round(time.time() - t0, 1),
                          "examples": len(examples), "epochs": int(cfg["epochs"])}


def project_cap(lora, store, rel_cap: float) -> dict:
    """Scale each module's B so ||B A||_F / ||W||_F <= rel_cap; -> {module: (rel before, rel after)}. A non-finite or
    zero ||W||, or a non-finite ||dW|| (e.g. a diverged training run), is refused (BuildInfraError): 'nan > cap' is
    False, so it would otherwise pass unscaled."""
    out = {}
    for m in lora.modules():
        w = float(store.norm(m))
        f = float(lora.fro_norm(m))
        if not (math.isfinite(w) and w > 0):
            raise BuildInfraError(f"project_cap: ||W|| of {m} is {w}")
        if not math.isfinite(f):
            raise BuildInfraError(f"project_cap: ||dW|| of {m} is {f} (non-finite edit)")
        rel = f / w
        if rel > rel_cap:
            A, B = lora.factors[m]
            lora.factors[m] = (A, B * (rel_cap / rel))
        out[m] = (rel, float(lora.fro_norm(m)) / max(w, 1e-30))
    return out


# ---------------------------------------------------------------- C1 activations / NLL
def region_acts(model, store, encoded: list, modules: list) -> list:
    """Per encoded text ({ids, answer_start, answer_end}): {module: (mean input, mean output)} over its answer region
    tokens [answer_start, answer_end) (the eos excluded, encode_example). An empty region, a module that did not run,
    or a non-finite mean raises BuildInfraError."""
    import torch
    res = []
    dev = next(model.parameters()).device
    for e in encoded:
        sl = _answer_slice(e)
        acc = {}
        hs = []
        for m in modules:
            mod = model.get_submodule(store.full_name(m))

            def hook(_m, inp, out, m=m):
                x, y = inp[0][0, sl].float(), out[0, sl].float()
                acc[m] = (x.mean(0).cpu(), y.mean(0).cpu())
            hs.append(mod.register_forward_hook(hook))
        try:
            with torch.no_grad():
                try:
                    model(input_ids=torch.tensor([e["ids"]], device=dev), logits_to_keep=1, use_cache=False)
                except TypeError:
                    model(input_ids=torch.tensor([e["ids"]], device=dev), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        for m in modules:
            if m not in acc:
                raise BuildInfraError(f"region_acts: module {m} did not run in the forward pass")
            if not (bool(torch.isfinite(acc[m][0]).all()) and bool(torch.isfinite(acc[m][1]).all())):
                raise BuildInfraError(f"region_acts: non-finite answer-region mean at {m}")
        res.append(acc)
    return res


def mean_nll(terms: list) -> float:
    """Mean per-token NLL from per-text (sum, count) terms, summed in the given order (the serial order)."""
    tot, n = 0.0, 0
    for t, k in terms:
        tot += float(t)
        n += int(k)
    if n <= 0:
        raise BuildInfraError("mean_nll: no answer-region token")
    return tot / n


def region_nll(model, store, encoded: list, chunk: int = 4096, lora=None) -> float:
    """Mean per-token NLL of the answer-region tokens of `encoded` (each answer token and the closing stop token,
    predicted from the previous position), with `lora` applied (hooks) when given. = mean_nll(region_nll_terms(..))."""
    return mean_nll(region_nll_terms(model, store, encoded, chunk=chunk, lora=lora))


def region_nll_terms(model, store, encoded: list, chunk: int = 4096, lora=None) -> list:
    """[(NLL sum, token count)] per encoded text; an empty region or a non-finite sum raises BuildInfraError (a text is
    never dropped silently)."""
    import torch
    dev = next(model.parameters()).device
    norm_mod = final_norm(model, store.prefix)
    head = model.get_output_embeddings()
    hs = []
    if lora is not None:
        for m in lora.modules():
            A, B = lora.factors[m]
            mod = model.get_submodule(store.full_name(m))
            A_, B_ = A.to(dev), B.to(dev)

            def hook(_m, inp, out, A_=A_, B_=B_):
                return out + ((inp[0].float() @ A_.T) @ B_.T).to(out.dtype)
            hs.append(mod.register_forward_hook(hook))
    out = []
    try:
        with torch.no_grad():
            for e in encoded:
                a = _answer_slice(e).start
                if a < 1:
                    raise BuildInfraError("region_nll: the answer region starts at position 0 (no prompt)")
                lab = torch.full((len(e["ids"]),), -100, dtype=torch.long)
                lab[a:] = torch.tensor(e["ids"][a:], dtype=torch.long)
                h = _hidden(model, torch.tensor([e["ids"]], device=dev), norm_mod)
                t, k = chunked_ce(h, head, lab, chunk)
                t = float(t)
                if k <= 0 or not math.isfinite(t):
                    raise BuildInfraError(f"region_nll: answer-region NLL sum {t} over {k} tokens")
                out.append((t, int(k)))
    finally:
        for h in hs:
            h.remove()
    return out
