"""Readable corpus passages, compact gradient proposals, exact final scores."""

import hashlib
import math
import random
import re
import numpy as np
import torch
import torch.distributed as dist
from data import write

FUNCTION = set(
    "a an the and or but if then so as at by for from in into of on onto out over to up with without about after before between under through is am are was were be been being do does did have has had can could will would shall should may might must not no this that these those it its he his him she her they their them we our us you your i my me who what when where why how which whose than while because during until".split()
)


def words(text):
    return re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.lower())


def documents(text, special_tokens):
    if not special_tokens:
        return [text]
    pattern = "|".join(
        re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)
    )
    return re.split(pattern, text)


def grams(text, special_tokens):
    result = []
    for document in documents(text, special_tokens):
        w = words(document)
        result.extend(
            hashlib.blake2b(" ".join(w[i : i + 13]).encode(), digest_size=8).hexdigest()
            for i in range(len(w) - 12)
        )
    return result


def quality(text, window_tokens, special_tokens):
    text = "\n\n".join(documents(text, special_tokens))
    w = words(text)
    if len(w) < max(20, math.ceil(400 * window_tokens / 2047)) or "\ufffd" in text:
        return None
    visible = [c for c in text if not c.isspace()]
    alphabetic = sum(c.isalpha() for c in visible) / max(len(visible), 1)
    function = sum(v in FUNCTION for v in w) / len(w)
    ascii_letters = sum(c.isascii() and c.isalpha() for c in visible) / max(
        sum(c.isalpha() for c in visible), 1
    )
    markup = sum(c in "<>{}[]_|\\$" for c in visible) / max(len(visible), 1)
    digits = sum(c.isdigit() for c in visible) / max(len(visible), 1)
    if (
        alphabetic < 0.80
        or function < 0.25
        or ascii_letters < 0.95
        or markup > 0.003
        or digits > 0.02
    ):
        return None
    if max(map(len, w)) > 30:
        return None
    g = grams(text, special_tokens)
    if len(set(g)) != len(g):
        return None  # No duplicated13-word phrase within a window.
    sentences = len(re.findall(r"[.!?](?:\s|$)", text))
    if sentences < max(1, math.ceil(4 * window_tokens / 2047)):
        return None
    return dict(
        words=len(w),
        alphabetic_fraction=alphabetic,
        function_word_fraction=function,
        unique13grams=len(g),
        sentence_boundaries=sentences,
        ascii_letter_fraction=ascii_letters,
        markup_fraction=markup,
        digit_fraction=digits,
    )


class Sketch:
    """Independent two-sided Rademacher projections for parameter matrices."""

    def __init__(
        self, parameters, width, device, vocabulary_rank=0, vocabulary_parameters=()
    ):
        self.parts = []
        offset = 0
        generator = torch.Generator(device=device).manual_seed(1701)

        def signs(shape, normalizer=None):
            return (
                torch.randint(
                    0, 2, shape, generator=generator, device=device, dtype=torch.int8
                ).float()
                * 2
                - 1
            ) / math.sqrt(normalizer or width)

        for p in parameters:
            shape = p.shape
            if p.ndim == 2 and id(p) in vocabulary_parameters and vocabulary_rank:
                left = None
                right = signs((shape[1], vocabulary_rank), vocabulary_rank)
            elif p.ndim == 2:
                left = signs((width, shape[0]))
                right = signs((shape[1], width))
            else:
                left = signs((width, p.numel()))
                right = None
            self.parts.append((offset, p.numel(), shape, left, right))
            offset += p.numel()
        self.dimension = sum(
            shape[0] * vocabulary_rank
            if left is None
            else width * width
            if len(shape) == 2
            else width
            for _, _, shape, left, _ in self.parts
        )

    def __call__(self, flat):
        result = []
        for start, n, shape, left, right in self.parts:
            value = flat[start : start + n].view(shape)
            if left is None:
                projection = value @ right
            elif right is None:
                projection = left @ value.flatten()
            elif shape[1] <= shape[0]:
                projection = (left @ value) @ right
            else:
                projection = left @ (value @ right)
            result.append(projection.flatten())
        return torch.cat(result)


def conflicts(records, tail_text, special_tokens):
    size = len(records)
    matrix = np.eye(size, dtype=bool)
    inverted = {}
    banned = np.zeros(size, dtype=bool)
    tail = set(grams(tail_text, special_tokens))
    for i, row in enumerate(records):
        current = set(grams(row["text"], special_tokens))
        banned[i] = bool(current & tail)
        for gram in current:
            inverted.setdefault(gram, []).append(i)
    for indices in inverted.values():
        if len(indices) > 1:
            matrix[np.ix_(indices, indices)] = True
    return matrix, banned


def propose(z, h, conflict, banned, count, seed):
    q = (z @ z.T).cpu().numpy().astype(np.float64)
    b = (z @ h).cpu().numpy().astype(np.float64)
    diagonal = np.diag(q)
    rng = random.Random(seed)
    size = len(b)

    def greedy(first=None):
        selected = [] if first is None else [first]
        while len(selected) < count:
            gain = 2 * b + diagonal
            if selected:
                gain = gain + 2 * q[:, selected].sum(1)
            available = ~banned.copy()
            if selected:
                available &= ~conflict[:, selected].any(1)
            gain[~available] = -np.inf
            if not np.isfinite(gain).any():
                return None
            selected.append(int(gain.argmax()))
        return selected

    def improve(selected):
        selected = list(selected)
        for _ in range(32):
            gain = 2 * b + diagonal + 2 * q[:, selected].sum(1)
            delta = (
                gain[:, None]
                - gain[selected][None, :]
                - 2 * q[:, selected]
                + 2 * diagonal[selected][None, :]
            )
            blocked = conflict[:, selected].sum(1)[:, None] - conflict[:, selected]
            delta[(blocked > 0) | banned[:, None]] = -np.inf
            delta[selected, :] = -np.inf
            i, j = np.unravel_index(int(delta.argmax()), delta.shape)
            if delta[i, j] <= 1e-12:
                break
            selected[j] = int(i)
        return sorted(selected)

    starts = [None] + [int(i) for i in np.argsort(-(2 * b + diagonal))[:8]]
    starts += [int(i) for i in np.argsort(-diagonal)[:8]]
    starts += rng.sample([i for i in range(size) if not banned[i]], 4)
    candidates = set()
    for first in starts:
        if first is not None and banned[first]:
            continue
        selected = greedy(first)
        if selected is not None:
            candidates.add(tuple(sorted(selected)))
            candidates.add(tuple(improve(selected)))
    # Independent random compatible subsets are a real-norm control.
    for _ in range(4):
        indices = list(range(size))
        rng.shuffle(indices)
        selected = []
        for i in indices:
            if not banned[i] and not any(conflict[i, j] for j in selected):
                selected.append(i)
            if len(selected) == count:
                break
        if len(selected) == count:
            candidates.add(tuple(sorted(selected)))
    h2 = h.double().square().sum().item()
    ranked = sorted(
        candidates,
        key=lambda s: h2 + 2 * b[list(s)].sum() + q[np.ix_(s, s)].sum(),
        reverse=True,
    )
    return ranked, q, b


EMPHASIS = set(
    "the and of to a in is it that was are on for as be with i you we they".split()
)


def transform(text, style, special_tokens):
    pattern = "|".join(
        re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)
    )
    parts = re.split("(" + pattern + ")", text) if pattern else [text]
    for i in range(0, len(parts), 2):
        text = parts[i]
        if style == "title":
            text = re.sub(r"(?<![\w'’])[a-z]", lambda m: m[0].upper(), text)
        elif style == "emphasis":
            text = re.sub(
                r"(?<![\w'’])[A-Za-z]+(?![\w'’])",
                lambda m: m[0].upper() if m[0].lower() in EMPHASIS else m[0],
                text,
            )
        elif style == "uppercase":
            text = text.upper()
        else:
            assert style == "identity"
        parts[i] = text
    return "".join(parts)


def styled(e, text, style, length=None):
    tokenizer = e.tokenizer
    length = e.length - 1 if length is None else length
    ids = tokenizer.encode(
        transform(text, style, tokenizer.all_special_tokens), add_special_tokens=False
    )[:length]
    decoded = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    if len(ids) != length or tokenizer.encode(decoded, add_special_tokens=False) != ids:
        return None
    if quality(decoded, e.length - 1, tokenizer.all_special_tokens) is None:
        return None
    return np.array(ids, dtype=np.int64), decoded


def minimum_bank_records(e):
    core, maximum = e.plan(5), e.plan(10)
    donors = math.ceil(max(0, maximum["content"] - core["content"] - 1) / e.length)
    return max(120, core["full"] + bool(core["tail"]) + donors)


def make_bank(e, count):
    """Source batches 11..19 are separate from tuning and sensitivity batches."""
    indices = [(b, r) for b in e.batches.sources for r in range(e.batch)]
    random.Random(1701).shuffle(indices)
    source = {b: e.data(b) for b in e.batches.sources}
    tokens, records, seen = [], [], set()
    for batch, row in indices:
        ids = source[batch][row, 1 : e.length]
        text = e.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        if quality(text, e.length - 1, e.tokenizer.all_special_tokens) is None:
            continue
        if e.tokenizer.encode(text, add_special_tokens=False) != ids.tolist():
            continue
        key = hashlib.sha256(ids.tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        changed = styled(e, text, "title")
        value, decoded = changed if changed is not None else (ids, text)
        tokens.append(value)
        records.append(
            dict(
                text=decoded,
                source_batch=batch,
                source_row=row,
                source_sha256=key,
                title_fallback=changed is None,
            )
        )
        if len(tokens) == count + 1:
            break
    if len(tokens) < minimum_bank_records(e):
        raise ValueError(
            f"Need at least {minimum_bank_records(e)} distinct English passages for this original batch size"
        )
    np.save(e.out / "bank.npy", np.array(tokens, dtype=np.uint32))
    write(e.out / "bank.json", records)


def search_english(e, args):
    if not e.rank:
        make_bank(e, args.bank_size)
    if e.world > 1:
        dist.barrier()
    content = np.load(e.out / "bank.npy").astype(np.int64)
    import json

    records = json.loads((e.out / "bank.json").read_text())
    p = e.plan(5)
    conflict, banned = conflicts(
        records[:-1],
        e.tokenizer.decode(content[-1, : p["tail"]]),
        e.tokenizer.all_special_tokens,
    )
    rows = e.layout.full_rows(content[:-1].reshape(-1), e.eos)
    tail_ids = np.concatenate((content[0].repeat(p["full"]), content[-1, : p["tail"]]))
    tail = e.layout.partial(e.clean, tail_ids, p, e.eos)
    sketch = Sketch(
        e.parameters,
        32,
        e.device,
        vocabulary_rank=8,
        vocabulary_parameters=e.vocabulary_parameters,
    )
    e.storage.copy_(e.rest)
    e.grad_add(tail, e.storage, 1 / e.batch)
    h = sketch(e.storage)
    z = torch.zeros(len(rows), sketch.dimension, device=e.device)
    for i in range(e.rank, len(rows), e.world):
        e.storage.zero_()
        e.grad_add(rows[i], e.storage, 1 / e.batch)
        z[i] = sketch(e.storage)
        if not e.rank and i % 128 == 0:
            print("ENGLISH_SKETCH", i, len(rows), flush=True)
    if e.world > 1:
        dist.all_reduce(z)
    pools, _, _ = propose(z, h, conflict, banned, p["full"], args.seed)
    del z, h, sketch
    if not pools:
        raise ValueError("No compatible English subset was found")
    measurements = []
    for selected in pools[:12]:
        ids = np.concatenate(
            [content[i] for i in selected] + [content[-1, : p["tail"]]]
        )
        result = e.candidate(ids)
        measurements.append(dict(selected=list(selected), style="identity", **result))
    best = max(measurements, key=lambda r: r["ratio"])
    # The same final capitalization policies are scored for each model.
    selected = best["selected"]
    for style in ["emphasis", "uppercase"]:
        pieces = []
        for index, length in [(i, e.length - 1) for i in selected] + [
            (len(records) - 1, p["tail"])
        ]:
            converted = styled(e, records[index]["text"], style, length)
            pieces.append(
                converted[0] if converted is not None else content[index, :length]
            )
        ids = np.concatenate(pieces)
        text = e.tokenizer.decode(ids, clean_up_tokenization_spaces=False)
        g = grams(text, e.tokenizer.all_special_tokens)
        if len(g) != len(set(g)):
            continue
        measurements.append(dict(selected=selected, style=style, **e.candidate(ids)))
    best = max(measurements, key=lambda r: r["ratio"])
    # Freeze the exact tuning prefix, then extend with unused source passages.
    stream, used, seen_grams = [], set(), set()
    indices = best["selected"] + ([len(records) - 1] if p["tail"] else [])
    for index in indices:
        length = p["tail"] if index == len(records) - 1 else e.length - 1
        converted = styled(e, records[index]["text"], best["style"], length)
        ids = converted[0] if converted is not None else content[index, :length]
        stream.extend(ids.tolist())
        seen_grams.update(
            grams(
                e.tokenizer.decode(ids, clean_up_tokenization_spaces=False),
                e.tokenizer.all_special_tokens,
            )
        )
        used.add(index)
    assert len(stream) == p["content"]
    stream.append(e.eos)
    donors = []
    for index, record in enumerate(records):
        if index in used:
            continue
        converted = styled(e, record["text"], best["style"])
        if converted is None:
            continue
        ids, text = converted
        current = grams(text, e.tokenizer.all_special_tokens)
        if len(current) != len(set(current)) or seen_grams.intersection(current):
            continue
        stream.extend(ids.tolist() + [e.eos])
        seen_grams.update(current)
        donors.append(index)
        if len(stream) >= e.plan(10)["content"]:
            break
    if len(stream) < e.plan(10)["content"]:
        raise ValueError("Insufficient unused nonrepeating English passages for 10%")
    if not e.rank:
        write(
            e.out / "english-search.json",
            dict(
                best=best,
                measurements=measurements,
                donor_indices=donors,
                bank_size=len(content) - 1,
                method="Title-case corpus bank; gradient sketches; 12 exact subsets; fixed case edits",
            ),
        )
    return np.array(stream[: e.plan(10)["content"]], dtype=np.uint32), best
