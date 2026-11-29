"""Exact rival-set ranking and the number of unpadded answer-token predictions it requires."""

from collections import Counter
import math


RULES = ("pair", "native1", "native5", "uniform5", "all")


def avoid_count(total, bad, size=5):
    """Fraction of size-k subsets containing none of the disqualifying answers."""
    return math.comb(total - bad, size) / math.comb(total, size) if total - bad >= size else 0.0


def ranked_paths(slot, native):
    n, g, d = slot["canonical_count"], slot["gold"], slot["target"]
    candidates = [tuple(x["tokens"][:-1]) for x in slot["candidates"]]
    assert len(candidates) == n + int(d == n) and g < n and d != g
    others = tuple(sorted((i for i in range(n) if i not in (g, d)), key=lambda i: (-native[i], i)))
    assert len(others) >= 5
    return candidates, others


def decisions(post, g, d, ranked):
    z = float(post[g])
    diff = z - float(post[d])
    focal = float(diff > 0)
    margins = {"pair": diff}
    for name, others in (("native1", ranked[:1]), ("native5", ranked[:5]), ("all", ranked)):
        margins[name] = min(diff, z - max(float(post[j]) for j in others))
    p = {k: float(m > 0) for k, m in margins.items()}
    blockers = sum(post[i] >= z for i in ranked)
    p["uniform5"] = focal * avoid_count(len(ranked), blockers)
    assert 0 <= p["all"] <= p["native5"] <= p["native1"] <= p["pair"] <= 1
    assert p["all"] <= p["uniform5"] <= p["pair"]
    return p, margins


def geometry(paths):
    nodes = {p[:i] for p in paths for i in range(len(p))}
    edges = {p[: i + 1] for p in paths for i in range(len(p))}
    return nodes, edges


def workload(paths, prompt_length):
    nodes, edges = geometry(paths)
    leaves = nodes - {p[:-1] for p in nodes if p}
    width = prompt_length + max(map(len, nodes))
    return dict(
        candidates=len(paths),
        answer_token_slots=sum(map(len, paths)),
        prefix_positions=len(nodes),
        prefix_token_edges=len(edges),
        teacher_sequences=len(leaves),
        physical_padded_input_tokens=len(leaves) * width,
        backbone_batches_of_32=math.ceil(len(leaves) / 32),
    )


def workload_by_rule(paths, ranked, g, d, prompt_length):
    idxs = {
        "pair": (g, d),
        "native1": (g, d, *ranked[:1]),
        "native5": (g, d, *ranked[:5]),
        "all": (g, d, *ranked),
        "cold_rank_selection": ranked,
    }
    exact = {k: workload([paths[i] for i in ix], prompt_length) for k, ix in idxs.items()}
    m = len(ranked)
    focal = [paths[g], paths[d]]
    rn, re = geometry(focal)
    pn, pe = Counter(), Counter()
    for j in ranked:
        n, e = geometry([paths[j]])
        pn.update(n - rn)
        pe.update(e - re)
    exact["uniform5"] = dict(
        candidates=7,
        answer_token_slots=sum(map(len, focal)) + 5 / m * sum(len(paths[j]) for j in ranked),
        prefix_positions=len(rn) + sum(1 - avoid_count(m, v) for v in pn.values()),
        prefix_token_edges=len(re) + sum(1 - avoid_count(m, v) for v in pe.values()),
    )
    return exact
