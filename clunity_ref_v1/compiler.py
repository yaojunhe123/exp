"""CLUnity Reference Implementation v1 — 5-Primitive Compiler (`/~`, `×`, Packaging & Deployment).

Strictly obeys Sections 4 and 5 of the CLUnity Engineering Specification:
- Behavioral Quotient (`/~`): Moore right-congruence refinement over declared finite inputs & actions,
  preserving immediate observations, legal actions, stress readings, delivery timing, and optional
  bias/weight constancy. Also supports purpose-scoped local condition quotients (`u / ~_cond`).
- State Direct Product (`×`): Reuses existing factors first; when unknown, deterministic canonical
  search ordered by `(factor_sizes, min_public_state_id_per_bucket)` deduplicating pure renamings,
  with strict search-budget early stop and full `ResourceLedger.structure_search_ops` metering.
- Physical Deployment: Compiles the exact same logical factorization into either:
  (a) 1 locally-repairable NodeProgram (when `|Q| <= node_capacity`), OR
  (b) 2 peer NodePrograms `V -> W -> B` (zero 0-state parent shell!) when `|Q| > node_capacity` or
      justified by cost ledger.
- Upward Packaging & Fusion: Verifies boundary messages, `outdeg <= 1` external contract, preserves
  child resource accounting, and verifies capacity + tick-by-tick equivalence on physical fusion.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .runtime import step_graph
from .types_and_algebra import (
    BIPOLAR_ZERO,
    Binding,
    Bipolar,
    ExternalFrame,
    FactorDependency,
    FactorRuleTable,
    FactorTransitionEntry,
    FactoredTransitionProgram,
    FieldRoute,
    GraphProgram,
    InputCondSpec,
    LiveSnapshot,
    NodeProgram,
    PortSpec,
    ProjectionRule,
    ReceiverSpec,
    ResourceLedger,
    StructuralProvenance,
    TaskContract,
    TransitionEntry,
    canonical_sha256,
    make_initial_snapshot,
    require_nonneg_int,
)


# ---------------------------------------------------------------------------
# 1. Behavioral Quotient Compiler (`/~` — Moore Right-Congruence)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConcreteMachineSpec:
    """Finite concrete behavioral specification for Moore quotient compilation."""

    states: Tuple[Tuple[int, ...], ...]
    actions: Tuple[str, ...]
    input_domain: Tuple[Tuple[int, ...], ...]  # e.g. `((),)` if no discrete external input
    legal_actions_fn: Callable[[Tuple[int, ...]], Tuple[str, ...]]
    # Must return hashable observation tuple (port outputs, declared stress, timing)
    obs_row_fn: Callable[[Tuple[int, ...], Tuple[int, ...]], Tuple[Any, ...]]
    transition_fn: Callable[[Tuple[int, ...], str, Tuple[int, ...]], Tuple[int, ...]]
    # Optional per-state (bias, weights) when sharing bias & weights directly by bucket
    bias_weights_fn: Optional[Callable[[Tuple[int, ...]], Tuple[Bipolar, Tuple[Bipolar, ...]]]] = None


@dataclass(frozen=True)
class CompiledQuotient:
    num_buckets: int
    state_to_bucket: Tuple[Tuple[Tuple[int, ...], int], ...]
    bucket_to_fiber: Tuple[Tuple[int, Tuple[Tuple[int, ...], ...]], ...]
    # (q, action, input_tuple) -> q_next
    bucket_transitions: Tuple[Tuple[Tuple[int, str, Tuple[int, ...]], int], ...]
    # (q, input_tuple) -> obs_row
    bucket_obs: Tuple[Tuple[Tuple[int, Tuple[int, ...]], Tuple[Any, ...]], ...]
    iterations: int

    def bucket_of(self, state: Tuple[int, ...]) -> int:
        return dict(self.state_to_bucket)[state]


def _canonicalize_partition(
    blocks: Iterable[Sequence[Tuple[int, ...]]],
) -> Tuple[Dict[Tuple[int, ...], int], Tuple[Tuple[Tuple[int, ...], ...], ...]]:
    """Orders blocks deterministically by minimum public state ID in each block."""
    sorted_blocks = sorted((tuple(sorted(b)) for b in blocks if b), key=lambda blk: blk[0])
    s2b: Dict[Tuple[int, ...], int] = {}
    for bid, blk in enumerate(sorted_blocks):
        for s in blk:
            s2b[s] = bid
    return s2b, tuple(sorted_blocks)


def compile_behavioral_quotient(
    spec: ConcreteMachineSpec,
    *,
    ledger: Optional[ResourceLedger] = None,
) -> CompiledQuotient:
    """Computes the coarsest behavioral right-congruence quotient on `spec` (Section 4)."""
    states = tuple(sorted(set(spec.states)))
    if not states:
        raise ValueError("ConcreteMachineSpec.states must be non-empty")

    # Step 1: Initial grouping by immediate behavioral row + legal actions + optional (bias, weights)
    init_groups: Dict[Tuple[Any, ...], List[Tuple[int, ...]]] = {}
    for s in states:
        leg = tuple(spec.legal_actions_fn(s))
        obs_all = tuple(spec.obs_row_fn(s, inp) for inp in spec.input_domain)
        bw = spec.bias_weights_fn(s) if spec.bias_weights_fn is not None else None
        sig = (leg, obs_all, bw)
        init_groups.setdefault(sig, []).append(s)
        if ledger is not None:
            ledger.structure_search_ops += len(spec.input_domain) + 1

    s2b, blocks = _canonicalize_partition(init_groups.values())

    # Step 2: Iterative right-congruence refinement until fixed point
    iters = 0
    while True:
        iters += 1
        new_blocks: List[List[Tuple[int, ...]]] = []
        changed = False
        for blk in blocks:
            sub: Dict[Tuple[int, ...], List[Tuple[int, ...]]] = {}
            for s in blk:
                leg = spec.legal_actions_fn(s)
                succ_sig: List[int] = []
                for act in leg:
                    for inp in spec.input_domain:
                        nxt = spec.transition_fn(s, act, inp)
                        succ_sig.append(s2b[nxt])
                        if ledger is not None:
                            ledger.structure_search_ops += 1
                sub.setdefault(tuple(succ_sig), []).append(s)
            if len(sub) > 1:
                changed = True
            new_blocks.extend(sub.values())
        s2b, blocks = _canonicalize_partition(new_blocks)
        if not changed:
            break

    # Verify quotient descent & construct compiled transitions and observations
    t_entries: List[Tuple[Tuple[int, str, Tuple[int, ...]], int]] = []
    o_entries: List[Tuple[Tuple[int, Tuple[int, ...]], Tuple[Any, ...]]] = []
    for bid, blk in enumerate(blocks):
        rep = blk[0]
        for inp in spec.input_domain:
            rep_obs = spec.obs_row_fn(rep, inp)
            o_entries.append(((bid, inp), rep_obs))
            for other in blk[1:]:
                if spec.obs_row_fn(other, inp) != rep_obs:
                    raise AssertionError("Quotient soundness violation: immediate obs mismatch")
        for act in spec.legal_actions_fn(rep):
            for inp in spec.input_domain:
                nxt_b = s2b[spec.transition_fn(rep, act, inp)]
                t_entries.append(((bid, act, inp), nxt_b))
                for other in blk[1:]:
                    if s2b[spec.transition_fn(other, act, inp)] != nxt_b:
                        raise AssertionError("Quotient soundness violation: successor bucket mismatch")

    return CompiledQuotient(
        num_buckets=len(blocks),
        state_to_bucket=tuple((s, s2b[s]) for s in states),
        bucket_to_fiber=tuple((bid, blk) for bid, blk in enumerate(blocks)),
        bucket_transitions=tuple(sorted(t_entries)),
        bucket_obs=tuple(sorted(o_entries)),
        iterations=iters,
    )


# ---------------------------------------------------------------------------
# 2. Local Condition Quotient & Direct-Product Factor Discovery (`×` + `/~`)
# ---------------------------------------------------------------------------

def compute_condition_classes(
    u_size: int,
    w_size: int,
    actions: Sequence[str],
    w_next_fn: Callable[[int, str, int], int],
    *,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[Tuple[int, ...], int]:
    """Groups `u1 ~ u2` iff `∀w, a: w_next(w, a, u1) == w_next(w, a, u2)` (Section 4).

    Returns `(u_to_class_tuple, num_classes)` canonically ordered by min `u` in each class.
    """
    sig_to_u: Dict[Tuple[int, ...], List[int]] = {}
    for u in range(u_size):
        sig: List[int] = []
        for a in actions:
            for w in range(w_size):
                sig.append(w_next_fn(w, a, u))
                if ledger is not None:
                    ledger.structure_search_ops += 1
        sig_to_u.setdefault(tuple(sig), []).append(u)

    groups = sorted(sig_to_u.values(), key=lambda g: g[0])
    u_to_cls = [0] * u_size
    for cid, grp in enumerate(groups):
        for u in grp:
            u_to_cls[u] = cid
    return tuple(u_to_cls), len(groups)


@dataclass(frozen=True)
class DiscoveredProductFactorization:
    """Verified direct-product / coupled-factor decomposition `Q <-> Fin(m_u) × Fin(m_w)`."""

    u_size: int
    w_size: int
    state_to_u: Tuple[Tuple[int, int], ...]
    state_to_w: Tuple[Tuple[int, int], ...]
    # u_next[(u, act)] -> u'
    u_transitions: Tuple[Tuple[Tuple[int, str], int], ...]
    # condition_classes[u] -> cond_cls in 0..num_cond_classes-1
    u_condition_classes: Tuple[int, ...]
    num_cond_classes: int
    # w_next[(w, act, cond_cls)] -> w'
    w_transitions: Tuple[Tuple[Tuple[int, str, int], int], ...]
    coupling_kind: str  # "INDEPENDENT" | "COUPLED_COMPRESSED" | "COUPLED_FULL"
    reused_existing_u: bool
    search_steps: int


def _is_closed_partition(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    part: Mapping[int, int],
    budget_counter: List[int],
    budget_limit: Optional[int],
) -> Optional[Dict[Tuple[int, str], int]]:
    """Checks if `part` is right-congruent under `trans`, returning quotient `u_trans` or None."""
    u_trans: Dict[Tuple[int, str], int] = {}
    for s in states:
        u = part[s]
        for a in actions:
            budget_counter[0] += 1
            if budget_limit is not None and budget_counter[0] > budget_limit:
                return None
            u_nxt = part[trans[(s, a)]]
            key = (u, a)
            if key in u_trans:
                if u_trans[key] != u_nxt:
                    return None
            else:
                u_trans[key] = u_nxt
    return u_trans


def _closure_of_seed_merge(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    initial_pairs: Sequence[Tuple[int, int]],
    budget_counter: List[int],
    budget_limit: Optional[int],
) -> Optional[Dict[int, int]]:
    """Computes smallest right-congruence equivalence relation containing `initial_pairs`."""
    parent = {s: s for s in states}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> bool:
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        if rx < ry:
            parent[ry] = rx
        else:
            parent[rx] = ry
        return True

    queue: List[Tuple[int, int]] = list(initial_pairs)
    while queue:
        x, y = queue.pop(0)
        if union(x, y):
            for a in actions:
                budget_counter[0] += 1
                if budget_limit is not None and budget_counter[0] > budget_limit:
                    return None
                nx, ny = trans[(x, a)], trans[(y, a)]
                if find(nx) != find(ny):
                    queue.append((nx, ny))

    # Canonicalize by min state ID per class
    groups: Dict[int, List[int]] = {}
    for s in states:
        groups.setdefault(find(s), []).append(s)
    ordered = sorted(groups.values(), key=lambda g: g[0])
    out: Dict[int, int] = {}
    for cid, grp in enumerate(ordered):
        for s in grp:
            out[s] = cid
    return out


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def find_prime_cycle_obstruction(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    capacity_limit: int,
) -> Optional[Dict[str, Any]]:
    """Finds an independently checkable prime-cycle obstruction proving no closed factorization fits in `capacity_limit`.

    Theorem: If action `a` has a cycle `C` of prime length `p > capacity_limit`, then for any uniform
    closed partition `u` with `m_u <= capacity_limit < p` classes of size `m_w <= capacity_limit < p`,
    every orbit of `a` in the quotient has length <= m_u < p and thus cannot be divisible by prime `p`,
    forcing `u` to be constant on `C` -> fiber size `m_w >= p > capacity_limit`, contradiction.
    """
    ordered = sorted(set(states))
    for act in actions:
        visited_global: Set[int] = set()
        for s0 in ordered:
            if s0 in visited_global:
                continue
            path: List[int] = []
            pos: Dict[int, int] = {}
            cur = s0
            while cur not in visited_global and cur not in pos:
                pos[cur] = len(path)
                path.append(cur)
                cur = trans[(cur, act)]
            visited_global.update(path)
            if cur in pos:
                cyc = path[pos[cur] :]
                p = len(cyc)
                if p > capacity_limit and _is_prime(p):
                    # Canonicalize cycle starting at smallest state ID
                    min_i = cyc.index(min(cyc))
                    canon_cyc = cyc[min_i:] + cyc[:min_i]
                    return {
                        "action": act,
                        "capacity_limit": capacity_limit,
                        "cycle": list(canon_cyc),
                        "kind": "PRIME_CYCLE_OBSTRUCTION",
                        "prime_length": p,
                        "state_count": len(ordered),
                    }
    return None


def verify_factorization_obstruction_witness(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    witness: Mapping[str, Any],
) -> Tuple[bool, str]:
    """Independently replays and verifies a factorization obstruction witness in O(n) steps."""
    if not isinstance(witness, Mapping):
        return False, "WITNESS_NOT_MAPPING"
    kind = witness.get("kind")
    if kind != "PRIME_CYCLE_OBSTRUCTION":
        return False, f"UNSUPPORTED_OBSTRUCTION_KIND:{kind}"
    act = witness.get("action")
    if act not in actions:
        return False, f"INVALID_ACTION:{act}"
    cyc = witness.get("cycle")
    cap = witness.get("capacity_limit")
    if not isinstance(cyc, list) or not isinstance(cap, int) or isinstance(cap, bool) or cap < 1:
        return False, "MALFORMED_CYCLE_OR_CAP"
    p = len(cyc)
    if p != witness.get("prime_length"):
        return False, "PRIME_LENGTH_MISMATCH"
    if p <= cap or not _is_prime(p):
        return False, f"NOT_PRIME_OVER_CAP:{p}<={cap}"
    state_set = set(states)
    if len(set(cyc)) != p or any(s not in state_set for s in cyc):
        return False, "CYCLE_STATES_NOT_DISTINCT_OR_OUT_OF_DOMAIN"
    for i in range(p):
        nxt = trans.get((cyc[i], act))
        if nxt != cyc[(i + 1) % p]:
            return False, f"CYCLE_TRANSITION_MISMATCH_AT:{i}:{cyc[i]}->{nxt}!={cyc[(i+1)%p]}"
    return True, "VERIFIED_PRIME_CYCLE_OBSTRUCTION"


@dataclass(frozen=True)
class FactorSearchResult:
    """Result of factor discovery distinguishing found solution, verified exhaustive none, and inconclusive search."""

    factorization: Optional[DiscoveredProductFactorization]
    search_exhaustive: bool
    budget_exhausted: bool
    search_steps: int


def _closure_from_partition_merge(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    base_part: Mapping[int, int],
    merge_pair: Tuple[int, int],
    fiber_size: int,
    budget_counter: List[int],
    budget_limit: Optional[int],
) -> Tuple[Optional[Dict[int, int]], bool]:
    """Takes right-congruence closure of `base_part` + `merge_pair`, pruning immediately if any class > `fiber_size`.

    Returns `(canonical_part_or_None, hit_budget)`.
    """
    # Build union-find initialized to `base_part`
    first_of_cls: Dict[int, int] = {}
    parent: Dict[int, int] = {}
    size: Dict[int, int] = {}
    for s in states:
        cid = base_part[s]
        if cid not in first_of_cls:
            first_of_cls[cid] = s
            parent[s] = s
            size[s] = 1
        else:
            root = first_of_cls[cid]
            parent[s] = root
            size[root] += 1

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> Optional[bool]:
        rx, ry = find(x), find(y)
        if rx == ry:
            return False
        if size[rx] + size[ry] > fiber_size:
            return None  # exceeded uniform fiber_size -> prune!
        if rx < ry:
            parent[ry] = rx
            size[rx] += size[ry]
        else:
            parent[rx] = ry
            size[ry] += size[rx]
        return True

    queue: List[Tuple[int, int]] = [merge_pair]
    while queue:
        x, y = queue.pop(0)
        merged = union(x, y)
        if merged is None:
            return None, False
        if merged:
            for a in actions:
                budget_counter[0] += 1
                if budget_limit is not None and budget_counter[0] > budget_limit:
                    return None, True
                nx, ny = trans[(x, a)], trans[(y, a)]
                if find(nx) != find(ny):
                    queue.append((nx, ny))

    groups: Dict[int, List[int]] = {}
    for s in states:
        groups.setdefault(find(s), []).append(s)
    ordered = sorted(groups.values(), key=lambda g: g[0])
    out: Dict[int, int] = {}
    for cid, grp in enumerate(ordered):
        for s in grp:
            out[s] = cid
    return out, False


def _enumerate_uniform_closed_u_partitions(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    m_u: int,
    budget_counter: List[int],
    budget_limit: Optional[int],
    max_expanded: int = 2048,
) -> Tuple[List[Tuple[Dict[int, int], Dict[Tuple[int, str], int]]], bool]:
    """Complete canonical enumeration of closed uniform `m_u`-class partitions via congruence-closure backtracking.

    Returns `(partitions, is_exhaustive)`. Handles arbitrary disconnected orbits (including identity transitions!).
    """
    n = len(states)
    fiber_size = n // m_u
    if m_u * fiber_size != n or m_u <= 1 or fiber_size <= 1:
        return [], True

    init_part: Dict[int, int] = {s: i for i, s in enumerate(states)}
    init_sig = tuple(init_part[s] for s in states)
    seen_partial: Set[Tuple[int, ...]] = {init_sig}
    seen_results: Set[Tuple[int, ...]] = set()
    results: List[Tuple[Tuple[int, ...], Dict[int, int], Dict[Tuple[int, str], int]]] = []
    is_exhaustive = True

    stack: List[Dict[int, int]] = [init_part]
    while stack:
        if budget_limit is not None and budget_counter[0] > budget_limit:
            is_exhaustive = False
            break
        cur = stack.pop()
        # Group current classes
        cls_members: Dict[int, List[int]] = {}
        for s in states:
            cls_members.setdefault(cur[s], []).append(s)

        # Check if all classes have reached exact fiber_size
        incomplete = [cid for cid, mem in sorted(cls_members.items()) if len(mem) < fiber_size]
        if not incomplete:
            if len(cls_members) == m_u:
                sig = tuple(cur[s] for s in states)
                if sig not in seen_results:
                    u_trans = _is_closed_partition(states, actions, trans, cur, budget_counter, budget_limit)
                    if u_trans is not None:
                        seen_results.add(sig)
                        results.append((sig, cur, u_trans))
            continue

        # Pick canonical smallest incomplete class and try merging with every later incomplete class
        c0 = incomplete[0]
        rep0 = cls_members[c0][0]
        sz0 = len(cls_members[c0])
        for c1 in reversed(incomplete[1:]):
            if budget_limit is not None and budget_counter[0] > budget_limit:
                is_exhaustive = False
                break
            if sz0 + len(cls_members[c1]) > fiber_size:
                continue
            rep1 = cls_members[c1][0]
            nxt, hit_b = _closure_from_partition_merge(
                states, actions, trans, cur, (rep0, rep1), fiber_size, budget_counter, budget_limit
            )
            if hit_b:
                is_exhaustive = False
                break
            if nxt is None:
                continue
            nxt_sig = tuple(nxt[s] for s in states)
            if nxt_sig not in seen_partial:
                if len(seen_partial) >= max_expanded:
                    is_exhaustive = False
                    continue
                seen_partial.add(nxt_sig)
                stack.append(nxt)

    results.sort(key=lambda item: item[0])
    return [(p, ut) for _, p, ut in results], is_exhaustive


def _find_best_complementary_w(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    u_part: Mapping[int, int],
    u_trans: Mapping[Tuple[int, str], int],
    m_u: int,
    m_w: int,
    budget_counter: List[int],
    budget_limit: Optional[int],
    hinted_w_part: Optional[Mapping[int, int]] = None,
    readout_validator: Optional[Callable[[Mapping[int, int], Mapping[int, int], int, int], bool]] = None,
) -> Optional[Tuple[Dict[int, int], Tuple[int, ...], int, Dict[Tuple[int, str, int], int]]]:
    """Finds canonical complementary coordinate `w` forming a bijection with `u` and minimizing condition classes."""
    fibers: List[List[int]] = [[] for _ in range(m_u)]
    for s in states:
        fibers[u_part[s]].append(s)
    for f in fibers:
        f.sort()
        if len(f) != m_w:
            return None

    def evaluate_w(w_part: Mapping[int, int]) -> Optional[Tuple[int, Tuple[int, ...], Dict[Tuple[int, str, int], int]]]:
        # Verify bijection (u, w) <-> state
        pair_to_s: Dict[Tuple[int, int], int] = {}
        for s in states:
            pair = (u_part[s], w_part[s])
            if pair in pair_to_s:
                return None
            pair_to_s[pair] = s
        if len(pair_to_s) != m_u * m_w:
            return None
        if readout_validator is not None and not readout_validator(u_part, w_part, m_u, m_w):
            return None

        # Check exact w_next(w, act, u)
        def w_next(w: int, act: str, u: int) -> int:
            s = pair_to_s[(u, w)]
            return w_part[trans[(s, act)]]

        # Compute condition classes over u
        sig_to_u: Dict[Tuple[int, ...], List[int]] = {}
        for u in range(m_u):
            sig: List[int] = []
            for a in actions:
                for w in range(m_w):
                    budget_counter[0] += 1
                    if budget_limit is not None and budget_counter[0] > budget_limit:
                        return None
                    sig.append(w_next(w, a, u))
            sig_to_u.setdefault(tuple(sig), []).append(u)

        groups = sorted(sig_to_u.values(), key=lambda g: g[0])
        u_to_cls = [0] * m_u
        for cid, grp in enumerate(groups):
            for u in grp:
                u_to_cls[u] = cid
        n_cls = len(groups)

        w_trans: Dict[Tuple[int, str, int], int] = {}
        for cid, grp in enumerate(groups):
            u_rep = grp[0]
            for a in actions:
                for w in range(m_w):
                    w_trans[(w, a, cid)] = w_next(w, a, u_rep)
        return n_cls, tuple(u_to_cls), w_trans

    best: Optional[Tuple[int, Tuple[int, ...], Dict[int, int], Tuple[int, ...], int, Dict[Tuple[int, str, int], int]]] = None

    # First try hinted_w_part if provided (reuse existing factor!)
    if hinted_w_part is not None:
        ev = evaluate_w(hinted_w_part)
        if ev is not None:
            n_cls, u_to_cls, w_trans = ev
            w_sig = tuple(hinted_w_part[s] for s in states)
            best = (n_cls, w_sig, dict(hinted_w_part), u_to_cls, n_cls, w_trans)
            if n_cls == 1:
                return best[2], best[3], best[4], best[5]

    # Transport-based candidate alignments from fiber 0 using actions that move u -> u' != u
    # plus canonical permutation check for small fibers (m_w <= 4)
    w_base: Dict[int, int] = {s: idx for idx, s in enumerate(fibers[0])}

    # Try action-transported alignment along every action that creates a connected u-graph
    for transport_act in actions:
        if budget_limit is not None and budget_counter[0] > budget_limit:
            break
        w_cand = dict(w_base)
        visited_u = {0}
        cur_u = 0
        ok = True
        while len(visited_u) < m_u:
            nxt_u = u_trans[(cur_u, transport_act)]
            if nxt_u in visited_u:
                ok = False
                break
            for s in fibers[cur_u]:
                nxt_s = trans[(s, transport_act)]
                if u_part[nxt_s] != nxt_u:
                    ok = False
                    break
                w_cand[nxt_s] = w_cand[s]
            if not ok or any(s not in w_cand for s in fibers[nxt_u]) or len({w_cand[s] for s in fibers[nxt_u]}) != m_w:
                ok = False
                break
            visited_u.add(nxt_u)
            cur_u = nxt_u
        if ok:
            ev = evaluate_w(w_cand)
            if ev is not None:
                n_cls, u_to_cls, w_trans = ev
                w_sig = tuple(w_cand[s] for s in states)
                cand_key = (n_cls, w_sig)
                if best is None or cand_key < (best[0], best[1]):
                    best = (n_cls, w_sig, w_cand, u_to_cls, n_cls, w_trans)

    # Also test natural sorted-order alignment across all fibers
    w_sorted: Dict[int, int] = {}
    for u in range(m_u):
        for w_idx, s in enumerate(fibers[u]):
            w_sorted[s] = w_idx
    ev = evaluate_w(w_sorted)
    if ev is not None:
        n_cls, u_to_cls, w_trans = ev
        w_sig = tuple(w_sorted[s] for s in states)
        cand_key = (n_cls, w_sig)
        if best is None or cand_key < (best[0], best[1]):
            best = (n_cls, w_sig, w_sorted, u_to_cls, n_cls, w_trans)

    # If still no compressed/independent alignment found and domain is small, do canonical backtracking
    # checking fiber-by-fiber alignments against fiber 0's w-rule
    if (best is None or best[0] == m_u) and m_w <= 4 and m_u <= 4:
        # Look for an action that preserves u on fiber 0 and matches permutations across other fibers
        perms = list(itertools.permutations(range(m_w)))
        # Match each fiber u > 0 independently against fiber 0's w-action signatures
        fiber_options: List[List[Dict[int, int]]] = [[dict(w_base)]]
        for u in range(1, m_u):
            opts: List[Tuple[int, Dict[int, int]]] = []
            for p in perms:
                if budget_limit is not None and budget_counter[0] > budget_limit:
                    break
                fmap = {fibers[u][idx]: p[idx] for idx in range(m_w)}
                # Count how many self-u actions agree with fiber 0's w-rule
                matches = 0
                for a in actions:
                    if u_trans[(0, a)] == 0 and u_trans[(u, a)] == u:
                        agree = True
                        for w_i in range(m_w):
                            s0_w = fibers[0][w_i]
                            w0_nxt = w_base[trans[(s0_w, a)]]
                            # find s_u with fmap[s_u] == w_i
                            su_w = next(s for s in fibers[u] if fmap[s] == w_i)
                            wu_nxt = fmap[trans[(su_w, a)]]
                            budget_counter[0] += 1
                            if wu_nxt != w0_nxt:
                                agree = False
                                break
                        if agree:
                            matches += 1
                opts.append((-matches, fmap))
            opts.sort(key=lambda x: x[0])
            # Keep top 4 best-aligned permutations per fiber (or all 24 when readout_validator is active & m_u == 2)
            keep_k = len(opts) if (readout_validator is not None and m_u == 2 and m_w <= 4) else 4
            fiber_options.append([m for _, m in opts[:keep_k]])

        for combo in itertools.product(*fiber_options):
            if budget_limit is not None and budget_counter[0] > budget_limit:
                break
            w_cand = {}
            for d in combo:
                w_cand.update(d)
            ev = evaluate_w(w_cand)
            if ev is not None:
                n_cls, u_to_cls, w_trans = ev
                w_sig = tuple(w_cand[s] for s in states)
                cand_key = (n_cls, w_sig)
                if best is None or cand_key < (best[0], best[1]):
                    best = (n_cls, w_sig, w_cand, u_to_cls, n_cls, w_trans)
                    if n_cls == 1:
                        break

    if best is None:
        return None
    return best[2], best[3], best[4], best[5]


def discover_product_factors_certified(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    *,
    existing_u_part: Optional[Mapping[int, int]] = None,
    existing_w_part: Optional[Mapping[int, int]] = None,
    readout_validator: Optional[Callable[[Mapping[int, int], Mapping[int, int], int, int], bool]] = None,
    max_factor_size: Optional[int] = None,
    search_budget: Optional[int] = None,
    ledger: Optional[ResourceLedger] = None,
) -> FactorSearchResult:
    """Canonical factor discovery returning explicit exhaustiveness status (`FactorSearchResult`).

    - Never claims `search_exhaustive=True` if budget ran out, `readout_validator` restricted candidates
      non-exhaustively, or any divisor branch was truncated!
    """
    ordered_states = tuple(sorted(set(states)))
    n = len(ordered_states)
    budget_counter = [0]

    def build_result(
        u_part: Mapping[int, int],
        u_trans: Mapping[Tuple[int, str], int],
        w_part: Mapping[int, int],
        u_to_cls: Tuple[int, ...],
        n_cls: int,
        w_trans: Mapping[Tuple[int, str, int], int],
        reused: bool,
    ) -> DiscoveredProductFactorization:
        m_u = len(set(u_part.values()))
        m_w = len(set(w_part.values()))
        if n_cls == 1:
            ckind = "INDEPENDENT"
        elif n_cls < m_u:
            ckind = "COUPLED_COMPRESSED"
        else:
            ckind = "COUPLED_FULL"
        if ledger is not None:
            ledger.structure_search_ops += budget_counter[0]
        return DiscoveredProductFactorization(
            u_size=m_u,
            w_size=m_w,
            state_to_u=tuple((s, u_part[s]) for s in ordered_states),
            state_to_w=tuple((s, w_part[s]) for s in ordered_states),
            u_transitions=tuple(sorted(u_trans.items())),
            u_condition_classes=u_to_cls,
            num_cond_classes=n_cls,
            w_transitions=tuple(sorted(w_trans.items())),
            coupling_kind=ckind,
            reused_existing_u=reused,
            search_steps=budget_counter[0],
        )

    # Priority 1: Reuse existing factor partition if provided and valid
    if existing_u_part is not None:
        m_u = len(set(existing_u_part.values()))
        if m_u > 1 and n % m_u == 0:
            m_w = n // m_u
            if max_factor_size is None or (m_u <= max_factor_size and m_w <= max_factor_size):
                u_trans = _is_closed_partition(ordered_states, actions, trans, existing_u_part, budget_counter, search_budget)
                if u_trans is not None:
                    found_w = _find_best_complementary_w(
                        ordered_states,
                        actions,
                        trans,
                        existing_u_part,
                        u_trans,
                        m_u,
                        m_w,
                        budget_counter,
                        search_budget,
                        hinted_w_part=existing_w_part,
                        readout_validator=readout_validator,
                    )
                    if found_w is not None:
                        w_part, u_to_cls, n_cls, w_trans = found_w
                        fac = build_result(existing_u_part, u_trans, w_part, u_to_cls, n_cls, w_trans, reused=True)
                        return FactorSearchResult(fac, True, False, budget_counter[0])

    # Priority 2: Deterministic canonical search ordered by factor sizes (preferring balanced min-capacity `max(m_u, m_w)`)
    divisors = [
        d for d in range(2, n)
        if n % d == 0 and (max_factor_size is None or (d <= max_factor_size and (n // d) <= max_factor_size))
    ]
    best_found: Optional[Tuple[int, int, int, int, Tuple[int, ...], Any]] = None
    all_exhaustive = True
    hit_budget = False

    for m_u in divisors:
        m_w = n // m_u
        if search_budget is not None and budget_counter[0] > search_budget:
            all_exhaustive = False
            hit_budget = True
            break
        u_cands, u_exh = _enumerate_uniform_closed_u_partitions(
            ordered_states, actions, trans, m_u, budget_counter, search_budget
        )
        if not u_exh:
            all_exhaustive = False
        if search_budget is not None and budget_counter[0] > search_budget:
            hit_budget = True
        for u_part, u_trans in u_cands:
            if search_budget is not None and budget_counter[0] > search_budget:
                all_exhaustive = False
                hit_budget = True
                break
            found_w = _find_best_complementary_w(
                ordered_states,
                actions,
                trans,
                u_part,
                u_trans,
                m_u,
                m_w,
                budget_counter,
                search_budget,
                readout_validator=readout_validator,
            )
            if found_w is None:
                # If readout_validator was used and m_w > 4 or m_u > 2, _find_best_complementary_w is heuristic
                if readout_validator is not None and not (m_u == 2 and m_w <= 4):
                    all_exhaustive = False
                continue
            w_part, u_to_cls, n_cls, w_trans = found_w
            u_sig = tuple(u_part[s] for s in ordered_states)
            rank_key = (n_cls, max(m_u, m_w), m_u, m_w, u_sig)
            if best_found is None or rank_key < best_found[:5]:
                best_found = (n_cls, max(m_u, m_w), m_u, m_w, u_sig, (u_part, u_trans, w_part, u_to_cls, n_cls, w_trans))

    if best_found is None:
        if ledger is not None:
            ledger.structure_search_ops += budget_counter[0]
        return FactorSearchResult(None, all_exhaustive and not hit_budget, hit_budget, budget_counter[0])

    u_part, u_trans, w_part, u_to_cls, n_cls, w_trans = best_found[5]
    fac = build_result(u_part, u_trans, w_part, u_to_cls, n_cls, w_trans, reused=False)
    return FactorSearchResult(fac, all_exhaustive, hit_budget, budget_counter[0])


def discover_product_factors(
    states: Sequence[int],
    actions: Sequence[str],
    trans: Mapping[Tuple[int, str], int],
    *,
    existing_u_part: Optional[Mapping[int, int]] = None,
    existing_w_part: Optional[Mapping[int, int]] = None,
    readout_validator: Optional[Callable[[Mapping[int, int], Mapping[int, int], int, int], bool]] = None,
    max_factor_size: Optional[int] = None,
    search_budget: Optional[int] = None,
    ledger: Optional[ResourceLedger] = None,
) -> Optional[DiscoveredProductFactorization]:
    """Discovers a canonical direct-product / coupled-condition factorization of `trans` (Section 4)."""
    return discover_product_factors_certified(
        states,
        actions,
        trans,
        existing_u_part=existing_u_part,
        existing_w_part=existing_w_part,
        readout_validator=readout_validator,
        max_factor_size=max_factor_size,
        search_budget=search_budget,
        ledger=ledger,
    ).factorization


# ---------------------------------------------------------------------------
# 3. Physical Deployment Builders (Section 3, 4 & 5)
# ---------------------------------------------------------------------------

def compile_factor_rule_table(
    *,
    factor_name: str,
    domain_size: int,
    stride: int,
    actions: Sequence[str],
    dep_factors: Tuple[str, ...],
    dep_cond_tables: Tuple[Tuple[int, ...], ...],
    rule_fn: Callable[[int, str, Tuple[int, ...]], int],
) -> FactorRuleTable:
    """Compiles a single internal factor rule table independently (no flat joint table!)."""
    if dep_factors:
        class_domains = [sorted(set(tbl)) for tbl in dep_cond_tables]
        cond_combos = list(itertools.product(*class_domains))
    else:
        cond_combos = [()]
    entries: List[FactorTransitionEntry] = []
    for lv in range(domain_size):
        for act in actions:
            for dc in cond_combos:
                nxt = rule_fn(lv, act, dc)
                entries.append(
                    FactorTransitionEntry(
                        local_val=lv,
                        action=act,
                        dep_conds=dc,
                        ext_conds=(),
                        next_local_val=nxt,
                    )
                )
    return FactorRuleTable(
        factor_name=factor_name,
        domain_size=domain_size,
        stride=stride,
        dep_factors=dep_factors,
        dep_cond_tables=dep_cond_tables,
        ext_cond_indices=(),
        local_transitions=tuple(entries),
    )


def build_section5_single_node(
    *,
    version: int = 1,
    m_size: int = 4,
    capacity_limit: int = 16,
    init_vw: Tuple[int, int] = (2, 1),
    receiver_id: str = "B",
    f_step: Optional[Callable[[int, str], int]] = None,
    g_step: Optional[Callable[[int, str, int], int]] = None,
    u_cond_classes: Optional[Tuple[int, ...]] = None,
    use_factored_tables: bool = True,
) -> Tuple[GraphProgram, StructuralProvenance]:
    """Builds the Section 5 single-node factored CLUnity deployment (1 physical node, 16 states).

    Stage 2: By default (`use_factored_tables=True`), compiles and stores `F`, `G`, and `G`'s condition
    classifier table (`dep_cond_tables`) SEPARATELY inside `NodeProgram.factored_transition` with
    `transitions = ()` (ZERO flat joint 16-state table!), while live state remains a single integer `q = 4v + w`.
    """
    if capacity_limit < m_size * m_size:
        raise ValueError(
            f"Single node capacity_limit ({capacity_limit}) < distinguishable states ({m_size * m_size})"
        )
    actions = ("HOLD", "STEP")
    cond_cls = tuple(v % 2 for v in range(m_size)) if u_cond_classes is None else u_cond_classes
    if f_step is None:
        f_step = lambda v, act: v if act == "HOLD" else (v + 1) % m_size
    if g_step is None:
        g_step = lambda w, act, c: w if act == "HOLD" else (w + c) % m_size

    n_states = m_size * m_size
    bias = tuple(Bipolar(q, 0) for q in range(n_states))
    weights = tuple(() for _ in range(n_states))

    factor_f = compile_factor_rule_table(
        factor_name="F",
        domain_size=m_size,
        stride=m_size,
        actions=actions,
        dep_factors=(),
        dep_cond_tables=(),
        rule_fn=lambda v, act, _dc: f_step(v, act),
    )
    factor_g = compile_factor_rule_table(
        factor_name="G",
        domain_size=m_size,
        stride=1,
        actions=actions,
        dep_factors=("F",),
        dep_cond_tables=(cond_cls,),
        rule_fn=lambda w, act, dc: g_step(w, act, dc[0]),
    )

    if use_factored_tables:
        flat_transitions: Tuple[TransitionEntry, ...] = ()
        factored_prog: Optional[FactoredTransitionProgram] = FactoredTransitionProgram(
            factors=(factor_f, factor_g)
        )
    else:
        flat_list: List[TransitionEntry] = []
        for v in range(m_size):
            for w in range(m_size):
                q = m_size * v + w
                for act in actions:
                    nv = f_step(v, act)
                    nw = g_step(w, act, cond_cls[v])
                    flat_list.append(TransitionEntry(q=q, action=act, cond_tuple=(), q_next=m_size * nv + nw))
        flat_transitions = tuple(flat_list)
        factored_prog = None

    output_fields = (
        ProjectionRule(field_name="old_field", op="floordiv_net", param_a=m_size, result_kind="scalar", bit_width=2),
        ProjectionRule(field_name="new_field", op="net", param_a=1, result_kind="scalar", bit_width=4),
    )

    init_q = m_size * init_vw[0] + init_vw[1]
    prog = NodeProgram(
        program_id="prog_single_vw",
        version=version,
        num_buckets=n_states,
        capacity_limit=capacity_limit,
        init_bucket=init_q,
        actions=actions,
        input_ports=(),
        bias=bias,
        weights=weights,
        input_conds=(),
        transitions=flat_transitions,
        output_fields=output_fields,
        factored_transition=factored_prog,
    )

    binding = Binding(
        sender_id="A",
        receiver_id=receiver_id,
        target_port="main_port",
        field_routes=(
            FieldRoute(output_field="old_field", target_slot="old_field"),
            FieldRoute(output_field="new_field", target_slot="new_field"),
        ),
        delay=0,
    )
    receiver = ReceiverSpec(
        receiver_id=receiver_id,
        slots=(
            PortSpec(port_id="old_field", kind="scalar", max_val=m_size - 1, bit_width=2),
            PortSpec(port_id="new_field", kind="scalar", max_val=n_states - 1, bit_width=4),
        ),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=version,
        programs=(prog,),
        node_to_program=(("A", "prog_single_vw"),),
        bindings=(("A", binding),),
        receivers=(receiver,),
    )

    s2b = tuple(((v, w), m_size * v + w) for v in range(m_size) for w in range(m_size))
    factors = (
        FactorDependency(
            factor_name="F",
            domain_size=m_size,
            depends_on=(),
            condition_classes=(),
            rule_digest=factor_f.rule_digest(),
        ),
        FactorDependency(
            factor_name="G",
            domain_size=m_size,
            depends_on=("F",),
            condition_classes=(("F", cond_cls),),
            rule_digest=factor_g.rule_digest(),
        ),
    )
    prov = StructuralProvenance(
        graph_version=version,
        state_to_bucket=(("A", s2b),),
        factors=factors,
        contracts=(),
    )
    return gp, prov


def build_section5_peer_two_node(
    *,
    version: int = 1,
    m_size: int = 4,
    node_capacity_limit: int = 4,
    init_vw: Tuple[int, int] = (2, 1),
    receiver_id: str = "B",
    f_step: Optional[Callable[[int, str], int]] = None,
    g_step: Optional[Callable[[int, str, int], int]] = None,
    u_cond_classes: Optional[Tuple[int, ...]] = None,
    parity_only_wire_bug: bool = False,
) -> Tuple[GraphProgram, StructuralProvenance]:
    """Builds the Section 5 peer 2-node deployment `V -> W -> B` (zero 0-state parent shell!).

    - `V` (4 states): sends full pre-step `v` as `Bipolar(v, 0)` along 0-tick edge `V -> W`.
    - `W` (4 states): computes `z = (w, 0) + (4, 0) ⊗ (v, 0) = (4v + w, 0)`, projects
      `(old_field = v, new_field = 4v + w)` to `B`, and locally classifies `v` into `u_cond_classes[v]`
      for `T_W(w, action, cond_cls)`.
    - Setting `parity_only_wire_bug=True` intentionally truncates wire `V -> W` to 1-bit parity (for
      negative acceptance test proving old_field breaks on v=0 vs v=2!).
    """
    if node_capacity_limit < m_size:
        raise ValueError(f"node_capacity_limit ({node_capacity_limit}) < m_size ({m_size})")

    actions = ("HOLD", "STEP")
    cond_cls = tuple(v % 2 for v in range(m_size)) if u_cond_classes is None else u_cond_classes
    if f_step is None:
        f_step = lambda v, act: v if act == "HOLD" else (v + 1) % m_size
    if g_step is None:
        g_step = lambda w, act, c: w if act == "HOLD" else (w + c) % m_size

    # Program V
    v_trans = tuple(
        TransitionEntry(q=v, action=act, cond_tuple=(), q_next=f_step(v, act))
        for v in range(m_size)
        for act in actions
    )
    if parity_only_wire_bug:
        v_out_rule = ProjectionRule(field_name="v_wire", op="mod_net", param_a=2, result_kind="scalar", bit_width=1)
    else:
        v_out_rule = ProjectionRule(field_name="v_wire", op="bipolar", param_a=1, result_kind="bipolar", bit_width=2)

    prog_v = NodeProgram(
        program_id="prog_V",
        version=version,
        num_buckets=m_size,
        capacity_limit=node_capacity_limit,
        init_bucket=init_vw[0],
        actions=actions,
        input_ports=(),
        bias=tuple(Bipolar(v, 0) for v in range(m_size)),
        weights=tuple(() for _ in range(m_size)),
        input_conds=(),
        transitions=v_trans,
        output_fields=(v_out_rule,),
    )

    # Program W
    v_in_port = PortSpec(
        port_id="v_in",
        kind="bipolar",
        unit="state_v",
        max_val=m_size - 1,
        bit_width=1 if parity_only_wire_bug else 2,
        optional=False,
        absent_behavior="error",
    )
    v_cond = InputCondSpec(
        slot_id="v_in",
        op="net_map",
        value_map=tuple((v, cond_cls[v]) for v in range(m_size)),
        absent_class=-1,
        default_class=0,
        cond_cost=1,
    )
    unique_cls = sorted(set(cond_cls))
    w_trans = tuple(
        TransitionEntry(q=w, action=act, cond_tuple=(c,), q_next=g_step(w, act, c))
        for w in range(m_size)
        for act in actions
        for c in unique_cls
    )
    prog_w = NodeProgram(
        program_id="prog_W",
        version=version,
        num_buckets=m_size,
        capacity_limit=node_capacity_limit,
        init_bucket=init_vw[1],
        actions=actions,
        input_ports=(v_in_port,),
        bias=tuple(Bipolar(w, 0) for w in range(m_size)),
        weights=tuple((Bipolar(m_size, 0),) for _ in range(m_size)),
        input_conds=(v_cond,),
        transitions=w_trans,
        output_fields=(
            ProjectionRule(field_name="old_field", op="floordiv_net", param_a=m_size, result_kind="scalar", bit_width=2),
            ProjectionRule(field_name="new_field", op="net", param_a=1, result_kind="scalar", bit_width=4),
        ),
    )

    bind_v = Binding(
        sender_id="V",
        receiver_id="W",
        target_port="coord_in",
        field_routes=(FieldRoute(output_field="v_wire", target_slot="v_in"),),
        delay=0,
    )
    bind_w = Binding(
        sender_id="W",
        receiver_id=receiver_id,
        target_port="main_port",
        field_routes=(
            FieldRoute(output_field="old_field", target_slot="old_field"),
            FieldRoute(output_field="new_field", target_slot="new_field"),
        ),
        delay=0,
    )
    receiver = ReceiverSpec(
        receiver_id=receiver_id,
        slots=(
            PortSpec(port_id="old_field", kind="scalar", max_val=m_size - 1, bit_width=2),
            PortSpec(port_id="new_field", kind="scalar", max_val=m_size * m_size - 1, bit_width=4),
        ),
    )
    gp = GraphProgram(
        format_version=1,
        graph_version=version,
        programs=(prog_v, prog_w),
        node_to_program=(("V", "prog_V"), ("W", "prog_W")),
        bindings=(("V", bind_v), ("W", bind_w)),
        receivers=(receiver,),
    )

    f_table = {f"{v}:{act}": f_step(v, act) for v in range(m_size) for act in actions}
    g_table = {f"{w}:{act}:{c}": g_step(w, act, c) for w in range(m_size) for act in actions for c in unique_cls}
    prov = StructuralProvenance(
        graph_version=version,
        state_to_bucket=(
            ("V", tuple(((v, w), v) for v in range(m_size) for w in range(m_size))),
            ("W", tuple(((v, w), w) for v in range(m_size) for w in range(m_size))),
        ),
        factors=(
            FactorDependency("F", m_size, (), (), canonical_sha256(f_table)),
            FactorDependency("G", m_size, ("F",), (("F", cond_cls),), canonical_sha256(g_table)),
        ),
        contracts=(),
    )
    return gp, prov


# ---------------------------------------------------------------------------
# 4. Upward Packaging & Verified Physical Fusion (Section 4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PackagedSubgraphInterface:
    """Public interface of a packaged subgraph preserving child & communication accounting."""

    package_id: str
    member_nodes: Tuple[str, ...]
    exit_node_id: str
    external_binding: Optional[Binding]
    physical_node_count: int
    internal_edge_count: int
    total_child_buckets: int
    joint_product_states: int


def package_subgraph(
    gp: GraphProgram,
    member_nodes: Sequence[str],
    package_id: str,
) -> PackagedSubgraphInterface:
    """Packages a subgraph as one external CLUnity interface iff at most 1 active out-edge crosses out (Section 4)."""
    mset = set(member_nodes)
    bmap = gp.binding_map()
    cross_out: List[Tuple[str, Binding]] = []
    internal_edges = 0
    for nid in sorted(mset):
        b = bmap[nid]
        if b is None:
            continue
        if b.receiver_id in mset:
            internal_edges += 1
        else:
            cross_out.append((nid, b))

    if len(cross_out) > 1:
        raise ValueError(
            f"Subgraph {package_id!r} has {len(cross_out)} external active out-edges (> 1): "
            f"{[x[0] for x in cross_out]}"
        )

    exit_nid = cross_out[0][0] if cross_out else sorted(mset)[-1]
    ext_b = cross_out[0][1] if cross_out else None
    bucket_counts = [gp.node_program(nid).num_buckets for nid in sorted(mset)]
    joint_prod = 1
    for bc in bucket_counts:
        joint_prod *= bc

    return PackagedSubgraphInterface(
        package_id=package_id,
        member_nodes=tuple(sorted(mset)),
        exit_node_id=exit_nid,
        external_binding=ext_b,
        physical_node_count=len(mset),
        internal_edge_count=internal_edges,
        total_child_buckets=sum(bucket_counts),
        joint_product_states=joint_prod,
    )


def verify_physical_fusion_equivalence(
    multi_gp: GraphProgram,
    fused_gp: GraphProgram,
    state_correspondence: Sequence[Tuple[Mapping[str, int], Mapping[str, int]]],
    actions: Sequence[str],
    *,
    ledger: Optional[ResourceLedger] = None,
) -> Tuple[bool, str]:
    """Verifies capacity and exact 1-step & 2-step tick-by-tick equivalence between multi-node and fused graphs."""
    for nid in fused_gp.node_ids():
        p = fused_gp.node_program(nid)
        if p.num_buckets > p.capacity_limit:
            return False, f"FUSED_CAPACITY_EXCEEDED:{nid}"

    for multi_init, fused_init in state_correspondence:
        for a1 in actions:
            for a2 in actions:
                sm = LiveSnapshot(multi_gp.graph_version, 0, 0, tuple(sorted(multi_init.items())), ())
                sf = LiveSnapshot(fused_gp.graph_version, 0, 0, tuple(sorted(fused_init.items())), ())
                for act in (a1, a2):
                    rm = step_graph(multi_gp, sm, ExternalFrame(actions={"*": act}), ledger=ledger)
                    rf = step_graph(fused_gp, sf, ExternalFrame(actions={"*": act}), ledger=ledger)
                    if ledger is not None:
                        ledger.verification_ops += 1
                    m_rec = [(r.receiver_id, r.slot_values, r.slot_stresses, r.overload_slots) for r in rm.receiver_observations]
                    f_rec = [(r.receiver_id, r.slot_values, r.slot_stresses, r.overload_slots) for r in rf.receiver_observations]
                    if m_rec != f_rec:
                        return False, f"FUSION_DELIVERY_MISMATCH:init={multi_init},seq={(a1,a2)},{m_rec}!={f_rec}"
                    sm = rm.snapshot_next
                    sf = rf.snapshot_next
    return True, "OK"
