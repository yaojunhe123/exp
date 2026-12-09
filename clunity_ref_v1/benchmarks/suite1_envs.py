"""Zero-Cheat Black-Box Benchmark Suite 1 Environments & Independent Referee.

Covers:
1. Tomita 1-7 regular grammar finite-state machines.
2. DeepMind Chomsky Hierarchy Regular tasks (`ParityCheck`, `EvenPairs`, `CycleNavigation`, `ModArith5_Affine`).
3. Local LearnLib-format `.dot` Mealy protocol fixtures (`coffee_machine`, `door_controller`, `tcp_lite`, `auth_handshake_hidden`).
4. Honest negative anti-cheat control (`DeepLock-6` accepting strings containing `"11111"`).
5. Compositional Drift benchmark (`Parity x Mod3` -> drifted `Mod3` coupled to untouched `Parity`) via
   zero-hint `BlackBoxMultiChannelOracle` and stateful `LiveDriftWorld`.

Anti-Cheat Guarantee:
- All ground-truth states, transitions, and outputs are stored strictly inside Python private `__*` fields.
- Public API exposes ONLY `alphabet`, `query_trace(word)` (or `query_trace_channels(word)`),
  `queries_used`, `symbols_queried`, `max_queries`.
- Hard `max_queries` budget raises `ProbeBudgetExceeded` BEFORE executing an over-budget query.
- ZERO white-box state probes (`STATE_COUNT_PROBE`, `STATE_STEP_PROBE`, `EQ`) exist anywhere.
- Held-out long-string splits (`L_100_balanced`, `L_500_balanced`) use backward-DP class-balanced
  sampling and full-prefix trajectory verification (all `len(w)+1` prefixes).
"""

from __future__ import annotations

import pathlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..runtime import step_graph
from ..types_and_algebra import (
    ExternalFrame,
    GraphProgram,
    LiveSnapshot,
    ResourceLedger,
    make_initial_snapshot,
    require_exact_int,
)

DOT_DIR = pathlib.Path(__file__).resolve().parent / "dot_machines"


class ProbeBudgetExceeded(RuntimeError):
    """Raised when `BlackBoxSequenceOracle.query_trace` reaches its declared `max_queries` ceiling."""


def _pure_int_lcg_next(state: int) -> int:
    """Deterministic 64-bit integer LCG (zero floats!)."""
    return (6364136223846793005 * state + 1442695040888963407) & ((1 << 64) - 1)


def generate_lcg_word_suite(
    alphabet: Sequence[str],
    *,
    seed: int,
    short_count: int = 200,
    short_max_len: int = 20,
    len100_count: int = 100,
    len500_count: int = 50,
) -> Dict[str, Tuple[Tuple[str, ...], ...]]:
    """Generates held-out evaluation words using pure integer LCG (strictly zero floats!)."""
    alpha = tuple(alphabet)
    m = len(alpha)
    rng = seed & ((1 << 64) - 1)

    def next_int(bound: int) -> int:
        nonlocal rng
        rng = _pure_int_lcg_next(rng)
        return (rng >> 16) % bound

    short_words: List[Tuple[str, ...]] = [()]
    for a in alpha:
        short_words.append((a,))
    while len(short_words) < short_count:
        length = next_int(short_max_len + 1)
        short_words.append(tuple(alpha[next_int(m)] for _ in range(length)))

    words_100: List[Tuple[str, ...]] = []
    for _ in range(len100_count):
        words_100.append(tuple(alpha[next_int(m)] for _ in range(100)))

    words_500: List[Tuple[str, ...]] = []
    for _ in range(len500_count):
        words_500.append(tuple(alpha[next_int(m)] for _ in range(500)))

    return {
        "L_le_20": tuple(short_words),
        "L_100": tuple(words_100),
        "L_500": tuple(words_500),
    }


@dataclass(frozen=True)
class ParsedDotMealy:
    """Parsed `.dot` deterministic Mealy protocol fixture."""

    name: str
    states: Tuple[str, ...]
    init_state: str
    alphabet: Tuple[str, ...]
    output_vocab: Tuple[str, ...]
    transitions: Dict[Tuple[str, str], Tuple[str, str]]  # (state, sym) -> (next_state, out_sym)

    def distinct_1step_signature_count(self) -> int:
        """Referee/diagnostic helper counting distinct 1-step output vectors across all states."""
        sigs = {
            tuple(self.transitions[(st, sym)][1] for sym in self.alphabet)
            for st in self.states
        }
        return len(sigs)


_EDGE_RE = re.compile(r'^\s*([A-Za-z0-9_]+)\s*->\s*([A-Za-z0-9_]+)\s*\[label="([^"/]+)/([^"/]+)"\]\s*;?\s*$')
_START_RE = re.compile(r'^\s*__start0\s*->\s*([A-Za-z0-9_]+)\s*;?\s*$')
_NODE_RE = re.compile(r'^\s*([A-Za-z0-9_]+)\s*\[')


def parse_dot_mealy(dot_text: str, name: str = "dot_mealy") -> ParsedDotMealy:
    """Parses a LearnLib-format Mealy `.dot` file and validates completeness."""
    init_state: Optional[str] = None
    states_set: set[str] = set()
    alpha_list: List[str] = []
    alpha_seen: set[str] = set()
    out_list: List[str] = ["INIT"]
    out_seen: set[str] = {"INIT"}
    trans: Dict[Tuple[str, str], Tuple[str, str]] = {}

    for line in dot_text.splitlines():
        s_m = _START_RE.match(line)
        if s_m:
            init_state = s_m.group(1)
            continue
        e_m = _EDGE_RE.match(line)
        if e_m:
            src = e_m.group(1).strip()
            dst = e_m.group(2).strip()
            in_sym = e_m.group(3).strip()
            out_sym = e_m.group(4).strip()
            states_set.add(src)
            states_set.add(dst)
            if in_sym not in alpha_seen:
                alpha_seen.add(in_sym)
                alpha_list.append(in_sym)
            if out_sym not in out_seen:
                out_seen.add(out_sym)
                out_list.append(out_sym)
            key = (src, in_sym)
            if key in trans:
                raise ValueError(f"Non-deterministic transition {key} in {name}")
            trans[key] = (dst, out_sym)
            continue
        n_m = _NODE_RE.match(line)
        if n_m:
            node = n_m.group(1).strip()
            if not node.startswith("__"):
                states_set.add(node)

    if init_state is None:
        raise ValueError(f"Missing `__start0 -> ...;` in {name}")
    states = tuple(sorted(states_set))
    alphabet = tuple(alpha_list)
    for st in states:
        for sym in alphabet:
            if (st, sym) not in trans:
                raise ValueError(f"Incomplete Mealy table in {name}: missing ({st}, {sym})")

    return ParsedDotMealy(
        name=name,
        states=states,
        init_state=init_state,
        alphabet=alphabet,
        output_vocab=tuple(out_list),
        transitions=trans,
    )


class BlackBoxSequenceOracle:
    """Strictly encapsulated sequence oracle with ZERO white-box state/transition leakage."""

    def __init__(
        self,
        *,
        task_name: str,
        alphabet: Sequence[str],
        init_state: int,
        trans: Mapping[Tuple[int, str], int],
        state_out: Optional[Mapping[int, int]] = None,
        edge_out: Optional[Mapping[Tuple[int, str], int]] = None,
        init_mealy_out: int = 0,
        true_minimal_states: int,
        is_mealy: bool = False,
        out_labels: Optional[Sequence[str]] = None,
        max_queries: Optional[int] = None,
    ) -> None:
        if (state_out is None) == (edge_out is None):
            raise ValueError("Provide exactly one of state_out (Moore) or edge_out (Mealy)")
        self.__task_name = task_name
        self.__alphabet: Tuple[str, ...] = tuple(alphabet)
        self.__init_state = int(init_state)
        self.__trans: Dict[Tuple[int, str], int] = dict(trans)
        self.__state_out: Optional[Dict[int, int]] = None if state_out is None else dict(state_out)
        self.__edge_out: Optional[Dict[Tuple[int, str], int]] = None if edge_out is None else dict(edge_out)
        self.__init_mealy_out = int(init_mealy_out)
        self.__true_minimal_states = int(true_minimal_states)
        self.__is_mealy = bool(is_mealy)
        self.__out_labels = None if out_labels is None else tuple(out_labels)
        self.__max_queries = max_queries
        self.__queries_used = 0
        self.__symbols_queried = 0

    @property
    def task_name(self) -> str:
        return self.__task_name

    @property
    def alphabet(self) -> Tuple[str, ...]:
        return self.__alphabet

    @property
    def max_queries(self) -> Optional[int]:
        return self.__max_queries

    @property
    def queries_used(self) -> int:
        return self.__queries_used

    @property
    def symbols_queried(self) -> int:
        return self.__symbols_queried

    def __eval_true_trace(self, word: Tuple[str, ...]) -> int:
        cur = self.__init_state
        if self.__state_out is not None:
            for sym in word:
                if sym not in self.__alphabet:
                    raise ValueError(f"Invalid symbol {sym!r} not in alphabet {self.__alphabet}")
                cur = self.__trans[(cur, sym)]
            return self.__state_out[cur]
        assert self.__edge_out is not None
        out_val = self.__init_mealy_out
        for sym in word:
            if sym not in self.__alphabet:
                raise ValueError(f"Invalid symbol {sym!r} not in alphabet {self.__alphabet}")
            out_val = self.__edge_out[(cur, sym)]
            cur = self.__trans[(cur, sym)]
        return out_val

    def query_trace(
        self,
        word: Sequence[str],
        *,
        ledger: Optional[ResourceLedger] = None,
    ) -> int:
        """ONLY public interaction method: resets internally, executes `word`, returns integer output."""
        if self.__max_queries is not None and self.__queries_used >= self.__max_queries:
            raise ProbeBudgetExceeded(
                f"Query budget exhausted on {self.__task_name}: {self.__queries_used}/{self.__max_queries}"
            )
        w = tuple(word)
        self.__queries_used += 1
        self.__symbols_queried += len(w)
        if ledger is not None:
            ledger.external_calls += 1
            ledger.feedback_scalars += 1
            ledger.feedback_bits += 8
            ledger.feedback_traffic_bits += 8
        return self.__eval_true_trace(w)

    def __reachable_states(self) -> Tuple[int, ...]:
        seen: set[int] = {self.__init_state}
        queue: List[int] = [self.__init_state]
        idx = 0
        while idx < len(queue):
            s = queue[idx]
            idx += 1
            for sym in self.__alphabet:
                ns = self.__trans[(s, sym)]
                if ns not in seen:
                    seen.add(ns)
                    queue.append(ns)
        return tuple(sorted(seen))

    def __generate_balanced_words(
        self,
        *,
        length: int,
        count: int,
        seed: int,
    ) -> Tuple[Tuple[str, ...], ...]:
        """Pure-int backward-DP class-balanced word sampler (with near-miss negatives for binary tasks)."""
        if length <= 0 or count <= 0:
            return ()
        alpha = self.__alphabet
        m = len(alpha)
        states = self.__reachable_states()
        if self.__state_out is not None:
            all_classes = sorted({self.__state_out[s] for s in states})
        else:
            assert self.__edge_out is not None
            all_classes = sorted({self.__edge_out[(s, sym)] for s in states for sym in alpha})

        # Backward DP reachability table `can_reach[y][rem][s]`
        can_reach: Dict[int, List[Dict[int, bool]]] = {}
        for y in all_classes:
            if self.__state_out is not None:
                dp0 = {s: (self.__state_out[s] == y) for s in states}
                layers: List[Dict[int, bool]] = [dp0]
                for _step in range(1, length + 1):
                    prev = layers[-1]
                    layers.append({s: any(prev[self.__trans[(s, a)]] for a in alpha) for s in states})
            else:
                assert self.__edge_out is not None
                dp0 = {s: False for s in states}
                dp1 = {s: any(self.__edge_out[(s, a)] == y for a in alpha) for s in states}
                layers = [dp0, dp1]
                for _step in range(2, length + 1):
                    prev = layers[-1]
                    layers.append({s: any(prev[self.__trans[(s, a)]] for a in alpha) for s in states})
            can_reach[y] = layers

        reachable_classes = [y for y in all_classes if can_reach[y][length][self.__init_state]]
        if not reachable_classes:
            reachable_classes = all_classes[:1]

        rng = seed & ((1 << 64) - 1)

        def sample_for_class(target_y: int) -> Tuple[str, ...]:
            nonlocal rng
            layers = can_reach[target_y]
            s = self.__init_state
            w: List[str] = []
            for rem in range(length, 0, -1):
                if rem == 1 and self.__edge_out is not None:
                    valid = [a for a in alpha if self.__edge_out[(s, a)] == target_y]
                else:
                    nxt_layer = layers[rem - 1]
                    valid = [a for a in alpha if nxt_layer[self.__trans[(s, a)]]]
                if not valid:
                    valid = list(alpha)
                rng = _pure_int_lcg_next(rng)
                sym = valid[(rng >> 16) % len(valid)]
                w.append(sym)
                s = self.__trans[(s, sym)]
            return tuple(w)

        k_cls = len(reachable_classes)
        base_quota = count // k_cls
        rem_quota = count % k_cls
        quotas: Dict[int, int] = {
            y: base_quota + (1 if idx < rem_quota else 0) for idx, y in enumerate(reachable_classes)
        }

        sampled_by_cls: Dict[int, List[Tuple[str, ...]]] = {y: [] for y in reachable_classes}
        for y in reachable_classes:
            for _ in range(quotas[y]):
                sampled_by_cls[y].append(sample_for_class(y))

        # Inject up to 2 adversarial near-miss negatives (1-symbol flip of a positive word) for binary tasks
        if sorted(reachable_classes) == [0, 1] and sampled_by_cls.get(1) and len(sampled_by_cls[0]) >= 2:
            near_misses: List[Tuple[str, ...]] = []
            pos_pool = sampled_by_cls[1]
            candidate_positions = [length - 1, length // 2, max(0, length - 3), 0]
            for pos_w in pos_pool:
                if len(near_misses) >= 2:
                    break
                for idx_pos in candidate_positions:
                    for alt_sym in alpha:
                        if alt_sym == pos_w[idx_pos]:
                            continue
                        mut_list = list(pos_w)
                        mut_list[idx_pos] = alt_sym
                        mut_w = tuple(mut_list)
                        if self.__eval_true_trace(mut_w) == 0 and mut_w not in near_misses:
                            near_misses.append(mut_w)
                            break
                    if len(near_misses) >= 2:
                        break
            for nm_idx, nm_w in enumerate(near_misses):
                sampled_by_cls[0][nm_idx] = nm_w

        # Interleave across classes deterministically so order is balanced too
        words_out: List[Tuple[str, ...]] = []
        max_len_cls = max(len(v) for v in sampled_by_cls.values())
        for i in range(max_len_cls):
            for y in reachable_classes:
                if i < len(sampled_by_cls[y]):
                    words_out.append(sampled_by_cls[y][i])
        return tuple(words_out[:count])

    def referee_evaluate(
        self,
        gp: GraphProgram,
        *,
        eval_seed: int = 99991,
        read_field: str = "out",
        receiver_id: str = "OUT",
        output_transform: Optional[Callable[[int], int]] = None,
    ) -> Dict[str, Any]:
        """Independent read-only referee verifying BOTH final output AND full prefix trajectories."""
        short_suite = generate_lcg_word_suite(
            self.__alphabet, seed=eval_seed, short_count=200, short_max_len=20, len100_count=0, len500_count=0
        )
        words_100 = self.__generate_balanced_words(length=100, count=100, seed=eval_seed ^ 0x100100)
        words_500 = self.__generate_balanced_words(length=500, count=50, seed=eval_seed ^ 0x500500)
        suite: Dict[str, Tuple[Tuple[str, ...], ...]] = {
            "L_le_20": short_suite["L_le_20"],
            "L_100_balanced": words_100,
            "L_500_balanced": words_500,
        }
        init_snap = make_initial_snapshot(gp)
        summary: Dict[str, Dict[str, Any]] = {}

        def eval_word_prefixes_on_gp(w: Tuple[str, ...]) -> Tuple[int, ...]:
            snap = init_snap
            preds: List[int] = []
            for sym in w:
                res = step_graph(gp, snap, ExternalFrame(actions={"*": sym}))
                rmap = {r.receiver_id: r.slot_dict() for r in res.receiver_observations}
                preds.append(int(rmap[receiver_id][read_field]))
                snap = res.snapshot_next
            res_r = step_graph(gp, snap, ExternalFrame(actions={"*": "READ"}))
            rmap_r = {r.receiver_id: r.slot_dict() for r in res_r.receiver_observations}
            preds.append(int(rmap_r[receiver_id][read_field]))
            return tuple(preds)

        def eval_true_prefixes(w: Tuple[str, ...]) -> Tuple[int, ...]:
            cur = self.__init_state
            if self.__state_out is not None:
                vals = [self.__state_out[cur]]
                for sym in w:
                    cur = self.__trans[(cur, sym)]
                    vals.append(self.__state_out[cur])
            else:
                assert self.__edge_out is not None
                vals = [self.__init_mealy_out]
                for sym in w:
                    out_v = self.__edge_out[(cur, sym)]
                    cur = self.__trans[(cur, sym)]
                    vals.append(out_v)
            if output_transform is not None:
                return tuple(output_transform(v) for v in vals)
            return tuple(vals)

        for bucket_name, words in suite.items():
            correct = 0
            total = len(words)
            prefix_correct = 0
            prefix_total = 0
            class_counts: Dict[str, int] = {}
            for w in words:
                true_seq = eval_true_prefixes(w)
                pred_seq = eval_word_prefixes_on_gp(w)
                true_final = true_seq[-1]
                class_counts[str(true_final)] = class_counts.get(str(true_final), 0) + 1
                if pred_seq[-1] == true_final:
                    correct += 1
                for pv, tv in zip(pred_seq, true_seq):
                    prefix_total += 1
                    if pv == tv:
                        prefix_correct += 1
            summary[bucket_name] = {
                "class_counts": dict(sorted(class_counts.items())),
                "correct": correct,
                "exact_match": 1 if correct == total else 0,
                "prefix_correct": prefix_correct,
                "prefix_exact_match": 1 if prefix_correct == prefix_total else 0,
                "prefix_total": prefix_total,
                "total": total,
            }

        return {
            "eval_seed": eval_seed,
            "is_mealy": 1 if self.__is_mealy else 0,
            "queries_used": self.__queries_used,
            "splits": summary,
            "symbols_queried": self.__symbols_queried,
            "task_name": self.__task_name,
            "true_minimal_states": self.__true_minimal_states,
        }

    def referee_evaluate_callable(
        self,
        predict_fn: Callable[[Tuple[str, ...]], int],
        *,
        eval_seed: int = 99991,
    ) -> Dict[str, Any]:
        """Independent read-only referee evaluating any black-box predictor on balanced splits & full prefixes."""
        short_suite = generate_lcg_word_suite(
            self.__alphabet, seed=eval_seed, short_count=200, short_max_len=20, len100_count=0, len500_count=0
        )
        words_100 = self.__generate_balanced_words(length=100, count=100, seed=eval_seed ^ 0x100100)
        words_500 = self.__generate_balanced_words(length=500, count=50, seed=eval_seed ^ 0x500500)
        suite: Dict[str, Tuple[Tuple[str, ...], ...]] = {
            "L_le_20": short_suite["L_le_20"],
            "L_100_balanced": words_100,
            "L_500_balanced": words_500,
        }
        summary: Dict[str, Dict[str, Any]] = {}
        for bucket_name, words in suite.items():
            correct = 0
            total = len(words)
            prefix_correct = 0
            prefix_total = 0
            class_counts: Dict[str, int] = {}
            for w in words:
                cur = self.__init_state
                if self.__state_out is not None:
                    true_seq = [self.__state_out[cur]]
                    for sym in w:
                        cur = self.__trans[(cur, sym)]
                        true_seq.append(self.__state_out[cur])
                else:
                    assert self.__edge_out is not None
                    true_seq = [self.__init_mealy_out]
                    for sym in w:
                        out_v = self.__edge_out[(cur, sym)]
                        cur = self.__trans[(cur, sym)]
                        true_seq.append(out_v)
                true_final = true_seq[-1]
                class_counts[str(true_final)] = class_counts.get(str(true_final), 0) + 1
                pred_final = predict_fn(w)
                if pred_final == true_final:
                    correct += 1
                for k in range(len(w) + 1):
                    prefix_total += 1
                    pk = pred_final if k == len(w) else predict_fn(w[:k])
                    if pk == true_seq[k]:
                        prefix_correct += 1
            summary[bucket_name] = {
                "class_counts": dict(sorted(class_counts.items())),
                "correct": correct,
                "exact_match": 1 if correct == total else 0,
                "prefix_correct": prefix_correct,
                "prefix_exact_match": 1 if prefix_correct == prefix_total else 0,
                "prefix_total": prefix_total,
                "total": total,
            }
        return {"eval_seed": eval_seed, "splits": summary, "task_name": self.__task_name}


# ---------------------------------------------------------------------------
# Concrete External Benchmark Builders (Zero Learner Visibility)
# ---------------------------------------------------------------------------

def _oracle_from_spec(
    *,
    task_name: str,
    alphabet: Sequence[str],
    num_states: int,
    init_state: int,
    step_fn: Callable[[int, str], int],
    out_fn: Callable[[int], int],
    true_minimal_states: Optional[int] = None,
    max_queries: Optional[int] = None,
) -> BlackBoxSequenceOracle:
    trans = {(s, a): step_fn(s, a) for s in range(num_states) for a in alphabet}
    sout = {s: out_fn(s) for s in range(num_states)}
    return BlackBoxSequenceOracle(
        task_name=task_name,
        alphabet=alphabet,
        init_state=init_state,
        trans=trans,
        state_out=sout,
        true_minimal_states=num_states if true_minimal_states is None else true_minimal_states,
        is_mealy=False,
        max_queries=max_queries,
    )


def make_tomita_oracle(tomita_id: int, *, max_queries: Optional[int] = None) -> BlackBoxSequenceOracle:
    """Standard Tomita 1-7 regular grammar finite-state machines."""
    alpha = ("0", "1")
    if tomita_id == 1:
        # 1*: no 0s
        return _oracle_from_spec(
            task_name="Tomita_1",
            alphabet=alpha,
            num_states=2,
            init_state=0,
            step_fn=lambda s, a: 1 if (s == 1 or a == "0") else 0,
            out_fn=lambda s: 1 if s == 0 else 0,
            max_queries=max_queries,
        )
    if tomita_id == 2:
        # (10)*
        def t2(s: int, a: str) -> int:
            if s == 0:
                return 1 if a == "1" else 2
            if s == 1:
                return 0 if a == "0" else 2
            return 2

        return _oracle_from_spec(
            task_name="Tomita_2",
            alphabet=alpha,
            num_states=3,
            init_state=0,
            step_fn=t2,
            out_fn=lambda s: 1 if s == 0 else 0,
            max_queries=max_queries,
        )
    if tomita_id == 3:
        # Complement of "an odd number of 1s followed by an odd number of 0s": 5 states
        def t3(s: int, a: str) -> int:
            if s == 0:  # even/no pending 1s
                return 1 if a == "1" else 0
            if s == 1:  # odd trailing 1s
                return 0 if a == "1" else 2
            if s == 2:  # odd 1s followed by odd 0s (reject if ends or sees 1!)
                return 4 if a == "1" else 3
            if s == 3:  # odd 1s followed by even >=2 0s
                return 1 if a == "1" else 2
            return 4

        return _oracle_from_spec(
            task_name="Tomita_3",
            alphabet=alpha,
            num_states=5,
            init_state=0,
            step_fn=t3,
            out_fn=lambda s: 1 if s in (0, 1, 3) else 0,
            max_queries=max_queries,
        )
    if tomita_id == 4:
        # No "000" substring: 4 states
        return _oracle_from_spec(
            task_name="Tomita_4",
            alphabet=alpha,
            num_states=4,
            init_state=0,
            step_fn=lambda s, a: 3 if s == 3 else ((s + 1) if a == "0" else 0),
            out_fn=lambda s: 1 if s < 3 else 0,
            max_queries=max_queries,
        )
    if tomita_id == 5:
        # Even 0s and even 1s (2x2 independent product!): 4 states
        def t5(s: int, a: str) -> int:
            p0, p1 = s // 2, s % 2
            if a == "0":
                return 2 * (p0 ^ 1) + p1
            return 2 * p0 + (p1 ^ 1)

        return _oracle_from_spec(
            task_name="Tomita_5",
            alphabet=alpha,
            num_states=4,
            init_state=0,
            step_fn=t5,
            out_fn=lambda s: 1 if s == 0 else 0,
            max_queries=max_queries,
        )
    if tomita_id == 6:
        # (#0 - #1) mod 3 == 0: 3 states
        return _oracle_from_spec(
            task_name="Tomita_6",
            alphabet=alpha,
            num_states=3,
            init_state=0,
            step_fn=lambda s, a: (s + (1 if a == "0" else 2)) % 3,
            out_fn=lambda s: 1 if s == 0 else 0,
            max_queries=max_queries,
        )
    if tomita_id == 7:
        # 0* 1* 0* 1*: 5 states
        def t7(s: int, a: str) -> int:
            if s == 0:
                return 0 if a == "0" else 1
            if s == 1:
                return 2 if a == "0" else 1
            if s == 2:
                return 2 if a == "0" else 3
            if s == 3:
                return 4 if a == "0" else 3
            return 4

        return _oracle_from_spec(
            task_name="Tomita_7",
            alphabet=alpha,
            num_states=5,
            init_state=0,
            step_fn=t7,
            out_fn=lambda s: 1 if s < 4 else 0,
            max_queries=max_queries,
        )
    raise ValueError(f"Unknown Tomita ID: {tomita_id}")


def make_chomsky_regular_oracles(*, max_queries: Optional[int] = None) -> List[BlackBoxSequenceOracle]:
    """DeepMind Chomsky Hierarchy Regular tasks: ParityCheck, EvenPairs, CycleNavigation, ModArith5_Affine."""
    # 1. ParityCheck (2 states)
    parity = _oracle_from_spec(
        task_name="Chomsky_ParityCheck",
        alphabet=("0", "1"),
        num_states=2,
        init_state=0,
        step_fn=lambda s, a: (s ^ 1) if a == "1" else s,
        out_fn=lambda s: s,
        max_queries=max_queries,
    )
    # 2. EvenPairs (even number of 01/10 switches <-> empty/len1 or w[0]==w[-1]): 5 states
    def t_ep(s: int, a: str) -> int:
        if s == 0:
            return 1 if a == "0" else 3
        if s in (1, 2):
            return 1 if a == "0" else 2
        return 3 if a == "1" else 4

    even_pairs = _oracle_from_spec(
        task_name="Chomsky_EvenPairs",
        alphabet=("0", "1"),
        num_states=5,
        init_state=0,
        step_fn=t_ep,
        out_fn=lambda s: 1 if s in (0, 1, 3) else 0,
        max_queries=max_queries,
    )
    # 3. CycleNavigation (Z_5 with L=-1, S=0, R=+1): 5 states
    cycle_nav = _oracle_from_spec(
        task_name="Chomsky_CycleNavigation5",
        alphabet=("L", "S", "R"),
        num_states=5,
        init_state=0,
        step_fn=lambda s, a: (s - 1) % 5 if a == "L" else ((s + 1) % 5 if a == "R" else s),
        out_fn=lambda s: s,
        max_queries=max_queries,
    )
    # 4. ModArith5_Affine (Z_5 with +1, *2, -1): 5 states
    mod5_affine = _oracle_from_spec(
        task_name="Chomsky_ModArith5_Affine",
        alphabet=("+1", "*2", "-1"),
        num_states=5,
        init_state=0,
        step_fn=lambda s, a: (s + 1) % 5 if a == "+1" else ((2 * s) % 5 if a == "*2" else (s - 1) % 5),
        out_fn=lambda s: s,
        max_queries=max_queries,
    )
    return [parity, even_pairs, cycle_nav, mod5_affine]


def make_dot_protocol_oracle(protocol_name: str, *, max_queries: Optional[int] = None) -> BlackBoxSequenceOracle:
    """Loads a local LearnLib-format `.dot` protocol fixture (NOT downloaded from third-party Automata Wiki)."""
    path = DOT_DIR / f"{protocol_name}.dot"
    parsed = parse_dot_mealy(path.read_text(encoding="utf-8"), name=protocol_name)
    st_to_idx = {st: idx for idx, st in enumerate(parsed.states)}
    out_to_idx = {out_s: idx for idx, out_s in enumerate(parsed.output_vocab)}
    trans = {
        (st_to_idx[src], sym): st_to_idx[dst]
        for (src, sym), (dst, _out_s) in parsed.transitions.items()
    }
    edge_out = {
        (st_to_idx[src], sym): out_to_idx[out_s]
        for (src, sym), (_dst, out_s) in parsed.transitions.items()
    }
    return BlackBoxSequenceOracle(
        task_name=f"DOT_{protocol_name}",
        alphabet=parsed.alphabet,
        init_state=st_to_idx[parsed.init_state],
        trans=trans,
        edge_out=edge_out,
        init_mealy_out=out_to_idx["INIT"],
        true_minimal_states=len(parsed.states),
        is_mealy=True,
        out_labels=parsed.output_vocab,
        max_queries=max_queries,
    )


def make_deeplock6_oracle(*, max_queries: Optional[int] = None) -> BlackBoxSequenceOracle:
    """Anti-cheat negative control: 6-state machine accepting strings containing '11111' (depth >= 5)."""
    return _oracle_from_spec(
        task_name="DeepLock_6_Control",
        alphabet=("0", "1"),
        num_states=6,
        init_state=0,
        step_fn=lambda s, a: 5 if s == 5 else ((s + 1) if a == "1" else 0),
        out_fn=lambda s: 1 if s == 5 else 0,
        max_queries=max_queries,
    )


class BlackBoxMultiChannelOracle:
    """Strictly encapsulated multi-channel Moore sequence oracle with ZERO encoding/factor hints."""

    def __init__(
        self,
        *,
        task_name: str,
        alphabet: Sequence[str],
        channel_names: Sequence[str],
        init_state: int,
        trans: Mapping[Tuple[int, str], int],
        state_channels: Mapping[int, Tuple[int, ...]],
        true_minimal_states: int,
        max_queries: Optional[int] = None,
    ) -> None:
        self.__task_name = task_name
        self.__alphabet: Tuple[str, ...] = tuple(alphabet)
        self.__channel_names: Tuple[str, ...] = tuple(channel_names)
        self.__init_state = int(init_state)
        self.__trans: Dict[Tuple[int, str], int] = dict(trans)
        self.__state_channels: Dict[int, Tuple[int, ...]] = {
            int(k): tuple(require_exact_int(x, "channel_val") for x in v)
            for k, v in state_channels.items()
        }
        self.__true_minimal_states = int(true_minimal_states)
        self.__max_queries = max_queries
        self.__queries_used = 0
        self.__symbols_queried = 0

    @property
    def task_name(self) -> str:
        return self.__task_name

    @property
    def alphabet(self) -> Tuple[str, ...]:
        return self.__alphabet

    @property
    def channel_names(self) -> Tuple[str, ...]:
        return self.__channel_names

    @property
    def max_queries(self) -> Optional[int]:
        return self.__max_queries

    @property
    def queries_used(self) -> int:
        return self.__queries_used

    @property
    def symbols_queried(self) -> int:
        return self.__symbols_queried

    def __eval_true_channels(self, word: Tuple[str, ...]) -> Tuple[int, ...]:
        cur = self.__init_state
        for sym in word:
            if sym not in self.__alphabet:
                raise ValueError(f"Invalid symbol {sym!r} not in alphabet {self.__alphabet}")
            cur = self.__trans[(cur, sym)]
        return self.__state_channels[cur]

    def query_trace_channels(
        self,
        word: Sequence[str],
        *,
        ledger: Optional[ResourceLedger] = None,
    ) -> Tuple[int, ...]:
        """ONLY public query method: resets internally, runs `word`, returns integer tuple of channel outputs."""
        if self.__max_queries is not None and self.__queries_used >= self.__max_queries:
            raise ProbeBudgetExceeded(
                f"Query budget exhausted on {self.__task_name}: {self.__queries_used}/{self.__max_queries}"
            )
        w = tuple(word)
        self.__queries_used += 1
        self.__symbols_queried += len(w)
        if ledger is not None:
            ledger.external_calls += 1
            ledger.feedback_scalars += len(self.__channel_names)
            ledger.feedback_bits += 8 * len(self.__channel_names)
            ledger.feedback_traffic_bits += 8 * len(self.__channel_names)
        return self.__eval_true_channels(w)

    def __generate_balanced_words(
        self,
        *,
        length: int,
        count: int,
        seed: int,
    ) -> Tuple[Tuple[str, ...], ...]:
        alpha = self.__alphabet
        seen_st: set[int] = {self.__init_state}
        q_st: List[int] = [self.__init_state]
        idx = 0
        while idx < len(q_st):
            s = q_st[idx]
            idx += 1
            for sym in alpha:
                ns = self.__trans[(s, sym)]
                if ns not in seen_st:
                    seen_st.add(ns)
                    q_st.append(ns)
        states = tuple(sorted(seen_st))
        all_classes = sorted({self.__state_channels[s] for s in states})
        can_reach: Dict[Tuple[int, ...], List[Dict[int, bool]]] = {}
        for y in all_classes:
            layers: List[Dict[int, bool]] = [{s: (self.__state_channels[s] == y) for s in states}]
            for _step in range(1, length + 1):
                prev = layers[-1]
                layers.append({s: any(prev[self.__trans[(s, a)]] for a in alpha) for s in states})
            can_reach[y] = layers
        reachable = [y for y in all_classes if can_reach[y][length][self.__init_state]]
        if not reachable:
            reachable = all_classes[:1]
        rng = seed & ((1 << 64) - 1)
        out_words: List[Tuple[str, ...]] = []
        for idx_i in range(count):
            y = reachable[idx_i % len(reachable)]
            layers = can_reach[y]
            s = self.__init_state
            w: List[str] = []
            for rem in range(length, 0, -1):
                nxt_layer = layers[rem - 1]
                valid = [a for a in alpha if nxt_layer[self.__trans[(s, a)]]] or list(alpha)
                rng = _pure_int_lcg_next(rng)
                sym = valid[(rng >> 16) % len(valid)]
                w.append(sym)
                s = self.__trans[(s, sym)]
            out_words.append(tuple(w))
        return tuple(out_words)

    def referee_evaluate_channels(
        self,
        gp: GraphProgram,
        *,
        eval_seed: int = 99991,
        receiver_id: str = "OUT",
    ) -> Dict[str, Any]:
        """Independent read-only multi-channel DP-balanced full-prefix verifier."""
        short_suite = generate_lcg_word_suite(
            self.__alphabet, seed=eval_seed, short_count=200, short_max_len=20, len100_count=0, len500_count=0
        )
        suite: Dict[str, Tuple[Tuple[str, ...], ...]] = {
            "L_le_20": short_suite["L_le_20"],
            "L_100_balanced": self.__generate_balanced_words(length=100, count=100, seed=eval_seed ^ 0x100100),
            "L_500_balanced": self.__generate_balanced_words(length=500, count=50, seed=eval_seed ^ 0x500500),
        }
        init_snap = make_initial_snapshot(gp)
        joint_summary: Dict[str, Dict[str, Any]] = {}
        channel_summaries: Dict[str, Dict[str, Dict[str, Any]]] = {c: {} for c in self.__channel_names}

        def eval_prefixes_gp(w: Tuple[str, ...]) -> Tuple[Tuple[int, ...], ...]:
            snap = init_snap
            preds: List[Tuple[int, ...]] = []
            for sym in w:
                res = step_graph(gp, snap, ExternalFrame(actions={"*": sym}))
                slots = {r.receiver_id: r.slot_dict() for r in res.receiver_observations}[receiver_id]
                preds.append(tuple(int(slots[c]) for c in self.__channel_names))
                snap = res.snapshot_next
            res_r = step_graph(gp, snap, ExternalFrame(actions={"*": "READ"}))
            slots_r = {r.receiver_id: r.slot_dict() for r in res_r.receiver_observations}[receiver_id]
            preds.append(tuple(int(slots_r[c]) for c in self.__channel_names))
            return tuple(preds)

        def eval_prefixes_true(w: Tuple[str, ...]) -> Tuple[Tuple[int, ...], ...]:
            cur = self.__init_state
            seq = [self.__state_channels[cur]]
            for sym in w:
                cur = self.__trans[(cur, sym)]
                seq.append(self.__state_channels[cur])
            return tuple(seq)

        for bucket_name, words in suite.items():
            total = len(words)
            j_correct = 0
            j_pref_correct = 0
            j_pref_total = 0
            ch_correct = [0 for _ in self.__channel_names]
            ch_pref_correct = [0 for _ in self.__channel_names]
            ch_class_counts: List[Dict[str, int]] = [{} for _ in self.__channel_names]

            for w in words:
                true_seq = eval_prefixes_true(w)
                pred_seq = eval_prefixes_gp(w)
                if pred_seq[-1] == true_seq[-1]:
                    j_correct += 1
                for ci, cname in enumerate(self.__channel_names):
                    tv_f = true_seq[-1][ci]
                    ch_class_counts[ci][str(tv_f)] = ch_class_counts[ci].get(str(tv_f), 0) + 1
                    if pred_seq[-1][ci] == tv_f:
                        ch_correct[ci] += 1
                for pvec, tvec in zip(pred_seq, true_seq):
                    j_pref_total += 1
                    if pvec == tvec:
                        j_pref_correct += 1
                    for ci in range(len(self.__channel_names)):
                        if pvec[ci] == tvec[ci]:
                            ch_pref_correct[ci] += 1

            joint_summary[bucket_name] = {
                "correct": j_correct,
                "exact_match": 1 if j_correct == total else 0,
                "prefix_correct": j_pref_correct,
                "prefix_exact_match": 1 if j_pref_correct == j_pref_total else 0,
                "prefix_total": j_pref_total,
                "total": total,
            }
            for ci, cname in enumerate(self.__channel_names):
                channel_summaries[cname][bucket_name] = {
                    "class_counts": dict(sorted(ch_class_counts[ci].items())),
                    "correct": ch_correct[ci],
                    "exact_match": 1 if ch_correct[ci] == total else 0,
                    "prefix_correct": ch_pref_correct[ci],
                    "prefix_exact_match": 1 if ch_pref_correct[ci] == j_pref_total else 0,
                    "prefix_total": j_pref_total,
                    "total": total,
                }

        return {
            "channel_names": list(self.__channel_names),
            "channels": channel_summaries,
            "eval_seed": eval_seed,
            "queries_used": self.__queries_used,
            "splits": joint_summary,
            "symbols_queried": self.__symbols_queried,
            "task_name": self.__task_name,
            "true_minimal_states": self.__true_minimal_states,
        }


class LiveDriftWorld:
    """Stateful online environment oracle tracking true live trace across pre-drift & post-drift phases."""

    def __init__(
        self,
        phase1_oracle: BlackBoxMultiChannelOracle,
        phase2_oracle: BlackBoxMultiChannelOracle,
        *,
        receiver_id: str = "OUT",
    ) -> None:
        self.__phase1 = phase1_oracle
        self.__phase2 = phase2_oracle
        self.__receiver_id = receiver_id
        self.__live_trace: List[str] = []
        self.__drifted = False

    def trigger_drift(self) -> None:
        """Switches the live environment dynamics from Phase 1 to Phase 2 at current trace state."""
        self.__drifted = True

    def delivery_oracle(
        self,
        _tick_idx: int,
        frame: ExternalFrame,
        rec_slots: Dict[str, Dict[str, Any]],
    ) -> Tuple[bool, int]:
        """Checks pre-step emissions of ALL channels against active world at `live_trace`, then steps world."""
        active = self.__phase2 if self.__drifted else self.__phase1
        exp = active._BlackBoxMultiChannelOracle__eval_true_channels(tuple(self.__live_trace))
        slots = rec_slots.get(self.__receiver_id, {})
        ok = all(slots.get(cname) == exp[idx] for idx, cname in enumerate(active.channel_names))
        act = frame.actions.get("*", next(iter(frame.actions.values()), "READ"))
        if act != "READ":
            self.__live_trace.append(act)
        return ok, int(exp[1] if len(exp) > 1 else exp[0])

    def probe_current_channel(
        self,
        channel_idx: int = 1,
        *,
        ledger: Optional[ResourceLedger] = None,
    ) -> Tuple[int, int, int]:
        """Billed probe reading current world state via public `query_trace_channels` (authenticated)."""
        active = self.__phase2 if self.__drifted else self.__phase1
        ch = active.query_trace_channels(tuple(self.__live_trace), ledger=ledger)
        return int(ch[channel_idx]), 1, 8


def make_parity_mod3_drift_oracles(
    *, max_queries: Optional[int] = None
) -> Tuple[BlackBoxMultiChannelOracle, BlackBoxMultiChannelOracle]:
    """Builds Phase 1 (`Parity x Mod3` independent) & Phase 2 (`Parity` untouched, `Mod3` coupled to `Parity`)."""
    alpha = ("0", "1")

    def p1_step(s: int, a: str) -> int:
        v, w = s // 3, s % 3
        nv = (v ^ 1) if a == "1" else v
        nw = (w + 1) % 3 if a == "0" else w
        return 3 * nv + nw

    def p2_step(s: int, a: str) -> int:
        v, w = s // 3, s % 3
        nv = (v ^ 1) if a == "1" else v  # F 100% UNCHANGED!
        if a == "0":
            nw = (w + 1) % 3
        else:
            # Coupled drift on G: depends on parity v (cls 0: +2 mod 3, cls 1: +1 mod 3)!
            nw = (w + (1 if v == 1 else 2)) % 3
        return 3 * nv + nw

    t1 = {(s, a): p1_step(s, a) for s in range(6) for a in alpha}
    t2 = {(s, a): p2_step(s, a) for s in range(6) for a in alpha}
    chans = {s: (s // 3, s) for s in range(6)}

    o1 = BlackBoxMultiChannelOracle(
        task_name="Drift_ParityMod3_Phase1",
        alphabet=alpha,
        channel_names=("old_out", "joint_out"),
        init_state=0,
        trans=t1,
        state_channels=chans,
        true_minimal_states=6,
        max_queries=max_queries,
    )
    o2 = BlackBoxMultiChannelOracle(
        task_name="Drift_ParityMod3_Phase2",
        alphabet=alpha,
        channel_names=("old_out", "joint_out"),
        init_state=0,
        trans=t2,
        state_channels=chans,
        true_minimal_states=6,
        max_queries=max_queries,
    )
    return o1, o2
