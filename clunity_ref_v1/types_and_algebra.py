"""CLUnity Reference Implementation v1 — Core Types, Exact Integer Algebra, and Canonical JSON Codec.

Strictly obeys the CLUnity Node & Network Engineering Specification (Sections 1, 2, 7, 8):
- Arbitrary-precision non-negative integer bipolar pairs `Bipolar(pos, neg)` (zerosumfree N[C_2]).
- Strict rejection of `float`, `bool`, `complex`, NaN, and non-serializable callables.
- Five single-source-of-truth data structures:
  1. NodeProgram (versioned, shareable, pure-data, zero provenance)
  2. LiveSnapshot (cur_bucket per physical node, 1-tick delayed edge buffers with explicit ABSENT)
  3. Binding (<= 1 active binding per sender, multi-field -> target_slot mapping, delay in {0, 1})
  4. StructuralProvenance (detached! deletable without affecting runtime execution)
  5. PracticeRecord & EnvironmentOracle (authenticated, version/tick/seq-bound, single-use)
- Deterministic UTF-8 canonical integer JSON serialization and semantic SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# Strict Integer Hygiene & Sentinel
# ---------------------------------------------------------------------------

def require_exact_int(val: Any, name: str = "value") -> int:
    """Accepts ONLY Python `int` (strictly rejecting `bool`, `float`, `complex`, etc.)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an exact int (not {type(val).__name__}): {val!r}")
    return val


def require_nonneg_int(val: Any, name: str = "value") -> int:
    iv = require_exact_int(val, name)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def assert_no_floats(obj: Any, path: str = "$") -> None:
    """Recursively asserts that a JSON-serializable structure contains zero floats/NaN."""
    if isinstance(obj, float):
        raise TypeError(f"Float forbidden at {path}: {obj!r}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_floats(k, f"{path}.<key:{k!r}>")
            assert_no_floats(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_floats(item, f"{path}[{idx}]")


class _AbsentType:
    """Explicit sentinel distinguishing an absent optional port/message from Bipolar(0, 0)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ABSENT"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _AbsentType)

    def __hash__(self) -> int:
        return hash("__CLUNITY_ABSENT__")


ABSENT = _AbsentType()
ABSENT_JSON_TAG = {"__clunity_absent__": True}


# ---------------------------------------------------------------------------
# Exact Bipolar Algebra over N[C_2] (Section 2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Bipolar:
    """Non-negative arbitrary-precision integer bipolar pair (pos, neg) in N[C_2]."""

    pos: int
    neg: int

    def __post_init__(self) -> None:
        require_nonneg_int(self.pos, "Bipolar.pos")
        require_nonneg_int(self.neg, "Bipolar.neg")

    def add(self, other: Bipolar) -> Bipolar:
        if not isinstance(other, Bipolar):
            raise TypeError(f"Expected Bipolar, got {type(other).__name__}")
        return Bipolar(self.pos + other.pos, self.neg + other.neg)

    def mul(self, other: Bipolar) -> Bipolar:
        """(a, b) ⊗ (p, n) = (a*p + b*n, a*n + b*p)."""
        if not isinstance(other, Bipolar):
            raise TypeError(f"Expected Bipolar, got {type(other).__name__}")
        return Bipolar(
            self.pos * other.pos + self.neg * other.neg,
            self.pos * other.neg + self.neg * other.pos,
        )

    @property
    def stress(self) -> int:
        """Internal stress τ = min(P, N), always read post-+."""
        return self.pos if self.pos <= self.neg else self.neg

    @property
    def net(self) -> int:
        return self.pos - self.neg

    @property
    def gross(self) -> int:
        return self.pos + self.neg

    def to_json(self) -> Dict[str, int]:
        return {"p": self.pos, "n": self.neg}

    @staticmethod
    def from_json(data: Mapping[str, Any]) -> Bipolar:
        return Bipolar(require_nonneg_int(data["p"], "p"), require_nonneg_int(data["n"], "n"))


BIPOLAR_ZERO = Bipolar(0, 0)
BIPOLAR_ONE = Bipolar(1, 0)


# ---------------------------------------------------------------------------
# Canonical JSON & SHA-256 Semantic Digest (Section 8)
# ---------------------------------------------------------------------------

def canonical_json_dumps(obj: Any) -> str:
    """Deterministic UTF-8 canonical JSON string with sorted keys and zero floats."""
    assert_no_floats(obj)
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


def encode_payload_val(val: Any) -> Any:
    if val is ABSENT:
        return dict(ABSENT_JSON_TAG)
    if isinstance(val, Bipolar):
        return {"__bipolar__": [val.pos, val.neg]}
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val
    if isinstance(val, (tuple, list)):
        return [encode_payload_val(v) for v in val]
    if isinstance(val, dict):
        return {str(k): encode_payload_val(v) for k, v in sorted(val.items())}
    raise TypeError(f"Unsupported payload value for canonical JSON: {val!r}")


def decode_payload_val(data: Any) -> Any:
    if isinstance(data, dict):
        if data == ABSENT_JSON_TAG:
            return ABSENT
        if "__bipolar__" in data and len(data) == 1:
            pair = data["__bipolar__"]
            return Bipolar(require_nonneg_int(pair[0], "p"), require_nonneg_int(pair[1], "n"))
        return {str(k): decode_payload_val(v) for k, v in data.items()}
    if isinstance(data, list):
        return tuple(decode_payload_val(v) for v in data)
    if isinstance(data, bool):
        raise TypeError("Boolean not allowed in pure-integer payload")
    if isinstance(data, int):
        return data
    if isinstance(data, str):
        return data
    raise TypeError(f"Unsupported JSON payload value: {data!r}")


# ---------------------------------------------------------------------------
# Declarative Ports, Projections, Input Condition Classifiers, Transitions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PortSpec:
    """Declares an input or output port's unit, meaning, domain, width, and absence semantics."""

    port_id: str
    kind: str  # "bipolar" | "scalar"
    unit: str = "unit"
    pos_meaning: str = "pos"
    neg_meaning: str = "neg"
    min_val: int = 0
    max_val: int = 10**12
    bit_width: int = 32
    optional: bool = False
    absent_behavior: str = "zero"  # "zero" | "error" | "keep_absent" | "default_bipolar"
    default_bipolar: Bipolar = BIPOLAR_ZERO
    stress_cap: Optional[int] = None  # Receiver-side max τ = min(P, N) after multi-source pole-wise sum
    max_pole_cap: Optional[int] = None  # Receiver-side max(P, N) cap if declared

    def __post_init__(self) -> None:
        if self.kind not in ("bipolar", "scalar"):
            raise ValueError(f"Invalid PortSpec.kind: {self.kind!r}")
        if self.absent_behavior not in ("zero", "error", "keep_absent", "default_bipolar"):
            raise ValueError(f"Invalid absent_behavior: {self.absent_behavior!r}")
        require_exact_int(self.min_val, "min_val")
        require_exact_int(self.max_val, "max_val")
        require_nonneg_int(self.bit_width, "bit_width")
        if self.stress_cap is not None:
            require_nonneg_int(self.stress_cap, "stress_cap")
        if self.max_pole_cap is not None:
            require_nonneg_int(self.max_pole_cap, "max_pole_cap")

    def to_json(self) -> Dict[str, Any]:
        return {
            "absent_behavior": self.absent_behavior,
            "bit_width": self.bit_width,
            "default_bipolar": self.default_bipolar.to_json(),
            "kind": self.kind,
            "max_pole_cap": self.max_pole_cap,
            "max_val": self.max_val,
            "min_val": self.min_val,
            "neg_meaning": self.neg_meaning,
            "optional": 1 if self.optional else 0,
            "port_id": self.port_id,
            "pos_meaning": self.pos_meaning,
            "stress_cap": self.stress_cap,
            "unit": self.unit,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> PortSpec:
        return PortSpec(
            port_id=str(d["port_id"]),
            kind=str(d["kind"]),
            unit=str(d["unit"]),
            pos_meaning=str(d["pos_meaning"]),
            neg_meaning=str(d["neg_meaning"]),
            min_val=require_exact_int(d["min_val"], "min_val"),
            max_val=require_exact_int(d["max_val"], "max_val"),
            bit_width=require_nonneg_int(d["bit_width"], "bit_width"),
            optional=require_exact_int(d["optional"], "optional") != 0,
            absent_behavior=str(d["absent_behavior"]),
            default_bipolar=Bipolar.from_json(d["default_bipolar"]),
            stress_cap=None if d["stress_cap"] is None else require_nonneg_int(d["stress_cap"], "stress_cap"),
            max_pole_cap=None if d["max_pole_cap"] is None else require_nonneg_int(d["max_pole_cap"], "max_pole_cap"),
        )


@dataclass(frozen=True)
class ProjectionRule:
    """Pure-data deterministic exit readout rule π_ν(z) (zero closures!)."""

    field_name: str
    op: str  # "bipolar" | "net" | "pos" | "neg" | "stress" | "relu_pos" | "abs_net" | "net_ge" | "floordiv_net" | "mod_net" | "linear_net" | "const_bipolar"
    param_a: int = 1
    param_b: int = 0
    result_kind: str = "scalar"  # "bipolar" | "scalar"
    bit_width: int = 32
    readout_cost: int = 1

    def __post_init__(self) -> None:
        valid_ops = (
            "bipolar",
            "net",
            "pos",
            "neg",
            "stress",
            "relu_pos",
            "abs_net",
            "net_ge",
            "floordiv_net",
            "mod_net",
            "linear_net",
            "const_bipolar",
        )
        if self.op not in valid_ops:
            raise ValueError(f"Invalid ProjectionRule.op: {self.op!r}")
        require_exact_int(self.param_a, "param_a")
        require_exact_int(self.param_b, "param_b")
        if self.op in ("floordiv_net", "mod_net") and self.param_a <= 0:
            raise ValueError(f"Divisor param_a must be > 0 for {self.op}, got {self.param_a}")
        if self.op == "const_bipolar":
            require_nonneg_int(self.param_a, "const_bipolar.pos")
            require_nonneg_int(self.param_b, "const_bipolar.neg")
        require_nonneg_int(self.bit_width, "bit_width")
        require_nonneg_int(self.readout_cost, "readout_cost")

    def evaluate(self, z: Bipolar) -> Union[Bipolar, int]:
        if self.op == "bipolar":
            return z
        if self.op == "net":
            return z.net
        if self.op == "pos":
            return z.pos
        if self.op == "neg":
            return z.neg
        if self.op == "stress":
            return z.stress
        if self.op == "relu_pos":
            return z.pos - z.stress
        if self.op == "abs_net":
            return z.pos + z.neg - 2 * z.stress
        if self.op == "net_ge":
            return 1 if z.net >= self.param_a else 0
        if self.op == "floordiv_net":
            return z.net // self.param_a
        if self.op == "mod_net":
            return z.net % self.param_a
        if self.op == "linear_net":
            return self.param_a * z.net + self.param_b
        if self.op == "const_bipolar":
            return Bipolar(self.param_a, self.param_b)
        raise ValueError(f"Unhandled ProjectionRule.op: {self.op!r}")

    def to_json(self) -> Dict[str, Any]:
        return {
            "bit_width": self.bit_width,
            "field_name": self.field_name,
            "op": self.op,
            "param_a": self.param_a,
            "param_b": self.param_b,
            "readout_cost": self.readout_cost,
            "result_kind": self.result_kind,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> ProjectionRule:
        return ProjectionRule(
            field_name=str(d["field_name"]),
            op=str(d["op"]),
            param_a=require_exact_int(d["param_a"], "param_a"),
            param_b=require_exact_int(d["param_b"], "param_b"),
            result_kind=str(d["result_kind"]),
            bit_width=require_nonneg_int(d["bit_width"], "bit_width"),
            readout_cost=require_nonneg_int(d["readout_cost"], "readout_cost"),
        )


@dataclass(frozen=True)
class InputCondSpec:
    """Declarative finite condition classifier mapping an input slot value to a small integer class ID.

    Encodes compiled `/~` condition classes directly in `NodeProgram` (e.g., `v mod 2`, explicit value map,
    presence/absence check, or bipolar stress threshold).
    """

    slot_id: str
    op: str  # "presence" | "net_mod" | "net_map" | "pos_mod" | "stress_ge" | "bipolar_eq_zero" | "exact_net" | "net_ge"
    param: int = 2
    value_map: Tuple[Tuple[int, int], ...] = ()  # sorted (val, class_id) pairs for "net_map"
    absent_class: int = -1
    default_class: int = 0
    cond_cost: int = 1

    def __post_init__(self) -> None:
        valid = ("presence", "net_mod", "net_map", "pos_mod", "stress_ge", "bipolar_eq_zero", "exact_net", "net_ge")
        if self.op not in valid:
            raise ValueError(f"Invalid InputCondSpec.op: {self.op!r}")
        require_exact_int(self.param, "param")
        if self.op in ("net_mod", "pos_mod") and self.param <= 0:
            raise ValueError("Modulus param must be > 0")
        require_exact_int(self.absent_class, "absent_class")
        require_exact_int(self.default_class, "default_class")
        require_nonneg_int(self.cond_cost, "cond_cost")
        for k, v in self.value_map:
            require_exact_int(k, "value_map.k")
            require_exact_int(v, "value_map.v")

    def classify(self, raw_val: Any) -> int:
        if raw_val is ABSENT:
            return self.absent_class
        if self.op == "presence":
            return 1
        if isinstance(raw_val, Bipolar):
            net_v = raw_val.net
            pos_v = raw_val.pos
            stress_v = raw_val.stress
            is_zero = raw_val.pos == 0 and raw_val.neg == 0
        else:
            net_v = require_exact_int(raw_val, f"slot[{self.slot_id}]")
            pos_v = net_v if net_v >= 0 else 0
            stress_v = 0
            is_zero = net_v == 0

        if self.op == "net_ge":
            return 1 if net_v >= self.param else 0
        if self.op == "net_mod":
            return net_v % self.param
        if self.op == "pos_mod":
            return pos_v % self.param
        if self.op == "stress_ge":
            return 1 if stress_v >= self.param else 0
        if self.op == "bipolar_eq_zero":
            return 1 if is_zero else 0
        if self.op == "exact_net":
            return net_v
        if self.op == "net_map":
            for k, cls in self.value_map:
                if k == net_v:
                    return cls
            return self.default_class
        raise ValueError(f"Unhandled InputCondSpec.op: {self.op!r}")

    def reachable_classes(
        self,
        port: Optional[PortSpec],
        post_confluence_pole_env: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[Tuple[int, ...]], Optional[str]]:
        """Returns `(sorted_reachable_class_ids, error_or_None)` over the TRUE post-confluence slot domain.

        When `post_confluence_pole_env = (comb_p, comb_n)` is provided for a bipolar port (internal + external),
        computes reachable net range `[-comb_n, comb_p]` and max stress `min(comb_p, comb_n)`.
        """
        classes: set[int] = set()
        can_be_absent = (port is None) or (port.optional and port.absent_behavior != "error")
        if can_be_absent:
            classes.add(self.absent_class)

        if port is not None and port.kind == "bipolar":
            comb_p, comb_n = (port.max_val, port.max_val) if post_confluence_pole_env is None else post_confluence_pole_env
            net_lo, net_hi = -comb_n, comb_p
            max_stress = min(comb_p, comb_n)
        elif port is not None:
            net_lo, net_hi = port.min_val, port.max_val
            max_stress = 0
        else:
            net_lo, net_hi, max_stress = 0, 0, 0

        if self.op == "presence":
            classes.add(1)
        elif self.op in ("net_mod", "pos_mod"):
            classes.update(range(self.param))
        elif self.op == "stress_ge":
            if self.param <= 0:
                classes.add(1)
            elif port is None or (port.kind == "bipolar" and max_stress >= self.param):
                classes.update((0, 1))
            else:
                classes.add(0)
        elif self.op == "net_ge":
            if net_hi < self.param:
                classes.add(0)
            elif net_lo >= self.param:
                classes.add(1)
            else:
                classes.update((0, 1))
        elif self.op == "bipolar_eq_zero":
            classes.update((0, 1))
        elif self.op == "net_map":
            mapped_keys = set()
            for k, cls in self.value_map:
                if net_lo <= k <= net_hi:
                    classes.add(cls)
                    mapped_keys.add(k)
            if (net_hi - net_lo + 1) > len(mapped_keys):
                classes.add(self.default_class)
        elif self.op == "exact_net":
            if net_hi - net_lo + 1 > 10_000:
                return None, f"EXACT_NET_DOMAIN_TOO_LARGE:[{net_lo},{net_hi}]"
            classes.update(range(net_lo, net_hi + 1))
        return tuple(sorted(classes)), None

    def to_json(self) -> Dict[str, Any]:
        return {
            "absent_class": self.absent_class,
            "cond_cost": self.cond_cost,
            "default_class": self.default_class,
            "op": self.op,
            "param": self.param,
            "slot_id": self.slot_id,
            "value_map": [[k, v] for k, v in self.value_map],
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> InputCondSpec:
        return InputCondSpec(
            slot_id=str(d["slot_id"]),
            op=str(d["op"]),
            param=require_exact_int(d["param"], "param"),
            value_map=tuple(
                (require_exact_int(p[0], "k"), require_exact_int(p[1], "v"))
                for p in d["value_map"]
            ),
            absent_class=require_exact_int(d["absent_class"], "absent_class"),
            default_class=require_exact_int(d["default_class"], "default_class"),
            cond_cost=require_nonneg_int(d["cond_cost"], "cond_cost"),
        )


@dataclass(frozen=True)
class TransitionEntry:
    """One deterministic entry of T(q, action, cond_tuple) -> q_next."""

    q: int
    action: str
    cond_tuple: Tuple[int, ...]
    q_next: int

    def __post_init__(self) -> None:
        require_nonneg_int(self.q, "TransitionEntry.q")
        require_nonneg_int(self.q_next, "TransitionEntry.q_next")
        for c in self.cond_tuple:
            require_exact_int(c, "cond_tuple item")

    def to_json(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "cond": list(self.cond_tuple),
            "q": self.q,
            "q_next": self.q_next,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> TransitionEntry:
        return TransitionEntry(
            q=require_nonneg_int(d["q"], "q"),
            action=str(d["action"]),
            cond_tuple=tuple(require_exact_int(c, "c") for c in d["cond"]),
            q_next=require_nonneg_int(d["q_next"], "q_next"),
        )


@dataclass(frozen=True)
class FactorTransitionEntry:
    """One deterministic entry of a separately compiled internal factor rule (Stage 2)."""

    local_val: int
    action: str
    dep_conds: Tuple[int, ...]
    ext_conds: Tuple[int, ...]
    next_local_val: int

    def __post_init__(self) -> None:
        require_nonneg_int(self.local_val, "FactorTransitionEntry.local_val")
        require_nonneg_int(self.next_local_val, "FactorTransitionEntry.next_local_val")
        for c in self.dep_conds:
            require_exact_int(c, "dep_conds item")
        for c in self.ext_conds:
            require_exact_int(c, "ext_conds item")

    def to_json(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "dep_conds": list(self.dep_conds),
            "ext_conds": list(self.ext_conds),
            "local_val": self.local_val,
            "next_local_val": self.next_local_val,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FactorTransitionEntry:
        return FactorTransitionEntry(
            local_val=require_nonneg_int(d["local_val"], "local_val"),
            action=str(d["action"]),
            dep_conds=tuple(require_exact_int(c, "c") for c in d["dep_conds"]),
            ext_conds=tuple(require_exact_int(c, "c") for c in d["ext_conds"]),
            next_local_val=require_nonneg_int(d["next_local_val"], "next_local_val"),
        )


@dataclass(frozen=True)
class FactorRuleTable:
    """Separately compiled & stored internal factor rule + condition classifier tables inside one NodeProgram.

    Enables true in-node local repair (e.g. replacing ONLY G's table without rebuilding F or a flat joint table),
    while the node's live state remains a single integer bucket `q`.
    """

    factor_name: str
    domain_size: int
    stride: int
    dep_factors: Tuple[str, ...]
    # dep_cond_tables[i][dep_val] -> cond_class_id (compiled purpose-scoped `/~`!)
    dep_cond_tables: Tuple[Tuple[int, ...], ...]
    ext_cond_indices: Tuple[int, ...] = ()
    local_transitions: Tuple[FactorTransitionEntry, ...] = ()

    def __post_init__(self) -> None:
        require_nonneg_int(self.domain_size, "FactorRuleTable.domain_size")
        require_nonneg_int(self.stride, "FactorRuleTable.stride")
        if self.domain_size < 1 or self.stride < 1:
            raise ValueError("domain_size and stride must be >= 1")
        if len(self.dep_factors) != len(self.dep_cond_tables):
            raise ValueError("dep_factors and dep_cond_tables length mismatch")
        for tbl in self.dep_cond_tables:
            for cid in tbl:
                require_exact_int(cid, "dep_cond_table class id")
        for idx in self.ext_cond_indices:
            require_nonneg_int(idx, "ext_cond_index")
        seen: set[Tuple[int, str, Tuple[int, ...], Tuple[int, ...]]] = set()
        for e in self.local_transitions:
            if not (0 <= e.local_val < self.domain_size) or not (0 <= e.next_local_val < self.domain_size):
                raise ValueError(f"FactorTransitionEntry out of domain_size {self.domain_size}: {e}")
            if len(e.dep_conds) != len(self.dep_factors) or len(e.ext_conds) != len(self.ext_cond_indices):
                raise ValueError(f"FactorTransitionEntry cond arity mismatch: {e}")
            key = (e.local_val, e.action, e.dep_conds, e.ext_conds)
            if key in seen:
                raise ValueError(f"Duplicate FactorTransitionEntry for key {key}")
            seen.add(key)

    def transition_map(self) -> Dict[Tuple[int, str, Tuple[int, ...], Tuple[int, ...]], int]:
        return {(e.local_val, e.action, e.dep_conds, e.ext_conds): e.next_local_val for e in self.local_transitions}

    def to_json(self) -> Dict[str, Any]:
        return {
            "dep_cond_tables": [list(tbl) for tbl in self.dep_cond_tables],
            "dep_factors": list(self.dep_factors),
            "domain_size": self.domain_size,
            "ext_cond_indices": list(self.ext_cond_indices),
            "factor_name": self.factor_name,
            "local_transitions": [
                e.to_json()
                for e in sorted(
                    self.local_transitions,
                    key=lambda x: (x.local_val, x.action, x.dep_conds, x.ext_conds),
                )
            ],
            "stride": self.stride,
        }

    def rule_digest(self) -> str:
        return canonical_sha256(self.to_json())

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FactorRuleTable:
        return FactorRuleTable(
            factor_name=str(d["factor_name"]),
            domain_size=require_nonneg_int(d["domain_size"], "domain_size"),
            stride=require_nonneg_int(d["stride"], "stride"),
            dep_factors=tuple(str(x) for x in d["dep_factors"]),
            dep_cond_tables=tuple(tuple(require_exact_int(c, "c") for c in tbl) for tbl in d["dep_cond_tables"]),
            ext_cond_indices=tuple(require_nonneg_int(i, "i") for i in d.get("ext_cond_indices", ())),
            local_transitions=tuple(FactorTransitionEntry.from_json(e) for e in d["local_transitions"]),
        )


@dataclass(frozen=True)
class FactoredTransitionProgram:
    """Separately compiled internal factor tables `(F, G, ...)` encoding transitions over single bucket `q`."""

    factors: Tuple[FactorRuleTable, ...]

    def __post_init__(self) -> None:
        if not self.factors:
            raise ValueError("FactoredTransitionProgram.factors must be non-empty")
        fmap = {f.factor_name: f for f in self.factors}
        if len(fmap) != len(self.factors):
            raise ValueError("Duplicate factor_name in FactoredTransitionProgram")
        for f in self.factors:
            for dep_name, tbl in zip(f.dep_factors, f.dep_cond_tables):
                if dep_name not in fmap:
                    raise ValueError(f"Factor {f.factor_name!r} depends on missing factor {dep_name!r}")
                if len(tbl) != fmap[dep_name].domain_size:
                    raise ValueError(
                        f"dep_cond_table len ({len(tbl)}) != domain_size of {dep_name!r} ({fmap[dep_name].domain_size})"
                    )

    def factor_map(self) -> Dict[str, FactorRuleTable]:
        return {f.factor_name: f for f in self.factors}

    def total_states(self) -> int:
        prod = 1
        for f in self.factors:
            prod *= f.domain_size
        return prod

    def verify_radix_bijection(self, num_buckets: int) -> None:
        if self.total_states() != num_buckets:
            raise ValueError(f"Factored product size ({self.total_states()}) != num_buckets ({num_buckets})")
        seen_coords: set[Tuple[int, ...]] = set()
        for q in range(num_buckets):
            coords = tuple((q // f.stride) % f.domain_size for f in self.factors)
            re_q = sum(c * f.stride for c, f in zip(coords, self.factors))
            if re_q != q or coords in seen_coords:
                raise ValueError(f"Invalid factor strides: q={q} -> coords={coords} -> re_q={re_q}")
            seen_coords.add(coords)

    def decode(self, q: int) -> Dict[str, int]:
        return {f.factor_name: (q // f.stride) % f.domain_size for f in self.factors}

    def encode(self, vals: Mapping[str, int]) -> int:
        return sum(vals[f.factor_name] * f.stride for f in self.factors)

    def with_replaced_factor(self, new_factor: FactorRuleTable) -> FactoredTransitionProgram:
        """Returns a new FactoredTransitionProgram replacing ONLY `new_factor.factor_name` (others untouched!)."""
        found = False
        new_list: List[FactorRuleTable] = []
        for f in self.factors:
            if f.factor_name == new_factor.factor_name:
                new_list.append(new_factor)
                found = True
            else:
                new_list.append(f)
        if not found:
            raise KeyError(f"Factor {new_factor.factor_name!r} not found")
        return FactoredTransitionProgram(factors=tuple(new_list))

    def to_json(self) -> Dict[str, Any]:
        return {"factors": [f.to_json() for f in self.factors]}

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FactoredTransitionProgram:
        return FactoredTransitionProgram(
            factors=tuple(FactorRuleTable.from_json(f) for f in d["factors"])
        )


@dataclass(frozen=True)
class FixedPointCert:
    """Optional replayable fixed-point skip certificate bound strictly to program digest, state, and inputs."""

    program_digest: str
    q: int
    action: str
    expected_inputs_digest: str
    expected_poles: Bipolar
    expected_stress: int
    expected_message_fields: Tuple[Tuple[str, Any], ...]
    expected_inputs: Tuple[Tuple[str, Any], ...] = ()
    expected_timed_events: Tuple[str, ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "expected_inputs": [[k, encode_payload_val(v)] for k, v in self.expected_inputs],
            "expected_inputs_digest": self.expected_inputs_digest,
            "expected_message_fields": [[k, encode_payload_val(v)] for k, v in self.expected_message_fields],
            "expected_poles": self.expected_poles.to_json(),
            "expected_stress": self.expected_stress,
            "expected_timed_events": list(self.expected_timed_events),
            "program_digest": self.program_digest,
            "q": self.q,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FixedPointCert:
        return FixedPointCert(
            program_digest=str(d["program_digest"]),
            q=require_nonneg_int(d["q"], "q"),
            action=str(d["action"]),
            expected_inputs_digest=str(d["expected_inputs_digest"]),
            expected_poles=Bipolar.from_json(d["expected_poles"]),
            expected_stress=require_nonneg_int(d["expected_stress"], "expected_stress"),
            expected_message_fields=tuple(
                (str(pair[0]), decode_payload_val(pair[1])) for pair in d["expected_message_fields"]
            ),
            expected_inputs=tuple(
                (str(pair[0]), decode_payload_val(pair[1])) for pair in d.get("expected_inputs", ())
            ),
            expected_timed_events=tuple(str(e) for e in d.get("expected_timed_events", ())),
        )


# ---------------------------------------------------------------------------
# 1. Authority 1: NodeProgram (Pure Data, Shareable, Versioned, Zero Provenance)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeProgram:
    """Versioned compiled CLUnity node program (Section 1 & 2).

    Contains ZERO structural provenance and ZERO opaque closures.
    Multiple physical node instances may share the same NodeProgram.
    """

    program_id: str
    version: int
    num_buckets: int
    capacity_limit: int
    init_bucket: int
    actions: Tuple[str, ...]
    input_ports: Tuple[PortSpec, ...]
    # bias[q] in N[C_2] for q in 0..num_buckets-1
    bias: Tuple[Bipolar, ...]
    # weights[q][slot_idx] in N[C_2] aligned with `input_ports`
    weights: Tuple[Tuple[Bipolar, ...], ...]
    # Condition classifiers feeding T(q, action, cond_tuple)
    input_conds: Tuple[InputCondSpec, ...]
    # Complete deterministic flat transition table sorted by (q, action, cond_tuple)
    # Empty when `factored_transition` is used (zero flat joint table ever stored!).
    transitions: Tuple[TransitionEntry, ...]
    # Declared output readout fields available to bindings
    output_fields: Tuple[ProjectionRule, ...]
    # Optional separately compiled & stored internal factor tables (F, G, condition classifiers)
    factored_transition: Optional[FactoredTransitionProgram] = None
    # Optional certified fixed-point skip entries
    fixed_point_certs: Tuple[FixedPointCert, ...] = ()

    def __post_init__(self) -> None:
        require_nonneg_int(self.version, "version")
        require_nonneg_int(self.num_buckets, "num_buckets")
        require_nonneg_int(self.capacity_limit, "capacity_limit")
        require_nonneg_int(self.init_bucket, "init_bucket")
        if self.num_buckets < 1:
            raise ValueError("num_buckets must be >= 1")
        if self.num_buckets > self.capacity_limit:
            raise ValueError(f"num_buckets ({self.num_buckets}) exceeds capacity_limit ({self.capacity_limit})")
        if not (0 <= self.init_bucket < self.num_buckets):
            raise ValueError(f"init_bucket {self.init_bucket} out of range [0, {self.num_buckets})")
        if len(self.bias) != self.num_buckets:
            raise ValueError(f"bias length {len(self.bias)} != num_buckets {self.num_buckets}")
        if len(self.weights) != self.num_buckets:
            raise ValueError(f"weights length {len(self.weights)} != num_buckets {self.num_buckets}")
        n_in = len(self.input_ports)
        for q, row in enumerate(self.weights):
            if len(row) != n_in:
                raise ValueError(f"weights[{q}] length {len(row)} != len(input_ports) {n_in}")
        if self.factored_transition is not None:
            self.factored_transition.verify_radix_bijection(self.num_buckets)
            for f in self.factored_transition.factors:
                for idx in f.ext_cond_indices:
                    if idx >= len(self.input_conds):
                        raise ValueError(f"Factor {f.factor_name!r} ext_cond_index {idx} out of range")
            if self.transitions:
                raise ValueError("Specify EITHER flat `transitions` OR `factored_transition`, not both")
        else:
            seen_t: set[Tuple[int, str, Tuple[int, ...]]] = set()
            for entry in self.transitions:
                if not (0 <= entry.q < self.num_buckets) or not (0 <= entry.q_next < self.num_buckets):
                    raise ValueError(f"Transition entry bucket out of range: {entry}")
                if len(entry.cond_tuple) != len(self.input_conds):
                    raise ValueError(f"Transition cond_tuple length mismatch: {entry}")
                key = (entry.q, entry.action, entry.cond_tuple)
                if key in seen_t:
                    raise ValueError(f"Duplicate transition entry for key {key}")
                seen_t.add(key)

    def output_field_map(self) -> Dict[str, ProjectionRule]:
        return {r.field_name: r for r in self.output_fields}

    def transition_map(self) -> Dict[Tuple[int, str, Tuple[int, ...]], int]:
        return {(e.q, e.action, e.cond_tuple): e.q_next for e in self.transitions}

    def check_transition_completeness(
        self,
        slot_pole_envelopes: Optional[Mapping[str, Tuple[int, int]]] = None,
    ) -> Tuple[bool, str]:
        """Verifies EVERY declared `(q, action, reachable_cond_tuple)` over post-confluence slot domains."""
        import itertools

        if not self.actions:
            return False, f"EMPTY_ACTIONS:{self.program_id}"
        pmap = {p.port_id: p for p in self.input_ports}
        cond_domains: List[Tuple[int, ...]] = []
        for cspec in self.input_conds:
            penv = None if slot_pole_envelopes is None else slot_pole_envelopes.get(cspec.slot_id)
            dom, err = cspec.reachable_classes(pmap.get(cspec.slot_id), post_confluence_pole_env=penv)
            if err is not None or dom is None:
                return False, f"UNBOUNDED_CONDITION_DOMAIN:{self.program_id}:{cspec.slot_id}:{err}"
            cond_domains.append(dom)

        if self.factored_transition is not None:
            for factor in self.factored_transition.factors:
                fmap = factor.transition_map()
                dep_domains = [tuple(sorted(set(tbl))) for tbl in factor.dep_cond_tables]
                ext_domains = [cond_domains[idx] for idx in factor.ext_cond_indices]
                dep_combos = list(itertools.product(*dep_domains)) if dep_domains else [()]
                ext_combos = list(itertools.product(*ext_domains)) if ext_domains else [()]
                for lv in range(factor.domain_size):
                    for act in self.actions:
                        for dc in dep_combos:
                            for ec in ext_combos:
                                if (lv, act, dc, ec) not in fmap:
                                    return (
                                        False,
                                        f"MISSING_FACTORED_TRANSITION:{self.program_id}:{factor.factor_name}:lv={lv}:act={act}:dc={dc}:ec={ec}",
                                    )
            return True, "OK"

        tmap = self.transition_map()
        cond_combos = list(itertools.product(*cond_domains)) if cond_domains else [()]
        for q in range(self.num_buckets):
            for act in self.actions:
                for ct in cond_combos:
                    if (q, act, ct) not in tmap:
                        return (
                            False,
                            f"MISSING_TRANSITION:{self.program_id}:q={q}:act={act}:cond={ct}",
                        )
        return True, "OK"

    def core_semantic_json(self) -> Dict[str, Any]:
        """Semantic payload hashed for version digest (excludes fixed_point_certs which reference digest)."""
        return {
            "actions": list(self.actions),
            "bias": [b.to_json() for b in self.bias],
            "capacity_limit": self.capacity_limit,
            "factored_transition": None
            if self.factored_transition is None
            else self.factored_transition.to_json(),
            "init_bucket": self.init_bucket,
            "input_conds": [c.to_json() for c in self.input_conds],
            "input_ports": [p.to_json() for p in self.input_ports],
            "num_buckets": self.num_buckets,
            "output_fields": [r.to_json() for r in self.output_fields],
            "program_id": self.program_id,
            "transitions": [
                e.to_json()
                for e in sorted(self.transitions, key=lambda x: (x.q, x.action, x.cond_tuple))
            ],
            "version": self.version,
            "weights": [[w.to_json() for w in row] for row in self.weights],
        }

    def semantic_digest(self) -> str:
        return canonical_sha256(self.core_semantic_json())

    def to_json(self) -> Dict[str, Any]:
        d = self.core_semantic_json()
        d["fixed_point_certs"] = [c.to_json() for c in self.fixed_point_certs]
        d["semantic_digest"] = self.semantic_digest()
        return d

    def rule_bytes(self) -> int:
        return len(canonical_json_dumps(self.core_semantic_json()).encode("utf-8"))

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> NodeProgram:
        ft_raw = d.get("factored_transition")
        prog = NodeProgram(
            program_id=str(d["program_id"]),
            version=require_nonneg_int(d["version"], "version"),
            num_buckets=require_nonneg_int(d["num_buckets"], "num_buckets"),
            capacity_limit=require_nonneg_int(d["capacity_limit"], "capacity_limit"),
            init_bucket=require_nonneg_int(d["init_bucket"], "init_bucket"),
            actions=tuple(str(a) for a in d["actions"]),
            input_ports=tuple(PortSpec.from_json(p) for p in d["input_ports"]),
            bias=tuple(Bipolar.from_json(b) for b in d["bias"]),
            weights=tuple(tuple(Bipolar.from_json(w) for w in row) for row in d["weights"]),
            input_conds=tuple(InputCondSpec.from_json(c) for c in d["input_conds"]),
            transitions=tuple(TransitionEntry.from_json(e) for e in d["transitions"]),
            output_fields=tuple(ProjectionRule.from_json(r) for r in d["output_fields"]),
            factored_transition=None if ft_raw is None else FactoredTransitionProgram.from_json(ft_raw),
            fixed_point_certs=tuple(FixedPointCert.from_json(c) for c in d.get("fixed_point_certs", ())),
        )
        if "semantic_digest" in d and d["semantic_digest"] != prog.semantic_digest():
            raise ValueError("NodeProgram semantic_digest mismatch on load")
        return prog


# ---------------------------------------------------------------------------
# 2. Authority 2: Binding (Wiring — <= 1 Active Out-Edge per Sender)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FieldRoute:
    """Maps one output field of sender's π_ν(z) onto a specific receiver slot."""

    output_field: str
    target_slot: str

    def to_json(self) -> Dict[str, str]:
        return {"output_field": self.output_field, "target_slot": self.target_slot}

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FieldRoute:
        return FieldRoute(output_field=str(d["output_field"]), target_slot=str(d["target_slot"]))


@dataclass(frozen=True)
class Binding:
    """Unique active outgoing relation from a sender node (deg^+ <= 1)."""

    sender_id: str
    receiver_id: str
    target_port: str
    field_routes: Tuple[FieldRoute, ...]
    delay: int = 0  # 0 = zero-tick same-tick DAG edge; 1 = one-tick latched edge
    initial_delayed_fields: Optional[Tuple[Tuple[str, Any], ...]] = None  # None -> ABSENT on tick 0

    def __post_init__(self) -> None:
        if self.delay not in (0, 1):
            raise ValueError(f"Binding.delay must be 0 or 1, got {self.delay}")
        if not self.field_routes:
            raise ValueError("Active Binding must declare at least one FieldRoute")

    def to_json(self) -> Dict[str, Any]:
        return {
            "delay": self.delay,
            "field_routes": [fr.to_json() for fr in self.field_routes],
            "initial_delayed_fields": None
            if self.initial_delayed_fields is None
            else [[k, encode_payload_val(v)] for k, v in self.initial_delayed_fields],
            "receiver_id": self.receiver_id,
            "sender_id": self.sender_id,
            "target_port": self.target_port,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> Binding:
        init_df = d.get("initial_delayed_fields")
        return Binding(
            sender_id=str(d["sender_id"]),
            receiver_id=str(d["receiver_id"]),
            target_port=str(d["target_port"]),
            field_routes=tuple(FieldRoute.from_json(fr) for fr in d["field_routes"]),
            delay=require_exact_int(d["delay"], "delay"),
            initial_delayed_fields=None
            if init_df is None
            else tuple((str(p[0]), decode_payload_val(p[1])) for p in init_df),
        )


@dataclass(frozen=True)
class ReceiverSpec:
    """External receiver endpoint (sink) with declared input slots & capacity bounds."""

    receiver_id: str
    slots: Tuple[PortSpec, ...]
    # Optional per-slot bipolar stress cap & max pole cap read from `slots`

    def slot_map(self) -> Dict[str, PortSpec]:
        return {s.port_id: s for s in self.slots}

    def to_json(self) -> Dict[str, Any]:
        return {
            "receiver_id": self.receiver_id,
            "slots": [s.to_json() for s in self.slots],
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> ReceiverSpec:
        return ReceiverSpec(
            receiver_id=str(d["receiver_id"]),
            slots=tuple(PortSpec.from_json(s) for s in d["slots"]),
        )


@dataclass(frozen=True)
class CertifiedZeroTickCycle:
    """Explicitly certified intra-tick cycle component (Section 3)."""

    component_id: str
    member_nodes: Tuple[str, ...]
    eval_order: Tuple[str, ...]
    max_substeps: int
    init_edge_values: Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...]  # sender_id -> ((field, val), ...)
    allowed_input_digest: str
    verified_unique_convergence: bool = True

    def __post_init__(self) -> None:
        require_nonneg_int(self.max_substeps, "max_substeps")
        if self.max_substeps < 1:
            raise ValueError("max_substeps must be >= 1")
        if set(self.member_nodes) != set(self.eval_order):
            raise ValueError("eval_order must contain exact member_nodes")

    def to_json(self) -> Dict[str, Any]:
        return {
            "allowed_input_digest": self.allowed_input_digest,
            "component_id": self.component_id,
            "eval_order": list(self.eval_order),
            "init_edge_values": [
                [sid, [[k, encode_payload_val(v)] for k, v in fields]]
                for sid, fields in self.init_edge_values
            ],
            "max_substeps": self.max_substeps,
            "member_nodes": list(self.member_nodes),
            "verified_unique_convergence": 1 if self.verified_unique_convergence else 0,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> CertifiedZeroTickCycle:
        return CertifiedZeroTickCycle(
            component_id=str(d["component_id"]),
            member_nodes=tuple(str(n) for n in d["member_nodes"]),
            eval_order=tuple(str(n) for n in d["eval_order"]),
            max_substeps=require_nonneg_int(d["max_substeps"], "max_substeps"),
            init_edge_values=tuple(
                (
                    str(item[0]),
                    tuple((str(fv[0]), decode_payload_val(fv[1])) for fv in item[1]),
                )
                for item in d["init_edge_values"]
            ),
            allowed_input_digest=str(d["allowed_input_digest"]),
            verified_unique_convergence=require_exact_int(d["verified_unique_convergence"], "verified") != 0,
        )


@dataclass(frozen=True)
class GraphProgram:
    """Complete compiled network program (Versioned Authority 1 + 2, zero provenance)."""

    format_version: int
    graph_version: int
    programs: Tuple[NodeProgram, ...]  # deduplicated shareable NodePrograms
    node_to_program: Tuple[Tuple[str, str], ...]  # sorted (node_id, program_id)
    bindings: Tuple[Tuple[str, Optional[Binding]], ...]  # sorted (node_id, active_binding_or_None)
    receivers: Tuple[ReceiverSpec, ...]
    certified_cycles: Tuple[CertifiedZeroTickCycle, ...] = ()

    def __post_init__(self) -> None:
        require_nonneg_int(self.format_version, "format_version")
        require_nonneg_int(self.graph_version, "graph_version")
        pmap = {p.program_id: p for p in self.programs}
        if len(pmap) != len(self.programs):
            raise ValueError("Duplicate program_id in GraphProgram.programs")
        nmap = dict(self.node_to_program)
        if len(nmap) != len(self.node_to_program):
            raise ValueError("Duplicate node_id in node_to_program")
        for nid, pid in self.node_to_program:
            if pid not in pmap:
                raise ValueError(f"Node {nid!r} references missing program_id {pid!r}")
        bmap = dict(self.bindings)
        if set(bmap.keys()) != set(nmap.keys()):
            raise ValueError("bindings keys must match node_to_program keys exactly")
        for nid, b in self.bindings:
            if b is not None and b.sender_id != nid:
                raise ValueError(f"Binding sender_id {b.sender_id!r} != node_id {nid!r}")

    def program_map(self) -> Dict[str, NodeProgram]:
        return {p.program_id: p for p in self.programs}

    def node_program(self, node_id: str) -> NodeProgram:
        nmap = dict(self.node_to_program)
        return self.program_map()[nmap[node_id]]

    def binding_map(self) -> Dict[str, Optional[Binding]]:
        return dict(self.bindings)

    def receiver_map(self) -> Dict[str, ReceiverSpec]:
        return {r.receiver_id: r for r in self.receivers}

    def node_ids(self) -> Tuple[str, ...]:
        return tuple(nid for nid, _ in self.node_to_program)

    def to_json(self) -> Dict[str, Any]:
        body = {
            "bindings": [
                [nid, None if b is None else b.to_json()]
                for nid, b in sorted(self.bindings, key=lambda x: x[0])
            ],
            "certified_cycles": [c.to_json() for c in self.certified_cycles],
            "format_version": self.format_version,
            "graph_version": self.graph_version,
            "node_to_program": [[nid, pid] for nid, pid in sorted(self.node_to_program, key=lambda x: x[0])],
            "programs": [p.to_json() for p in sorted(self.programs, key=lambda x: x.program_id)],
            "receivers": [r.to_json() for r in sorted(self.receivers, key=lambda x: x.receiver_id)],
        }
        body["graph_digest"] = canonical_sha256(body)
        return body

    def graph_digest(self) -> str:
        return str(self.to_json()["graph_digest"])

    def total_rule_bytes(self) -> int:
        return sum(p.rule_bytes() for p in self.programs)

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> GraphProgram:
        if require_nonneg_int(d["format_version"], "format_version") != 1:
            raise ValueError(f"Unsupported format_version: {d['format_version']}")
        gp = GraphProgram(
            format_version=1,
            graph_version=require_nonneg_int(d["graph_version"], "graph_version"),
            programs=tuple(NodeProgram.from_json(p) for p in d["programs"]),
            node_to_program=tuple((str(x[0]), str(x[1])) for x in d["node_to_program"]),
            bindings=tuple(
                (str(x[0]), None if x[1] is None else Binding.from_json(x[1]))
                for x in d["bindings"]
            ),
            receivers=tuple(ReceiverSpec.from_json(r) for r in d["receivers"]),
            certified_cycles=tuple(CertifiedZeroTickCycle.from_json(c) for c in d.get("certified_cycles", ())),
        )
        if "graph_digest" in d and d["graph_digest"] != gp.graph_digest():
            raise ValueError("GraphProgram graph_digest mismatch on load")
        return gp


# ---------------------------------------------------------------------------
# 3. Authority 3: LiveSnapshot (Published Atomically at End of Each Tick)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LiveSnapshot:
    """Single source of truth for live physical buckets and 1-tick delayed edge buffers."""

    graph_version: int
    tick_idx: int
    live_step_seq: int
    # sorted (node_id, cur_bucket)
    node_buckets: Tuple[Tuple[str, int], ...]
    # sorted (sender_id, tuple of (field_name, value) | None for ABSENT)
    delayed_buffers: Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]

    def __post_init__(self) -> None:
        require_nonneg_int(self.graph_version, "graph_version")
        require_nonneg_int(self.tick_idx, "tick_idx")
        require_nonneg_int(self.live_step_seq, "live_step_seq")
        for _, b in self.node_buckets:
            require_nonneg_int(b, "cur_bucket")

    def bucket_map(self) -> Dict[str, int]:
        return dict(self.node_buckets)

    def delayed_map(self) -> Dict[str, Optional[Dict[str, Any]]]:
        out: Dict[str, Optional[Dict[str, Any]]] = {}
        for sid, payload in self.delayed_buffers:
            out[sid] = None if payload is None else dict(payload)
        return out

    def to_json(self) -> Dict[str, Any]:
        body = {
            "delayed_buffers": [
                [
                    sid,
                    None
                    if payload is None
                    else [[k, encode_payload_val(v)] for k, v in payload],
                ]
                for sid, payload in sorted(self.delayed_buffers, key=lambda x: x[0])
            ],
            "format_version": 1,
            "graph_version": self.graph_version,
            "live_step_seq": self.live_step_seq,
            "node_buckets": [[nid, b] for nid, b in sorted(self.node_buckets, key=lambda x: x[0])],
            "tick_idx": self.tick_idx,
        }
        body["snapshot_digest"] = canonical_sha256(body)
        return body

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> LiveSnapshot:
        if require_nonneg_int(d["format_version"], "format_version") != 1:
            raise ValueError(f"Unsupported snapshot format_version: {d['format_version']}")
        snap = LiveSnapshot(
            graph_version=require_nonneg_int(d["graph_version"], "graph_version"),
            tick_idx=require_nonneg_int(d["tick_idx"], "tick_idx"),
            live_step_seq=require_nonneg_int(d["live_step_seq"], "live_step_seq"),
            node_buckets=tuple((str(x[0]), require_nonneg_int(x[1], "b")) for x in d["node_buckets"]),
            delayed_buffers=tuple(
                (
                    str(x[0]),
                    None
                    if x[1] is None
                    else tuple((str(fv[0]), decode_payload_val(fv[1])) for fv in x[1]),
                )
                for x in d["delayed_buffers"]
            ),
        )
        if "snapshot_digest" in d and d["snapshot_digest"] != snap.to_json()["snapshot_digest"]:
            raise ValueError("LiveSnapshot digest mismatch on load")
        return snap


def make_initial_snapshot(gp: GraphProgram) -> LiveSnapshot:
    """Constructs tick-0 LiveSnapshot from GraphProgram initial states and 1-tick edge defaults."""
    buckets = tuple((nid, gp.node_program(nid).init_bucket) for nid in sorted(gp.node_ids()))
    delayed: List[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]]] = []
    bmap = gp.binding_map()
    for nid in sorted(gp.node_ids()):
        b = bmap[nid]
        if b is not None and b.delay == 1:
            delayed.append((nid, b.initial_delayed_fields))
    return LiveSnapshot(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=buckets,
        delayed_buffers=tuple(delayed),
    )


# ---------------------------------------------------------------------------
# External Input Frame & Step Outputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ExternalFrame:
    """External actions and input slot payloads supplied at tick start."""

    # node_id -> action token (or default action if omitted and node has single action)
    actions: Mapping[str, str]
    # node_id -> {slot_id: Bipolar | int | ABSENT}
    external_inputs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # optional scheduled timer events included in fixed-point observation scope
    timed_events: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DeliveredMessage:
    sender_id: str
    receiver_id: str
    target_port: str
    delay: int
    fields: Tuple[Tuple[str, Any], ...]
    bit_width_total: int

    def field_dict(self) -> Dict[str, Any]:
        return dict(self.fields)


@dataclass(frozen=True)
class NodeObservation:
    node_id: str
    q_before: int
    q_next: int
    poles: Bipolar
    stress: int
    used_fixed_point_skip: bool = False


@dataclass(frozen=True)
class ReceiverObservation:
    receiver_id: str
    slot_values: Tuple[Tuple[str, Any], ...]  # bipolar slots hold summed Bipolar; scalar slots hold list/val
    slot_stresses: Tuple[Tuple[str, int], ...]
    overload_slots: Tuple[str, ...]

    def slot_dict(self) -> Dict[str, Any]:
        return dict(self.slot_values)


# ---------------------------------------------------------------------------
# 4. Authority 4: Detached Structural Provenance & Task Contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ContractCase:
    """One verifiable behavioral obligation on a concrete state or trace."""

    case_id: str
    # node_id -> concrete_state_id (or bucket if already compiled)
    init_buckets: Tuple[Tuple[str, int], ...]
    action_sequence: Tuple[str, ...]  # per-tick broadcast action (or dict encoded via per_node_actions)
    receiver_id: str
    field_name: str
    expected_sequence: Tuple[Any, ...]  # expected value at each tick (same len as action_sequence)
    external_inputs_seq: Tuple[Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...], ...] = ()
    delayed_init: Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {
            "action_sequence": list(self.action_sequence),
            "case_id": self.case_id,
            "delayed_init": [
                [sid, None if pl is None else [[k, encode_payload_val(v)] for k, v in pl]]
                for sid, pl in self.delayed_init
            ],
            "expected_sequence": [encode_payload_val(v) for v in self.expected_sequence],
            "external_inputs_seq": [
                [[nid, [[s, encode_payload_val(v)] for s, v in slots]] for nid, slots in step_in]
                for step_in in self.external_inputs_seq
            ],
            "field_name": self.field_name,
            "init_buckets": [[nid, b] for nid, b in self.init_buckets],
            "receiver_id": self.receiver_id,
        }


@dataclass(frozen=True)
class TaskContract:
    """Declared verifiable delivery contract (old or new)."""

    contract_id: str
    receiver_id: str
    field_name: str
    cases: Tuple[ContractCase, ...]
    immutable_old: bool = False
    scope_tag: str = "EXHAUSTIVE"  # "EXHAUSTIVE" | "SAMPLED_FINITE"
    owner_factor: Optional[str] = None  # e.g., "F" for local proof reuse check

    def to_json(self) -> Dict[str, Any]:
        return {
            "cases": [c.to_json() for c in self.cases],
            "contract_id": self.contract_id,
            "field_name": self.field_name,
            "immutable_old": 1 if self.immutable_old else 0,
            "owner_factor": self.owner_factor,
            "receiver_id": self.receiver_id,
            "scope_tag": self.scope_tag,
        }


@dataclass(frozen=True)
class FactorDependency:
    """Records internal × factor structure and purpose-scoped /~ dependencies inside provenance."""

    factor_name: str
    domain_size: int
    depends_on: Tuple[str, ...]  # other factor names
    # condition_classes[dep_factor_name] = tuple mapping dep_val -> class_id
    condition_classes: Tuple[Tuple[str, Tuple[int, ...]], ...] = ()
    rule_digest: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "condition_classes": [[k, list(v)] for k, v in self.condition_classes],
            "depends_on": list(self.depends_on),
            "domain_size": self.domain_size,
            "factor_name": self.factor_name,
            "rule_digest": self.rule_digest,
        }


@dataclass(frozen=True)
class StructuralProvenance:
    """Detached Authority 4: state-to-bucket mapping, factors/dependencies, contracts, public history.

    Strictly detached from `GraphProgram`: deleting this artifact MUST NOT affect `step_node` or `step_graph`.
    """

    graph_version: int
    # node_id -> tuple of (concrete_state_tuple, bucket_id)
    state_to_bucket: Tuple[Tuple[str, Tuple[Tuple[Tuple[int, ...], int], ...]], ...]
    factors: Tuple[FactorDependency, ...]
    contracts: Tuple[TaskContract, ...]
    public_history: Tuple[Dict[str, Any], ...] = ()

    def state_map_for(self, node_id: str) -> Dict[Tuple[int, ...], int]:
        for nid, pairs in self.state_to_bucket:
            if nid == node_id:
                return dict(pairs)
        return {}

    def fiber_for(self, node_id: str, bucket_id: int) -> Tuple[Tuple[int, ...], ...]:
        smap = self.state_map_for(node_id)
        return tuple(sorted(s for s, b in smap.items() if b == bucket_id))

    def to_json(self) -> Dict[str, Any]:
        return {
            "contracts": [c.to_json() for c in self.contracts],
            "factors": [f.to_json() for f in self.factors],
            "format_version": 1,
            "graph_version": self.graph_version,
            "public_history": list(self.public_history),
            "state_to_bucket": [
                [nid, [[list(s), b] for s, b in pairs]]
                for nid, pairs in sorted(self.state_to_bucket, key=lambda x: x[0])
            ],
        }


# ---------------------------------------------------------------------------
# 5. Authority 5: PracticeRecord & EnvironmentOracle (Authenticated Receipts)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PracticeRecord:
    """Oracle-issued, engine-registered practice receipt (Section 1 & 7)."""

    receipt_uid: str
    graph_version: int
    tick_idx: int
    live_step_seq: int
    target_id: str
    request_kind: str  # "LIVE_DELIVERY" | "PROBE" | "DISAMBIGUATION"
    request_payload: Tuple[Tuple[str, Any], ...]
    source_id: str
    observed_value: Any
    delivery_ok: bool
    actual_cost_ops: int
    feedback_scalars: int
    feedback_bits: int
    auth_tag: str

    def public_view(self) -> Dict[str, Any]:
        """Strips auth_tag if needed; learner reads only public observation fields."""
        return {
            "actual_cost_ops": self.actual_cost_ops,
            "delivery_ok": 1 if self.delivery_ok else 0,
            "feedback_bits": self.feedback_bits,
            "feedback_scalars": self.feedback_scalars,
            "graph_version": self.graph_version,
            "live_step_seq": self.live_step_seq,
            "observed_value": encode_payload_val(self.observed_value),
            "receipt_uid": self.receipt_uid,
            "request_kind": self.request_kind,
            "request_payload": [[k, encode_payload_val(v)] for k, v in self.request_payload],
            "source_id": self.source_id,
            "target_id": self.target_id,
            "tick_idx": self.tick_idx,
        }

    def to_json(self) -> Dict[str, Any]:
        d = self.public_view()
        d["auth_tag"] = self.auth_tag
        return d


class ReceiptAuthority:
    """Engine-side authenticator ensuring callers cannot forge or replay PracticeRecords."""

    def __init__(self, secret_seed: str = "clunity_ref_v1_authority") -> None:
        self._secret = secret_seed.encode("utf-8")
        self._counter = 0
        self._issued: Dict[str, PracticeRecord] = {}
        self._consumed: set[str] = set()

    def _sign(self, public_payload: Dict[str, Any]) -> str:
        msg = canonical_json_dumps(public_payload).encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def issue(
        self,
        *,
        graph_version: int,
        tick_idx: int,
        live_step_seq: int,
        target_id: str,
        request_kind: str,
        request_payload: Mapping[str, Any],
        source_id: str,
        observed_value: Any,
        delivery_ok: bool,
        actual_cost_ops: int,
        feedback_scalars: int = 1,
        feedback_bits: int = 32,
    ) -> PracticeRecord:
        self._counter += 1
        uid = f"rcpt_{self._counter:06d}"
        req_tuple = tuple(sorted((str(k), v) for k, v in request_payload.items()))
        draft = PracticeRecord(
            receipt_uid=uid,
            graph_version=require_nonneg_int(graph_version, "graph_version"),
            tick_idx=require_nonneg_int(tick_idx, "tick_idx"),
            live_step_seq=require_nonneg_int(live_step_seq, "live_step_seq"),
            target_id=str(target_id),
            request_kind=str(request_kind),
            request_payload=req_tuple,
            source_id=str(source_id),
            observed_value=observed_value,
            delivery_ok=bool(delivery_ok),
            actual_cost_ops=require_nonneg_int(actual_cost_ops, "actual_cost_ops"),
            feedback_scalars=require_nonneg_int(feedback_scalars, "feedback_scalars"),
            feedback_bits=require_nonneg_int(feedback_bits, "feedback_bits"),
            auth_tag="",
        )
        tag = self._sign(draft.public_view())
        rec = PracticeRecord(
            receipt_uid=draft.receipt_uid,
            graph_version=draft.graph_version,
            tick_idx=draft.tick_idx,
            live_step_seq=draft.live_step_seq,
            target_id=draft.target_id,
            request_kind=draft.request_kind,
            request_payload=draft.request_payload,
            source_id=draft.source_id,
            observed_value=draft.observed_value,
            delivery_ok=draft.delivery_ok,
            actual_cost_ops=draft.actual_cost_ops,
            feedback_scalars=draft.feedback_scalars,
            feedback_bits=draft.feedback_bits,
            auth_tag=tag,
        )
        self._issued[uid] = rec
        return rec

    def verify_record(
        self,
        rec: PracticeRecord,
        *,
        expected_graph_version: int,
        expected_live_step_seq: Optional[int] = None,
        require_unconsumed: bool = True,
    ) -> Tuple[bool, str]:
        if rec.receipt_uid not in self._issued:
            return False, "RECEIPT_UNKNOWN_UNREGISTERED"
        stored = self._issued[rec.receipt_uid]
        if stored != rec:
            return False, "RECEIPT_TAMPERED_PAYLOAD"
        if self._sign(rec.public_view()) != rec.auth_tag:
            return False, "RECEIPT_AUTH_TAG_INVALID"
        if require_unconsumed and rec.receipt_uid in self._consumed:
            return False, "RECEIPT_ALREADY_CONSUMED"
        if rec.graph_version != expected_graph_version:
            return False, "RECEIPT_VERSION_STALE"
        if expected_live_step_seq is not None and rec.live_step_seq != expected_live_step_seq:
            return False, "RECEIPT_STEP_SEQ_STALE"
        return True, "OK"

    def consume(self, receipt_uids: Sequence[str]) -> None:
        for uid in receipt_uids:
            self._consumed.add(uid)

    def is_consumed(self, receipt_uid: str) -> bool:
        return receipt_uid in self._consumed

    def all_records(self) -> Tuple[PracticeRecord, ...]:
        return tuple(self._issued[k] for k in sorted(self._issued.keys()))


# ---------------------------------------------------------------------------
# Unaggregated Raw Resource Ledger (Section 8)
# ---------------------------------------------------------------------------

@dataclass
class ResourceLedger:
    """Records raw unaggregated resource counters before applying any price schedule."""

    external_calls: int = 0
    feedback_scalars: int = 0
    feedback_bits: int = 0
    physical_nodes: int = 0
    distinguishable_states_per_node: Dict[str, int] = field(default_factory=dict)
    rule_bytes: int = 0
    per_tick_ops: int = 0
    cross_edge_transfers: int = 0
    cross_edge_bits: int = 0
    feedback_traffic_bits: int = 0
    structure_search_ops: int = 0
    verification_ops: int = 0
    handoff_ops: int = 0
    digest_ops: int = 0
    rejected_or_pending_probe_ops: int = 0

    def snapshot_graph_footprint(self, gp: GraphProgram) -> None:
        self.physical_nodes = len(gp.node_ids())
        self.distinguishable_states_per_node = {
            nid: gp.node_program(nid).num_buckets for nid in gp.node_ids()
        }
        self.rule_bytes = gp.total_rule_bytes()

    def total_priced_cost(self, prices: Mapping[str, int]) -> int:
        raw = self.to_json()
        total = 0
        for key, weight in sorted(prices.items()):
            w = require_nonneg_int(weight, f"price[{key}]")
            v = raw.get(key, 0)
            if isinstance(v, int):
                total += w * v
        return total

    def to_json(self) -> Dict[str, Any]:
        return {
            "cross_edge_bits": self.cross_edge_bits,
            "cross_edge_transfers": self.cross_edge_transfers,
            "digest_ops": self.digest_ops,
            "distinguishable_states_per_node": dict(sorted(self.distinguishable_states_per_node.items())),
            "external_calls": self.external_calls,
            "feedback_bits": self.feedback_bits,
            "feedback_scalars": self.feedback_scalars,
            "feedback_traffic_bits": self.feedback_traffic_bits,
            "handoff_ops": self.handoff_ops,
            "per_tick_ops": self.per_tick_ops,
            "physical_nodes": self.physical_nodes,
            "rejected_or_pending_probe_ops": self.rejected_or_pending_probe_ops,
            "rule_bytes": self.rule_bytes,
            "structure_search_ops": self.structure_search_ops,
            "verification_ops": self.verification_ops,
        }


# ---------------------------------------------------------------------------
# Entrypoint Return Types (Section 1: revise & check_and_commit)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Proposal:
    """Candidate structural/numeric revision bound to base version, receipts, and snapshot seq."""

    proposal_id: str
    base_version: int
    base_live_step_seq: int
    target_nodes: Tuple[str, ...]
    revision_kind: str  # "LOCAL_PARAM" | "LOCAL_FACTOR_RULE" | "REFINE_OR_ROTATE" | "MITOSIS_SPLIT" | "SWITCH_OUT_EDGE" | "FUSE"
    candidate_graph: GraphProgram
    candidate_provenance: StructuralProvenance
    new_contracts: Tuple[TaskContract, ...]
    receipt_uids: Tuple[str, ...]
    # Map old_concrete_state_tuple -> dict(new_node_id -> new_bucket) for candidate transition verification
    state_migration_map: Tuple[Tuple[Tuple[int, ...], Tuple[Tuple[str, int], ...]], ...]
    # Optional coarse-to-fine refinement fiber map:
    # old_concrete_state -> tuple of candidate target bucket-dicts ((node_id, bucket), ...)
    state_refinement_map: Tuple[
        Tuple[Tuple[int, ...], Tuple[Tuple[Tuple[str, int], ...], ...]],
        ...,
    ] = ()
    # Optional delayed buffer migration: sender_id -> ((field, val), ...) or None
    delayed_migration: Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...] = ()
    # Optional per-concrete-state delayed buffer migration for ambiguous-delayed handoff checking
    state_delayed_migration_map: Tuple[
        Tuple[Tuple[int, ...], Tuple[Tuple[str, Optional[Tuple[Tuple[str, Any], ...]]], ...]],
        ...,
    ] = ()
    # Optional authenticated receiver-switch contract migration (SWITCH_OUT_EDGE ONLY):
    # (contract_id, old_receiver_id, new_receiver_id, new_field_name)
    receiver_switch_migrations: Tuple[Tuple[str, str, str, str], ...] = ()
    # Optional proof-reuse claim: factor_name whose proof is claimed reusable (verified by Gate 1!)
    reused_factor_proofs: Tuple[str, ...] = ()
    # Explicit rationale/tags (e.g. "CAPACITY_FORCED" vs "MAINTENANCE_COST_SPLIT")
    split_reason: str = "NONE"

    def candidate_digest(self) -> str:
        return self.candidate_graph.graph_digest()


@dataclass(frozen=True)
class NeedProbe:
    """Returned by `revise` when environment must execute a billed distinguishing probe."""

    probe_id: str
    target_id: str
    probe_request: Tuple[Tuple[str, Any], ...]
    estimated_cost: int
    remaining_candidates: int
    expected_worst_case_split: int
    reason: str


@dataclass(frozen=True)
class Unknown:
    """Returned by `revise` when budget exhausted or remaining ambiguity cannot be eliminated."""

    reason: str
    remaining_candidates: int
    budget_spent: int


@dataclass(frozen=True)
class Infeasible:
    """Returned by `revise` with an independently replayable obstruction witness & declared scope."""

    scope: str
    reason: str
    witness: Dict[str, Any]


ReviseResult = Union[Proposal, NeedProbe, Unknown, Infeasible]


@dataclass(frozen=True)
class Committed:
    version_next: int
    snapshot_next: LiveSnapshot
    reused_proofs_verified: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Rejected:
    reason: str
    gate: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Stale:
    reason: str
    expected_version: int
    actual_version: int
    expected_step_seq: int
    actual_step_seq: int


CommitResult = Union[Committed, Rejected, Stale]
