"""CLUnity v2 Core Types, Deterministic Exact-Integer Bipolar Algebra, and 5-Authority Data Model.

Separates:
  - Principal relation graph (`A -> B`, stored as `principal_focus[A] = B` in `LiveSnapshotV2`)
  - Resolved data-flow transport plan (`B ~> A`, producer ~> consumer with stable `channel_id`)
  - 3-part deliverable JSONs (`GraphProgramV2`, `LiveSnapshotV2`, `StructuralProvenanceV2`)
  - Oracle-signed `PracticeReceiptV2` and pure-integer `ResourceLedgerV2`.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


class _AbsentType:
    """Sentinel representing an absent optional port/message payload (distinct from explicit zero)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "ABSENT"


ABSENT = _AbsentType()


def require_exact_int(val: Any, name: str = "value") -> int:
    """Rejects floats, bools, NaN/Inf, and non-integers."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{name} must be an exact int (no bool/float), got {type(val).__name__}: {val!r}")
    return val


def require_nonneg_int(val: Any, name: str = "value") -> int:
    v = require_exact_int(val, name)
    if v < 0:
        raise ValueError(f"{name} must be >= 0, got {v}")
    return v


def assert_no_floats(obj: Any, path: str = "root") -> None:
    """Recursively verifies zero floats or bools in serialized payloads (only exact int/str/list/dict/None)."""
    if obj is None or isinstance(obj, str):
        return
    if isinstance(obj, bool):
        raise TypeError(f"Bool forbidden in canonical JSON at {path}; use 0/1 int")
    if isinstance(obj, float):
        raise TypeError(f"Float forbidden in pure-integer CLUnity v2 JSON at {path}: {obj!r}")
    if isinstance(obj, int):
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_floats(item, f"{path}[{idx}]")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key must be str at {path}: {k!r}")
            assert_no_floats(v, f"{path}.{k}")
        return
    raise TypeError(f"Unserializable type at {path}: {type(obj).__name__}")


def canonical_json_dumps(obj: Any) -> str:
    """Deterministic UTF-8 canonical JSON serializer forbidding floats and unstable ordering."""
    assert_no_floats(obj)
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Pure Integer Bipolar Algebra
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Bipolar:
    """Dual-pole non-negative integer effect (P, N)."""

    pos: int
    neg: int

    def __post_init__(self) -> None:
        require_nonneg_int(self.pos, "Bipolar.pos")
        require_nonneg_int(self.neg, "Bipolar.neg")

    @property
    def net(self) -> int:
        return self.pos - self.neg

    @property
    def stress(self) -> int:
        return self.pos if self.pos <= self.neg else self.neg

    def add(self, other: Bipolar) -> Bipolar:
        return Bipolar(self.pos + other.pos, self.neg + other.neg)

    def mul(self, other: Bipolar) -> Bipolar:
        # (a, b) x (p, n) = (a*p + b*n, a*n + b*p)
        return Bipolar(
            self.pos * other.pos + self.neg * other.neg,
            self.pos * other.neg + self.neg * other.pos,
        )

    def to_json(self) -> List[int]:
        return [self.pos, self.neg]

    @staticmethod
    def from_json(d: Any) -> Bipolar:
        if not isinstance(d, (list, tuple)) or len(d) != 2:
            raise ValueError(f"Invalid Bipolar JSON: {d!r}")
        return Bipolar(require_nonneg_int(d[0], "pos"), require_nonneg_int(d[1], "neg"))


BIPOLAR_ZERO = Bipolar(0, 0)


def encode_payload_val(val: Any) -> Any:
    if val is ABSENT:
        return {"__absent__": 1}
    if isinstance(val, Bipolar):
        return {"__bipolar__": [val.pos, val.neg]}
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        return val
    if isinstance(val, (list, tuple)):
        return [encode_payload_val(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): encode_payload_val(v) for k, v in sorted(val.items())}
    raise TypeError(f"Cannot JSON-encode payload value: {type(val).__name__}: {val!r}")


def decode_payload_val(raw: Any) -> Any:
    if isinstance(raw, Mapping):
        if raw.get("__absent__") == 1 and len(raw) == 1:
            return ABSENT
        if "__bipolar__" in raw and len(raw) == 1:
            return Bipolar.from_json(raw["__bipolar__"])
        return {str(k): decode_payload_val(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return [decode_payload_val(x) for x in raw]
    return raw


# ---------------------------------------------------------------------------
# Port Specs, Projections π, Input Conditions /~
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
    stress_cap: Optional[int] = None
    max_pole_cap: Optional[int] = None
    accepts_external: bool = True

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
            "accepts_external": 1 if self.accepts_external else 0,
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
            accepts_external=require_exact_int(d.get("accepts_external", 1), "accepts_external") != 0,
        )


@dataclass(frozen=True)
class ProjectionRule:
    """Pure-data deterministic exit readout rule π_{A,k}(z)."""

    field_name: str
    op: str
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
    """Declarative finite condition classifier mapping an input slot value to an integer class ID."""

    slot_id: str
    op: str  # "presence" | "net_mod" | "net_map" | "pos_mod" | "stress_ge" | "bipolar_eq_zero" | "exact_net" | "net_ge"
    param: int = 2
    value_map: Tuple[Tuple[int, int], ...] = ()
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

    def classify(self, val: Any) -> int:
        if val is ABSENT:
            if self.op == "presence":
                return 0
            return self.absent_class
        if self.op == "presence":
            return 1
        if isinstance(val, Bipolar):
            nv = val.net
            pv = val.pos
            sv = val.stress
            is_zero = val.pos == 0 and val.neg == 0
        else:
            nv = require_exact_int(val, f"cond.{self.slot_id}")
            pv = nv if nv >= 0 else 0
            sv = 0
            is_zero = nv == 0

        if self.op == "net_mod":
            return nv % self.param
        if self.op == "pos_mod":
            return pv % self.param
        if self.op == "stress_ge":
            return 1 if sv >= self.param else 0
        if self.op == "bipolar_eq_zero":
            return 1 if is_zero else 0
        if self.op == "exact_net":
            return nv
        if self.op == "net_ge":
            return 1 if nv >= self.param else 0
        if self.op == "net_map":
            m = dict(self.value_map)
            return m.get(nv, self.default_class)
        raise ValueError(f"Unhandled InputCondSpec.op: {self.op!r}")

    def reachable_classes(
        self,
        port: Optional[PortSpec],
        post_confluence_pole_env: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[Tuple[int, ...]], Optional[str]]:
        if port is None:
            return (self.absent_class if self.op != "presence" else 0,), None

        classes: set[int] = set()
        if port.optional:
            if port.absent_behavior == "keep_absent":
                classes.add(self.absent_class if self.op != "presence" else 0)
            elif port.absent_behavior == "zero":
                classes.add(self.classify(BIPOLAR_ZERO if port.kind == "bipolar" else 0))
            elif port.absent_behavior == "default_bipolar":
                classes.add(self.classify(port.default_bipolar))

        if self.op == "presence":
            classes.add(1)
            return tuple(sorted(classes)), None
        if self.op in ("net_mod", "pos_mod"):
            classes.update(range(self.param))
            return tuple(sorted(classes)), None
        if self.op in ("stress_ge", "bipolar_eq_zero", "net_ge"):
            classes.update((0, 1))
            return tuple(sorted(classes)), None
        if self.op == "net_map":
            classes.update(v for _, v in self.value_map)
            classes.add(self.default_class)
            return tuple(sorted(classes)), None
        if self.op == "exact_net":
            if post_confluence_pole_env is not None:
                lo_n, hi_n = post_confluence_pole_env
            elif port.kind == "scalar":
                lo_n, hi_n = port.min_val, port.max_val
            else:
                if port.max_val > 1024 and port.max_pole_cap is None:
                    return None, f"UNBOUNDED_EXACT_NET:{self.slot_id}:max_val={port.max_val}"
                cap = port.max_pole_cap if port.max_pole_cap is not None else port.max_val
                lo_n, hi_n = -cap, cap
            if hi_n - lo_n > 2048:
                return None, f"EXACT_NET_SPAN_TOO_LARGE:{self.slot_id}:{hi_n - lo_n}"
            classes.update(range(lo_n, hi_n + 1))
            return tuple(sorted(classes)), None
        return None, f"UNSUPPORTED_COND:{self.op}"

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
            value_map=tuple((require_exact_int(k, "vk"), require_exact_int(v, "vv")) for k, v in d["value_map"]),
            absent_class=require_exact_int(d["absent_class"], "absent_class"),
            default_class=require_exact_int(d["default_class"], "default_class"),
            cond_cost=require_nonneg_int(d["cond_cost"], "cond_cost"),
        )


# ---------------------------------------------------------------------------
# Node Program, Factored Tables, Fixed-Point Certs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransitionEntry:
    q: int
    action: str
    cond_tuple: Tuple[int, ...]
    q_next: int

    def __post_init__(self) -> None:
        require_nonneg_int(self.q, "TransitionEntry.q")
        require_nonneg_int(self.q_next, "TransitionEntry.q_next")
        for c in self.cond_tuple:
            require_exact_int(c, "TransitionEntry.cond")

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
            cond_tuple=tuple(require_exact_int(c, "cond") for c in d["cond"]),
            q_next=require_nonneg_int(d["q_next"], "q_next"),
        )


@dataclass(frozen=True)
class FactorTransitionEntry:
    local_val: int
    action: str
    dep_cond_tuple: Tuple[int, ...]
    ext_cond_tuple: Tuple[int, ...]
    local_next: int

    def to_json(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "dep_cond": list(self.dep_cond_tuple),
            "ext_cond": list(self.ext_cond_tuple),
            "local_next": self.local_next,
            "local_val": self.local_val,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FactorTransitionEntry:
        return FactorTransitionEntry(
            local_val=require_nonneg_int(d["local_val"], "local_val"),
            action=str(d["action"]),
            dep_cond_tuple=tuple(require_exact_int(c, "dep_cond") for c in d["dep_cond"]),
            ext_cond_tuple=tuple(require_exact_int(c, "ext_cond") for c in d["ext_cond"]),
            local_next=require_nonneg_int(d["local_next"], "local_next"),
        )


@dataclass(frozen=True)
class FactorRule:
    """Separately compiled & stored local factor rule."""

    factor_name: str
    domain_size: int
    dep_factors: Tuple[str, ...]
    dep_cond_tables: Tuple[Tuple[int, ...], ...]
    ext_cond_indices: Tuple[int, ...]
    transitions: Tuple[FactorTransitionEntry, ...]

    def __post_init__(self) -> None:
        require_nonneg_int(self.domain_size, "FactorRule.domain_size")
        if self.domain_size < 1:
            raise ValueError("domain_size must be >= 1")
        if len(self.dep_factors) != len(self.dep_cond_tables):
            raise ValueError("dep_factors and dep_cond_tables length mismatch")

    def transition_map(self) -> Dict[Tuple[int, str, Tuple[int, ...], Tuple[int, ...]], int]:
        return {
            (e.local_val, e.action, e.dep_cond_tuple, e.ext_cond_tuple): e.local_next
            for e in self.transitions
        }

    def to_json(self) -> Dict[str, Any]:
        return {
            "dep_cond_tables": [list(t) for t in self.dep_cond_tables],
            "dep_factors": list(self.dep_factors),
            "domain_size": self.domain_size,
            "ext_cond_indices": list(self.ext_cond_indices),
            "factor_name": self.factor_name,
            "transitions": [
                e.to_json()
                for e in sorted(self.transitions, key=lambda x: (x.local_val, x.action, x.dep_cond_tuple, x.ext_cond_tuple))
            ],
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FactorRule:
        return FactorRule(
            factor_name=str(d["factor_name"]),
            domain_size=require_nonneg_int(d["domain_size"], "domain_size"),
            dep_factors=tuple(str(x) for x in d["dep_factors"]),
            dep_cond_tables=tuple(tuple(require_exact_int(v, "dct") for v in t) for t in d["dep_cond_tables"]),
            ext_cond_indices=tuple(require_nonneg_int(i, "eci") for i in d["ext_cond_indices"]),
            transitions=tuple(FactorTransitionEntry.from_json(e) for e in d["transitions"]),
        )


@dataclass(frozen=True)
class FactoredTransitionProgram:
    factors: Tuple[FactorRule, ...]

    def decode(self, q: int) -> Dict[str, int]:
        rem = q
        out: Dict[str, int] = {}
        for f in reversed(self.factors):
            out[f.factor_name] = rem % f.domain_size
            rem //= f.domain_size
        return out

    def encode(self, vals: Mapping[str, int]) -> int:
        q = 0
        for f in self.factors:
            q = q * f.domain_size + vals[f.factor_name]
        return q

    def verify_radix_bijection(self, num_buckets: int) -> None:
        prod = 1
        for f in self.factors:
            prod *= f.domain_size
        if prod != num_buckets:
            raise ValueError(f"Factored product {prod} != num_buckets {num_buckets}")

    def to_json(self) -> Dict[str, Any]:
        return {"factors": [f.to_json() for f in self.factors]}

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FactoredTransitionProgram:
        return FactoredTransitionProgram(factors=tuple(FactorRule.from_json(x) for x in d["factors"]))


@dataclass(frozen=True)
class FixedPointCert:
    """Replayable fixed-point skip certificate bound to full program digest, bucket, action, and inputs."""

    program_digest: str
    q: int
    action: str
    expected_inputs_digest: str
    expected_poles: Bipolar
    expected_stress: int
    expected_public_fields: Tuple[Tuple[str, Any], ...]

    def to_json(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "expected_inputs_digest": self.expected_inputs_digest,
            "expected_poles": self.expected_poles.to_json(),
            "expected_public_fields": [[k, encode_payload_val(v)] for k, v in self.expected_public_fields],
            "expected_stress": self.expected_stress,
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
            expected_public_fields=tuple((str(k), decode_payload_val(v)) for k, v in d["expected_public_fields"]),
        )


@dataclass(frozen=True)
class NodeProgram:
    """Versioned node program (Part 1 deliverable): evaluates poles, stress, all declared public fields, and T."""

    program_id: str
    version: int
    num_buckets: int
    capacity_limit: int
    init_bucket: int
    actions: Tuple[str, ...]
    input_ports: Tuple[PortSpec, ...]
    bias: Tuple[Bipolar, ...]
    weights: Tuple[Tuple[Bipolar, ...], ...]
    input_conds: Tuple[InputCondSpec, ...]
    transitions: Tuple[TransitionEntry, ...]
    output_fields: Tuple[ProjectionRule, ...]
    factored_transition: Optional[FactoredTransitionProgram] = None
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
            raise ValueError(f"init_bucket {self.init_bucket} out of range")
        if len(self.bias) != self.num_buckets or len(self.weights) != self.num_buckets:
            raise ValueError("bias/weights length mismatch with num_buckets")
        n_in = len(self.input_ports)
        for q, row in enumerate(self.weights):
            if len(row) != n_in:
                raise ValueError(f"weights[{q}] length mismatch with input_ports")
        if self.factored_transition is not None:
            self.factored_transition.verify_radix_bijection(self.num_buckets)
            if self.transitions:
                raise ValueError("Specify EITHER flat transitions OR factored_transition")
        else:
            seen_t: set[Tuple[int, str, Tuple[int, ...]]] = set()
            for e in self.transitions:
                if not (0 <= e.q < self.num_buckets) or not (0 <= e.q_next < self.num_buckets):
                    raise ValueError(f"Transition bucket out of range: {e}")
                if len(e.cond_tuple) != len(self.input_conds):
                    raise ValueError(f"Transition cond_tuple length mismatch: {e}")
                key = (e.q, e.action, e.cond_tuple)
                if key in seen_t:
                    raise ValueError(f"Duplicate transition key {key}")
                seen_t.add(key)

    def output_field_map(self) -> Dict[str, ProjectionRule]:
        return {r.field_name: r for r in self.output_fields}

    def transition_map(self) -> Dict[Tuple[int, str, Tuple[int, ...]], int]:
        return {(e.q, e.action, e.cond_tuple): e.q_next for e in self.transitions}

    def check_transition_completeness(
        self,
        slot_pole_envelopes: Optional[Mapping[str, Tuple[int, int]]] = None,
    ) -> Tuple[bool, str]:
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
                                    return False, f"MISSING_FACTORED_TRANSITION:{self.program_id}:{factor.factor_name}:lv={lv}:act={act}"
            return True, "OK"

        tmap = self.transition_map()
        cond_combos = list(itertools.product(*cond_domains)) if cond_domains else [()]
        for q in range(self.num_buckets):
            for act in self.actions:
                for ct in cond_combos:
                    if (q, act, ct) not in tmap:
                        return False, f"MISSING_TRANSITION:{self.program_id}:q={q}:act={act}:cond={ct}"
        return True, "OK"

    def core_semantic_json(self) -> Dict[str, Any]:
        return {
            "actions": list(self.actions),
            "bias": [b.to_json() for b in self.bias],
            "capacity_limit": self.capacity_limit,
            "factored_transition": None if self.factored_transition is None else self.factored_transition.to_json(),
            "init_bucket": self.init_bucket,
            "input_conds": [c.to_json() for c in self.input_conds],
            "input_ports": [p.to_json() for p in self.input_ports],
            "num_buckets": self.num_buckets,
            "output_fields": [r.to_json() for r in self.output_fields],
            "program_id": self.program_id,
            "transitions": [e.to_json() for e in sorted(self.transitions, key=lambda x: (x.q, x.action, x.cond_tuple))],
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

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> NodeProgram:
        np_obj = NodeProgram(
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
            transitions=tuple(TransitionEntry.from_json(t) for t in d["transitions"]),
            output_fields=tuple(ProjectionRule.from_json(r) for r in d["output_fields"]),
            factored_transition=None if d.get("factored_transition") is None else FactoredTransitionProgram.from_json(d["factored_transition"]),
            fixed_point_certs=tuple(FixedPointCert.from_json(c) for c in d.get("fixed_point_certs", ())),
        )
        if "semantic_digest" in d and d["semantic_digest"] != np_obj.semantic_digest():
            raise ValueError("NodeProgram semantic_digest mismatch on reload")
        return np_obj


# ---------------------------------------------------------------------------
# v2 Principal Candidate Relations, Delivery Contracts, Transport & Snapshots
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldRoute:
    """Maps a source output/public field to a consumer's target input slot."""

    output_field: str
    target_slot: str

    def to_json(self) -> Dict[str, Any]:
        return {"output_field": self.output_field, "target_slot": self.target_slot}

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> FieldRoute:
        return FieldRoute(output_field=str(d["output_field"]), target_slot=str(d["target_slot"]))


@dataclass(frozen=True)
class CandidateRelation:
    """E_t(A): one permitted principal option target B for node A, with task scope and B ~> A transport rules.

    Notice: `owner_node -> target_id` in the principal relation graph resolves to data flow `target_id ~> owner_node`!
    Optional `action_channel_id` authorizes A ~> target_id pushback actions under a separate contract.
    """

    owner_node: str
    target_id: str
    task_scope: str
    channel_id: str
    permitted_routes: Tuple[FieldRoute, ...]
    delay: int = 0
    target_is_external: bool = False
    action_channel_id: Optional[str] = None
    init_payload: Optional[Tuple[Tuple[str, Any], ...]] = None

    def __post_init__(self) -> None:
        if self.delay not in (0, 1):
            raise ValueError(f"CandidateRelation.delay must be 0 or 1, got {self.delay}")
        if not self.channel_id:
            raise ValueError("CandidateRelation.channel_id must be non-empty")

    def to_json(self) -> Dict[str, Any]:
        return {
            "action_channel_id": self.action_channel_id,
            "channel_id": self.channel_id,
            "delay": self.delay,
            "init_payload": None if self.init_payload is None else [[k, encode_payload_val(v)] for k, v in self.init_payload],
            "owner_node": self.owner_node,
            "permitted_routes": [r.to_json() for r in self.permitted_routes],
            "target_id": self.target_id,
            "target_is_external": 1 if self.target_is_external else 0,
            "task_scope": self.task_scope,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> CandidateRelation:
        ip = d.get("init_payload")
        return CandidateRelation(
            owner_node=str(d["owner_node"]),
            target_id=str(d["target_id"]),
            task_scope=str(d["task_scope"]),
            channel_id=str(d["channel_id"]),
            permitted_routes=tuple(FieldRoute.from_json(r) for r in d["permitted_routes"]),
            delay=require_nonneg_int(d["delay"], "delay"),
            target_is_external=require_exact_int(d["target_is_external"], "target_is_external") != 0,
            action_channel_id=None if d.get("action_channel_id") is None else str(d["action_channel_id"]),
            init_payload=None if ip is None else tuple((str(k), decode_payload_val(v)) for k, v in ip),
        )


@dataclass(frozen=True)
class DeliveryContract:
    """Explicit static contract (fixed delivery to task receiver, ordinary input channel, or authorized action)."""

    channel_id: str
    source_id: str
    destination: str
    field_routes: Tuple[FieldRoute, ...]
    delay: int = 0
    contract_kind: str = "fixed_delivery"  # "fixed_delivery" | "ordinary_input" | "authorized_action"
    init_payload: Optional[Tuple[Tuple[str, Any], ...]] = None
    task_scope: str = "default"
    immutable_old: bool = False

    def __post_init__(self) -> None:
        if self.delay not in (0, 1):
            raise ValueError(f"DeliveryContract.delay must be 0 or 1, got {self.delay}")
        if self.contract_kind not in ("fixed_delivery", "ordinary_input", "authorized_action"):
            raise ValueError(f"Invalid contract_kind: {self.contract_kind!r}")
        if not self.channel_id:
            raise ValueError("DeliveryContract.channel_id must be non-empty")

    def to_json(self) -> Dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "contract_kind": self.contract_kind,
            "delay": self.delay,
            "destination": self.destination,
            "field_routes": [r.to_json() for r in self.field_routes],
            "immutable_old": 1 if self.immutable_old else 0,
            "init_payload": None if self.init_payload is None else [[k, encode_payload_val(v)] for k, v in self.init_payload],
            "source_id": self.source_id,
            "task_scope": self.task_scope,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> DeliveryContract:
        ip = d.get("init_payload")
        return DeliveryContract(
            channel_id=str(d["channel_id"]),
            source_id=str(d["source_id"]),
            destination=str(d["destination"]),
            field_routes=tuple(FieldRoute.from_json(r) for r in d["field_routes"]),
            delay=require_nonneg_int(d["delay"], "delay"),
            contract_kind=str(d["contract_kind"]),
            init_payload=None if ip is None else tuple((str(k), decode_payload_val(v)) for k, v in ip),
            task_scope=str(d.get("task_scope", "default")),
            immutable_old=require_exact_int(d.get("immutable_old", 0), "immutable_old") != 0,
        )


@dataclass(frozen=True)
class ReceiverSpec:
    """External receiver OR registered external environment principal object."""

    receiver_id: str
    ports: Tuple[PortSpec, ...]
    is_registered_env_object: bool = False
    readable_fields: Tuple[str, ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {
            "is_registered_env_object": 1 if self.is_registered_env_object else 0,
            "ports": [p.to_json() for p in self.ports],
            "readable_fields": list(self.readable_fields),
            "receiver_id": self.receiver_id,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> ReceiverSpec:
        return ReceiverSpec(
            receiver_id=str(d["receiver_id"]),
            ports=tuple(PortSpec.from_json(p) for p in d["ports"]),
            is_registered_env_object=require_exact_int(d.get("is_registered_env_object", 0), "is_registered_env_object") != 0,
            readable_fields=tuple(str(f) for f in d.get("readable_fields", ())),
        )


@dataclass(frozen=True)
class CertifiedZeroTickCycle:
    """Explicit convergence certificate when actual zero-tick data flow contains a cycle."""

    component_id: str
    member_nodes: Tuple[str, ...]
    eval_order: Tuple[str, ...]
    max_substeps: int
    init_edge_values: Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...]
    verified_unique_convergence: bool = True

    def __post_init__(self) -> None:
        require_nonneg_int(self.max_substeps, "max_substeps")
        if not self.member_nodes or set(self.eval_order) != set(self.member_nodes):
            raise ValueError("eval_order must match member_nodes")

    def to_json(self) -> Dict[str, Any]:
        return {
            "component_id": self.component_id,
            "eval_order": list(self.eval_order),
            "init_edge_values": [[cid, [[k, encode_payload_val(v)] for k, v in pl]] for cid, pl in self.init_edge_values],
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
            init_edge_values=tuple((str(cid), tuple((str(k), decode_payload_val(v)) for k, v in pl)) for cid, pl in d["init_edge_values"]),
            verified_unique_convergence=require_exact_int(d["verified_unique_convergence"], "verified") != 0,
        )


@dataclass(frozen=True)
class CompositeInterface:
    """Boundary contract for a composite CLUnity wrapper holding at most one outer principal selection."""

    composite_id: str
    child_nodes: Tuple[str, ...]
    outer_candidate_relations: Tuple[CandidateRelation, ...]
    outer_contracts: Tuple[DeliveryContract, ...]
    justification_note: str = ""

    def to_json(self) -> Dict[str, Any]:
        return {
            "child_nodes": list(self.child_nodes),
            "composite_id": self.composite_id,
            "justification_note": self.justification_note,
            "outer_candidate_relations": [c.to_json() for c in self.outer_candidate_relations],
            "outer_contracts": [c.to_json() for c in self.outer_contracts],
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> CompositeInterface:
        return CompositeInterface(
            composite_id=str(d["composite_id"]),
            child_nodes=tuple(str(n) for n in d["child_nodes"]),
            outer_candidate_relations=tuple(CandidateRelation.from_json(c) for c in d["outer_candidate_relations"]),
            outer_contracts=tuple(DeliveryContract.from_json(c) for c in d["outer_contracts"]),
            justification_note=str(d.get("justification_note", "")),
        )


@dataclass(frozen=True)
class GraphProgramV2:
    """Part 1 deliverable: static programs, candidate relation rules E_t, delivery contracts, receivers & certs."""

    format_version: int
    graph_version: int
    programs: Tuple[NodeProgram, ...]
    node_to_program: Tuple[Tuple[str, str], ...]
    candidate_relations: Tuple[CandidateRelation, ...]
    delivery_contracts: Tuple[DeliveryContract, ...]
    receivers: Tuple[ReceiverSpec, ...]
    certified_cycles: Tuple[CertifiedZeroTickCycle, ...] = ()
    composite_interface: Optional[CompositeInterface] = None
    legacy_undetermined_focus_note: Optional[str] = None

    def __post_init__(self) -> None:
        if self.format_version != 2:
            raise ValueError(f"GraphProgramV2 requires format_version=2, got {self.format_version}")
        require_nonneg_int(self.graph_version, "graph_version")
        pmap = {p.program_id: p for p in self.programs}
        for nid, pid in self.node_to_program:
            if pid not in pmap:
                raise KeyError(f"Node {nid!r} references missing program_id {pid!r}")
        cids: set[str] = set()
        for cr in self.candidate_relations:
            if cr.channel_id in cids:
                raise ValueError(f"Duplicate channel_id {cr.channel_id!r}")
            cids.add(cr.channel_id)
        for dc in self.delivery_contracts:
            if dc.channel_id in cids:
                raise ValueError(f"Duplicate channel_id {dc.channel_id!r}")
            cids.add(dc.channel_id)

    def node_ids(self) -> Tuple[str, ...]:
        return tuple(nid for nid, _ in self.node_to_program)

    def node_program(self, node_id: str) -> NodeProgram:
        pmap = {p.program_id: p for p in self.programs}
        for nid, pid in self.node_to_program:
            if nid == node_id:
                return pmap[pid]
        raise KeyError(f"Unknown node_id {node_id!r}")

    def receiver_map(self) -> Dict[str, ReceiverSpec]:
        return {r.receiver_id: r for r in self.receivers}

    def candidates_for(self, owner_node: str) -> Dict[str, CandidateRelation]:
        return {cr.target_id: cr for cr in self.candidate_relations if cr.owner_node == owner_node}

    def contract_map(self) -> Dict[str, DeliveryContract]:
        return {dc.channel_id: dc for dc in self.delivery_contracts}

    def semantic_digest(self) -> str:
        payload = {
            "candidate_relations": [c.to_json() for c in sorted(self.candidate_relations, key=lambda x: (x.owner_node, x.channel_id))],
            "certified_cycles": [c.to_json() for c in sorted(self.certified_cycles, key=lambda x: x.component_id)],
            "composite_interface": None if self.composite_interface is None else self.composite_interface.to_json(),
            "delivery_contracts": [d.to_json() for d in sorted(self.delivery_contracts, key=lambda x: x.channel_id)],
            "format_version": self.format_version,
            "graph_version": self.graph_version,
            "legacy_undetermined_focus_note": self.legacy_undetermined_focus_note,
            "node_to_program": [[nid, pid] for nid, pid in sorted(self.node_to_program, key=lambda x: x[0])],
            "programs": [p.to_json() for p in sorted(self.programs, key=lambda x: x.program_id)],
            "receivers": [r.to_json() for r in sorted(self.receivers, key=lambda x: x.receiver_id)],
        }
        return canonical_sha256(payload)

    def to_json(self) -> Dict[str, Any]:
        return {
            "candidate_relations": [c.to_json() for c in sorted(self.candidate_relations, key=lambda x: (x.owner_node, x.channel_id))],
            "certified_cycles": [c.to_json() for c in sorted(self.certified_cycles, key=lambda x: x.component_id)],
            "composite_interface": None if self.composite_interface is None else self.composite_interface.to_json(),
            "delivery_contracts": [d.to_json() for d in sorted(self.delivery_contracts, key=lambda x: x.channel_id)],
            "format_version": self.format_version,
            "graph_version": self.graph_version,
            "legacy_undetermined_focus_note": self.legacy_undetermined_focus_note,
            "node_to_program": [[nid, pid] for nid, pid in sorted(self.node_to_program, key=lambda x: x[0])],
            "programs": [p.to_json() for p in sorted(self.programs, key=lambda x: x.program_id)],
            "receivers": [r.to_json() for r in sorted(self.receivers, key=lambda x: x.receiver_id)],
            "semantic_digest": self.semantic_digest(),
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> GraphProgramV2:
        gp = GraphProgramV2(
            format_version=require_exact_int(d["format_version"], "format_version"),
            graph_version=require_nonneg_int(d["graph_version"], "graph_version"),
            programs=tuple(NodeProgram.from_json(p) for p in d["programs"]),
            node_to_program=tuple((str(nid), str(pid)) for nid, pid in d["node_to_program"]),
            candidate_relations=tuple(CandidateRelation.from_json(c) for c in d["candidate_relations"]),
            delivery_contracts=tuple(DeliveryContract.from_json(c) for c in d["delivery_contracts"]),
            receivers=tuple(ReceiverSpec.from_json(r) for r in d["receivers"]),
            certified_cycles=tuple(CertifiedZeroTickCycle.from_json(c) for c in d.get("certified_cycles", ())),
            composite_interface=None if d.get("composite_interface") is None else CompositeInterface.from_json(d["composite_interface"]),
            legacy_undetermined_focus_note=d.get("legacy_undetermined_focus_note"),
        )
        if "semantic_digest" in d and d["semantic_digest"] != gp.semantic_digest():
            raise ValueError("GraphProgramV2 semantic_digest mismatch")
        return gp


@dataclass(frozen=True)
class InFlightPacket:
    """1-tick delayed in-flight payload tracked strictly by channel_id, original_source, destination, and arrival_tick."""

    channel_id: str
    original_source: str
    destination: str
    emitted_version: int
    arrival_tick: int
    fields: Optional[Tuple[Tuple[str, Any], ...]]  # None == ABSENT

    def __post_init__(self) -> None:
        require_nonneg_int(self.emitted_version, "emitted_version")
        require_nonneg_int(self.arrival_tick, "arrival_tick")

    def field_dict(self) -> Optional[Dict[str, Any]]:
        return None if self.fields is None else dict(self.fields)

    def to_json(self) -> Dict[str, Any]:
        return {
            "arrival_tick": self.arrival_tick,
            "channel_id": self.channel_id,
            "destination": self.destination,
            "emitted_version": self.emitted_version,
            "fields": None if self.fields is None else [[k, encode_payload_val(v)] for k, v in self.fields],
            "original_source": self.original_source,
        }

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> InFlightPacket:
        raw_f = d["fields"]
        return InFlightPacket(
            channel_id=str(d["channel_id"]),
            original_source=str(d["original_source"]),
            destination=str(d["destination"]),
            emitted_version=require_nonneg_int(d["emitted_version"], "emitted_version"),
            arrival_tick=require_nonneg_int(d["arrival_tick"], "arrival_tick"),
            fields=None if raw_f is None else tuple((str(k), decode_payload_val(v)) for k, v in raw_f),
        )


@dataclass(frozen=True)
class LiveSnapshotV2:
    """Part 2 deliverable: single source of truth for live buckets, committed principal_focus m_t(A), and channel buffers."""

    graph_version: int
    tick_idx: int
    live_step_seq: int
    node_buckets: Tuple[Tuple[str, int], ...]
    principal_focus: Tuple[Tuple[str, Optional[str]], ...]
    channel_buffers: Tuple[InFlightPacket, ...]
    draining_packets: Tuple[InFlightPacket, ...] = ()

    def __post_init__(self) -> None:
        require_nonneg_int(self.graph_version, "graph_version")
        require_nonneg_int(self.tick_idx, "tick_idx")
        require_nonneg_int(self.live_step_seq, "live_step_seq")
        for _, b in self.node_buckets:
            require_nonneg_int(b, "cur_bucket")

    def bucket_map(self) -> Dict[str, int]:
        return dict(self.node_buckets)

    def focus_map(self) -> Dict[str, Optional[str]]:
        return dict(self.principal_focus)

    def buffer_map(self) -> Dict[str, InFlightPacket]:
        return {p.channel_id: p for p in self.channel_buffers}

    def to_json(self) -> Dict[str, Any]:
        body = {
            "channel_buffers": [p.to_json() for p in sorted(self.channel_buffers, key=lambda x: x.channel_id)],
            "draining_packets": [p.to_json() for p in sorted(self.draining_packets, key=lambda x: (x.channel_id, x.arrival_tick))],
            "format_version": 2,
            "graph_version": self.graph_version,
            "live_step_seq": self.live_step_seq,
            "node_buckets": [[nid, b] for nid, b in sorted(self.node_buckets, key=lambda x: x[0])],
            "principal_focus": [[nid, tgt] for nid, tgt in sorted(self.principal_focus, key=lambda x: x[0])],
            "tick_idx": self.tick_idx,
        }
        body["snapshot_digest"] = canonical_sha256(body)
        return body

    @staticmethod
    def from_json(d: Mapping[str, Any]) -> LiveSnapshotV2:
        if require_exact_int(d["format_version"], "format_version") != 2:
            raise ValueError("Unsupported LiveSnapshotV2 format_version")
        snap = LiveSnapshotV2(
            graph_version=require_nonneg_int(d["graph_version"], "graph_version"),
            tick_idx=require_nonneg_int(d["tick_idx"], "tick_idx"),
            live_step_seq=require_nonneg_int(d["live_step_seq"], "live_step_seq"),
            node_buckets=tuple((str(nid), require_nonneg_int(b, "b")) for nid, b in d["node_buckets"]),
            principal_focus=tuple((str(nid), None if tgt is None else str(tgt)) for nid, tgt in d["principal_focus"]),
            channel_buffers=tuple(InFlightPacket.from_json(p) for p in d["channel_buffers"]),
            draining_packets=tuple(InFlightPacket.from_json(p) for p in d.get("draining_packets", ())),
        )
        if "snapshot_digest" in d:
            expected = d["snapshot_digest"]
            raw = snap.to_json()
            if raw["snapshot_digest"] != expected:
                raise ValueError("LiveSnapshotV2 snapshot_digest mismatch")
        return snap


def make_initial_snapshot_v2(
    gp: GraphProgramV2,
    principal_focus: Optional[Mapping[str, Optional[str]]] = None,
) -> LiveSnapshotV2:
    buckets = tuple((nid, gp.node_program(nid).init_bucket) for nid in sorted(gp.node_ids()))
    fmap = {} if principal_focus is None else dict(principal_focus)
    focus = tuple((nid, fmap.get(nid, None)) for nid in sorted(gp.node_ids()))

    bufs: List[InFlightPacket] = []
    # Latch initial 1-tick payloads for delay==1 contracts and initially chosen delay==1 principal channels
    for dc in gp.delivery_contracts:
        if dc.delay == 1:
            bufs.append(
                InFlightPacket(
                    channel_id=dc.channel_id,
                    original_source=dc.source_id,
                    destination=dc.destination,
                    emitted_version=gp.graph_version,
                    arrival_tick=0,
                    fields=dc.init_payload,
                )
            )
    for nid, tgt in focus:
        if tgt is None:
            continue
        cr = gp.candidates_for(nid).get(tgt)
        if cr is not None and cr.delay == 1:
            bufs.append(
                InFlightPacket(
                    channel_id=cr.channel_id,
                    original_source=cr.target_id,
                    destination=cr.owner_node,
                    emitted_version=gp.graph_version,
                    arrival_tick=0,
                    fields=cr.init_payload,
                )
            )
    return LiveSnapshotV2(
        graph_version=gp.graph_version,
        tick_idx=0,
        live_step_seq=0,
        node_buckets=buckets,
        principal_focus=focus,
        channel_buffers=tuple(sorted(bufs, key=lambda x: x.channel_id)),
        draining_packets=(),
    )


# ---------------------------------------------------------------------------
# Runtime Frames, Receipts, Contracts, Provenance, Proposals, Ledger
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExternalFrameV2:
    actions: Mapping[str, str]
    external_inputs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    env_object_readings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    timed_events: Tuple[str, ...] = ()


@dataclass(frozen=True)
class DeliveredMessageV2:
    channel_id: str
    contract_kind: str
    sender_id: str
    receiver_id: str
    delay: int
    fields: Tuple[Tuple[str, Any], ...]
    bit_width_total: int

    def field_dict(self) -> Dict[str, Any]:
        return dict(self.fields)


@dataclass(frozen=True)
class NodeObservationV2:
    node_id: str
    principal_target: Optional[str]
    q_before: int
    q_next: int
    poles: Bipolar
    stress: int
    public_fields: Tuple[Tuple[str, Any], ...]
    used_fixed_point_skip: bool = False

    def public_dict(self) -> Dict[str, Any]:
        return dict(self.public_fields)


@dataclass(frozen=True)
class ReceiverObservationV2:
    receiver_id: str
    slot_values: Tuple[Tuple[str, Any], ...]
    slot_stresses: Tuple[Tuple[str, int], ...]
    overload_slots: Tuple[str, ...]

    def slot_dict(self) -> Dict[str, Any]:
        return dict(self.slot_values)


@dataclass(frozen=True)
class ContractCaseV2:
    case_id: str
    init_buckets: Tuple[Tuple[str, int], ...]
    action_sequence: Tuple[Union[str, Tuple[Tuple[str, str], ...]], ...]
    receiver_id: str
    field_name: str
    expected_sequence: Tuple[Any, ...]
    principal_focus: Optional[Tuple[Tuple[str, Optional[str]], ...]] = None
    external_inputs_seq: Tuple[Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...], ...] = ()
    env_readings_seq: Tuple[Tuple[Tuple[str, Tuple[Tuple[str, Any], ...]], ...], ...] = ()
    channel_init: Tuple[InFlightPacket, ...] = ()


@dataclass(frozen=True)
class TaskContractV2:
    contract_id: str
    receiver_id: str
    field_name: str
    cases: Tuple[ContractCaseV2, ...]
    immutable_old: bool = False
    scope_tag: str = "EXHAUSTIVE"
    owner_factor: Optional[str] = None


@dataclass(frozen=True)
class StructuralProvenanceV2:
    """Detached Part 3 deliverable: state-to-bucket mapping, factor dependencies, contracts, and public history."""

    graph_version: int
    state_to_bucket: Tuple[Tuple[str, Tuple[Tuple[Tuple[int, ...], int], ...]], ...]
    contracts: Tuple[TaskContractV2, ...]
    public_history: Tuple[Dict[str, Any], ...] = ()
    evidence_notes: Tuple[Tuple[str, str], ...] = ()

    def to_json(self) -> Dict[str, Any]:
        return {
            "evidence_notes": [[k, v] for k, v in self.evidence_notes],
            "format_version": 2,
            "graph_version": self.graph_version,
            "num_contracts": len(self.contracts),
            "public_history": list(self.public_history),
            "state_to_bucket": [
                [nid, [[list(s), b] for s, b in pairs]]
                for nid, pairs in sorted(self.state_to_bucket, key=lambda x: x[0])
            ],
        }


@dataclass(frozen=True)
class PracticeReceiptV2:
    """Environment-issued receipt bound to version, tick, sequence, direction, request, scope & HMAC signature."""

    receipt_uid: str
    graph_version: int
    tick_idx: int
    live_step_seq: int
    direction: str  # "principal_influence" | "delivery" | "pushback_action" | "probe"
    task_scope: str
    source_id: str
    target_id: str
    request_id: str
    request_payload: Tuple[Tuple[str, Any], ...]
    observed_value: Any
    delivery_ok: bool
    actual_cost_ops: int
    feedback_scalars: int
    feedback_bits: int
    auth_tag: str


class PracticeOracleAuthority:
    """Authoritative issuer & verifier for PracticeReceiptV2 (learners cannot forge receipts)."""

    def __init__(self, secret_seed: str = "clunity_v2_oracle_key") -> None:
        self._key = secret_seed.encode("utf-8")

    def _compute_tag(self, body: Mapping[str, Any]) -> str:
        msg = canonical_json_dumps(body).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()

    def issue_receipt(
        self,
        *,
        receipt_uid: str,
        graph_version: int,
        tick_idx: int,
        live_step_seq: int,
        direction: str,
        task_scope: str,
        source_id: str,
        target_id: str,
        request_id: str,
        request_payload: Tuple[Tuple[str, Any], ...],
        observed_value: Any,
        delivery_ok: bool,
        actual_cost_ops: int,
        feedback_scalars: int = 1,
        feedback_bits: int = 16,
    ) -> PracticeReceiptV2:
        body = {
            "actual_cost_ops": actual_cost_ops,
            "delivery_ok": 1 if delivery_ok else 0,
            "direction": direction,
            "feedback_bits": feedback_bits,
            "feedback_scalars": feedback_scalars,
            "graph_version": graph_version,
            "live_step_seq": live_step_seq,
            "observed_value": encode_payload_val(observed_value),
            "receipt_uid": receipt_uid,
            "request_id": request_id,
            "request_payload": [[k, encode_payload_val(v)] for k, v in request_payload],
            "source_id": source_id,
            "target_id": target_id,
            "task_scope": task_scope,
            "tick_idx": tick_idx,
        }
        return PracticeReceiptV2(
            receipt_uid=receipt_uid,
            graph_version=graph_version,
            tick_idx=tick_idx,
            live_step_seq=live_step_seq,
            direction=direction,
            task_scope=task_scope,
            source_id=source_id,
            target_id=target_id,
            request_id=request_id,
            request_payload=request_payload,
            observed_value=observed_value,
            delivery_ok=delivery_ok,
            actual_cost_ops=actual_cost_ops,
            feedback_scalars=feedback_scalars,
            feedback_bits=feedback_bits,
            auth_tag=self._compute_tag(body),
        )

    def verify_receipt(self, rec: PracticeReceiptV2) -> bool:
        body = {
            "actual_cost_ops": rec.actual_cost_ops,
            "delivery_ok": 1 if rec.delivery_ok else 0,
            "direction": rec.direction,
            "feedback_bits": rec.feedback_bits,
            "feedback_scalars": rec.feedback_scalars,
            "graph_version": rec.graph_version,
            "live_step_seq": rec.live_step_seq,
            "observed_value": encode_payload_val(rec.observed_value),
            "receipt_uid": rec.receipt_uid,
            "request_id": rec.request_id,
            "request_payload": [[k, encode_payload_val(v)] for k, v in rec.request_payload],
            "source_id": rec.source_id,
            "target_id": rec.target_id,
            "task_scope": rec.task_scope,
            "tick_idx": rec.tick_idx,
        }
        return hmac.compare_digest(rec.auth_tag, self._compute_tag(body))


@dataclass(frozen=True)
class ResourceLedgerV2:
    external_queries: int = 0
    feedback_scalars: int = 0
    feedback_bits: int = 0
    per_tick_ops: int = 0
    cross_edge_transfers: int = 0
    cross_edge_bits: int = 0
    action_transfers: int = 0
    action_bits: int = 0
    structure_search_ops: int = 0
    verification_ops: int = 0
    handoff_ops: int = 0

    def to_json(self) -> Dict[str, Any]:
        return {
            "action_bits": self.action_bits,
            "action_transfers": self.action_transfers,
            "cross_edge_bits": self.cross_edge_bits,
            "cross_edge_transfers": self.cross_edge_transfers,
            "external_queries": self.external_queries,
            "feedback_bits": self.feedback_bits,
            "feedback_scalars": self.feedback_scalars,
            "handoff_ops": self.handoff_ops,
            "per_tick_ops": self.per_tick_ops,
            "structure_search_ops": self.structure_search_ops,
            "verification_ops": self.verification_ops,
        }


class MutableResourceLedgerV2:
    def __init__(self) -> None:
        self.external_queries = 0
        self.feedback_scalars = 0
        self.feedback_bits = 0
        self.per_tick_ops = 0
        self.cross_edge_transfers = 0
        self.cross_edge_bits = 0
        self.action_transfers = 0
        self.action_bits = 0
        self.structure_search_ops = 0
        self.verification_ops = 0
        self.handoff_ops = 0

    def snapshot(self) -> ResourceLedgerV2:
        return ResourceLedgerV2(
            external_queries=self.external_queries,
            feedback_scalars=self.feedback_scalars,
            feedback_bits=self.feedback_bits,
            per_tick_ops=self.per_tick_ops,
            cross_edge_transfers=self.cross_edge_transfers,
            cross_edge_bits=self.cross_edge_bits,
            action_transfers=self.action_transfers,
            action_bits=self.action_bits,
            structure_search_ops=self.structure_search_ops,
            verification_ops=self.verification_ops,
            handoff_ops=self.handoff_ops,
        )


@dataclass(frozen=True)
class ProposalBatchV2:
    """Atomic proposal batch supporting PatchNodeProgram, SwitchPrincipal, RebindDelivery, and MitosisSplit."""

    proposal_id: str
    base_graph_version: int
    base_tick_idx: int
    base_live_step_seq: int
    commit_token: str
    target_scope: str
    candidate_graph_program: GraphProgramV2
    candidate_graph_digest: str
    proposed_principal_focus: Tuple[Tuple[str, Optional[str]], ...]
    old_contracts: Tuple[TaskContractV2, ...]
    new_contracts: Tuple[TaskContractV2, ...]
    evidence_receipt_uids: Tuple[str, ...] = ()
    draining_channel_policies: Tuple[Tuple[str, str], ...] = ()  # (channel_id, "drain_discard" | "migrate_checked")
    state_migration: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...] = ()
    reused_old_contract_ids: Tuple[str, ...] = ()
    qualitative_transition_claim: Optional[Tuple[str, str]] = None  # (owner_node, reason_witness) if claiming relation 질变
    operations_summary: Tuple[str, ...] = ()
