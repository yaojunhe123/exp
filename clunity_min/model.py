"""Unified Minimal CLUnity Model: Pure-Integer Algebra, Per-Port Unique Readout & Single-Source Graph."""
from __future__ import annotations
import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
class _AbsentType:
    def __repr__(self) -> str:
        return "ABSENT"
ABSENT = _AbsentType()
def require_int(v: Any, name: str = "value") -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"Expected exact int for {name}, got {type(v).__name__}: {v!r}")
    return v
def require_nonneg_int(v: Any, name: str = "value") -> int:
    iv = require_int(v, name)
    if iv < 0:
        raise ValueError(f"Expected non-negative int for {name}, got {iv}")
    return iv
def assert_no_floats(obj: Any, path: str = "root") -> None:
    if type(obj).__name__ == "float":
        raise ValueError(f"Float forbidden at {path}: {obj!r}")
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_no_floats(v, f"{path}[{i}]")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_no_floats(k, f"{path}.<key>")
            assert_no_floats(v, f"{path}.{k}")
def canonical_json_dumps(obj: Any) -> str:
    assert_no_floats(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(obj).encode("utf-8")).hexdigest()
def round_div(val: int, denom: int) -> int:
    if denom <= 0:
        raise ValueError(f"denom must be > 0, got {denom}")
    return (val + denom // 2) // denom if val >= 0 else -((-val + denom // 2) // denom)
def clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)
def lcg_next(state: int) -> int:
    return (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
@dataclass(frozen=True)
class Bipolar:
    """Zero-sum-free N[C_2] element (pos, neg) with unique decomposition (e_pos, e_neg, stress)."""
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
    @property
    def e_pos(self) -> int:
        return self.pos - self.stress
    @property
    def e_neg(self) -> int:
        return self.neg - self.stress
    def add(self, other: Bipolar) -> Bipolar:
        return Bipolar(self.pos + other.pos, self.neg + other.neg)
    def mul(self, other: Bipolar) -> Bipolar:
        return Bipolar(self.pos * other.pos + self.neg * other.neg, self.pos * other.neg + self.neg * other.pos)
    @staticmethod
    def signed(v: int) -> Bipolar:
        iv = require_int(v, "Bipolar.signed")
        return Bipolar(iv, 0) if iv >= 0 else Bipolar(0, -iv)
    def to_json(self) -> List[int]:
        return [self.pos, self.neg]
BIPOLAR_ZERO = Bipolar(0, 0)
def encode_val(v: Any) -> Any:
    if v is ABSENT:
        return {"__absent__": 1}
    if isinstance(v, Bipolar):
        return {"__bipolar__": [v.pos, v.neg]}
    return require_int(v, "payload")
@dataclass(frozen=True)
class PortReadout:
    """Unique-decomposition per-port readout: u = α_+ e_+ + α_- e_- + α_τ τ, y = u // D."""
    field_name: str
    kind: str = "scalar"  # "scalar" | "bipolar"
    alpha_pos: int = 1
    alpha_neg: int = -1
    alpha_tau: int = 0
    divisor: int = 1
    threshold: Optional[int] = None
    learnable: bool = False
    immutable_old: bool = False
    def __post_init__(self) -> None:
        if self.kind not in ("scalar", "bipolar"):
            raise ValueError(f"Invalid PortReadout.kind: {self.kind!r}")
        require_int(self.alpha_pos); require_int(self.alpha_neg); require_int(self.alpha_tau)
        if require_int(self.divisor) <= 0:
            raise ValueError("divisor must be >= 1")
        if self.threshold is not None:
            require_int(self.threshold)
    @staticmethod
    def from_abc(field_name: str, a: int, b: int, c: int, *, divisor: int = 1, threshold: Optional[int] = None, learnable: bool = False, immutable_old: bool = False) -> PortReadout:
        """Constructs runtime (α_+, α_-, α_τ) from u = a*d + b*|d| + c*τ."""
        return PortReadout(field_name, "scalar", a + b, b - a, c, divisor, threshold, learnable, immutable_old)
    def evaluate_numerator(self, z: Bipolar) -> int:
        tau = z.stress
        return self.alpha_pos * (z.pos - tau) + self.alpha_neg * (z.neg - tau) + self.alpha_tau * tau
    def evaluate(self, z: Bipolar) -> Union[Bipolar, int]:
        if self.kind == "bipolar":
            return z
        y = self.evaluate_numerator(z) // self.divisor
        return (1 if y >= self.threshold else 0) if self.threshold is not None else y
    def to_json(self) -> Dict[str, Any]:
        return {
            "alpha_neg": self.alpha_neg, "alpha_pos": self.alpha_pos, "alpha_tau": self.alpha_tau,
            "divisor": self.divisor, "field_name": self.field_name,
            "immutable_old": 1 if self.immutable_old else 0, "kind": self.kind,
            "learnable": 1 if self.learnable else 0, "threshold": self.threshold,
        }
@dataclass(frozen=True)
class InputPort:
    port_id: str
    min_val: int = 0
    max_val: int = 64
    optional: bool = False
    default_bipolar: Bipolar = BIPOLAR_ZERO
    accepts_external: bool = True
    max_pole_cap: Optional[int] = None
@dataclass(frozen=True)
class InputCondSpec:
    port_id: str
    op: str = "net_ge"  # "net_ge" | "exact_net" | "parity"
    threshold: int = 0
    def evaluate(self, val: Any) -> int:
        if val is ABSENT:
            return 0
        v = val.net if isinstance(val, Bipolar) else int(val)
        if self.op == "net_ge":
            return 1 if v >= self.threshold else 0
        if self.op == "exact_net":
            return v
        return v & 1
@dataclass(frozen=True)
class FactoredTransition:
    """In-node × product representation over sub-buckets (q_0, ..., q_{k-1})."""
    factor_sizes: Tuple[int, ...]
    factor_rules: Tuple[Tuple[Tuple[int, str, Tuple[int, ...], int], ...], ...]
    def decode(self, q_flat: int) -> Tuple[int, ...]:
        coords: List[int] = []
        rem = q_flat
        for sz in reversed(self.factor_sizes):
            coords.append(rem % sz)
            rem //= sz
        return tuple(reversed(coords))
    def encode(self, coords: Sequence[int]) -> int:
        q = 0
        for sz, c in zip(self.factor_sizes, coords):
            q = q * sz + c
        return q
    def next_bucket(self, q_flat: int, action: str, cond_vals: Tuple[int, ...]) -> int:
        coords = self.decode(q_flat)
        new_coords: List[int] = []
        for idx, rules in enumerate(self.factor_rules):
            rmap = {(qf, act, ck): qn for qf, act, ck, qn in rules}
            new_coords.append(rmap.get((coords[idx], action, cond_vals), rmap.get((coords[idx], action, ()), coords[idx])))
        return self.encode(new_coords)
@dataclass(frozen=True)
class PrincipalRule:
    regime_key: Tuple[int, ...]; principal_id: Optional[str]
    def to_json(self) -> Dict[str, Any]:
        return {"k": list(self.regime_key), "p": self.principal_id}
@dataclass(frozen=True)
class PrincipalLaw:
    """Regime-conditioned dynamic principal selector `focus_t(A)` selecting <= 1 active principal per tick."""
    regime_conds: Tuple[InputCondSpec, ...] = (); rules: Tuple[PrincipalRule, ...] = ()
    default_principal: Optional[str] = None; use_bucket: bool = False
    def select(self, q: Optional[int], cond_vals: Tuple[int, ...]) -> Optional[str]:
        key = ((q if q is not None else 0),) + cond_vals if self.use_bucket else cond_vals
        for r in self.rules:
            if r.regime_key == key: return r.principal_id
        return self.default_principal
    def referenced_principals(self) -> Tuple[str, ...]:
        ps = [r.principal_id for r in self.rules if r.principal_id is not None]
        if self.default_principal is not None: ps.append(self.default_principal)
        return tuple(sorted(set(ps)))
    def to_json(self) -> Dict[str, Any]:
        return {"c": [[ic.port_id, ic.op, ic.threshold] for ic in self.regime_conds], "d": self.default_principal,
                "r": [r.to_json() for r in self.rules], "ub": 1 if self.use_bucket else 0}
@dataclass(frozen=True)
class SwitchRecord:
    entity_id: str; tick_idx: int; from_principal: Optional[str]; to_principal: Optional[str]
    regime_sig: Tuple[int, ...]; witness_digest: str
@dataclass(frozen=True)
class Node:
    node_id: str
    num_buckets: int = 1
    capacity_limit: int = 4
    init_bucket: int = 0
    actions: Tuple[str, ...] = ("STEP",)
    input_ports: Tuple[InputPort, ...] = ()
    bias: Tuple[Bipolar, ...] = (BIPOLAR_ZERO,)
    weights: Tuple[Tuple[Bipolar, ...], ...] = ((),)
    outputs: Tuple[PortReadout, ...] = (PortReadout("out"),)
    input_conds: Tuple[InputCondSpec, ...] = ()
    transitions: Tuple[Tuple[int, str, Tuple[int, ...], int], ...] = ((0, "STEP", (), 0),)
    factored_transition: Optional[FactoredTransition] = None
    candidate_principals: Tuple[str, ...] = ()
    action_source: Optional[str] = None
    principal_law: Optional[PrincipalLaw] = None
    def output_map(self) -> Dict[str, PortReadout]:
        return {r.field_name: r for r in self.outputs}
    def next_bucket(self, q: int, action: str, cond_vals: Tuple[int, ...]) -> int:
        if self.factored_transition is not None:
            return self.factored_transition.next_bucket(q, action, cond_vals)
        tmap = {(qb, act, cv): qn for qb, act, cv, qn in self.transitions}
        return tmap.get((q, action, cond_vals), tmap.get((q, action, ()), q))
@dataclass(frozen=True)
class Channel:
    channel_id: str
    source_id: str
    source_field: str
    dest_id: str
    dest_slot: str
    delay: int = 0
    principal_bound: bool = False
    dest_is_external: bool = False
    source_is_external: bool = False
    init_value: Any = None
    immutable_old: bool = False
@dataclass(frozen=True)
class Receiver:
    receiver_id: str
    slot_caps: Mapping[str, Tuple[int, int]]
    stress_caps: Mapping[str, int] = field(default_factory=dict)
@dataclass(frozen=True)
class PackageInput:
    port_id: str; target_id: str; target_port: str; principal_bound: bool = False
    def to_json(self) -> Dict[str, Any]:
        return {"pbound": 1 if self.principal_bound else 0, "pid": self.port_id, "tid": self.target_id, "tport": self.target_port}
@dataclass(frozen=True)
class PackageOutput:
    field_name: str; source_id: str; source_field: str
    def to_json(self) -> Dict[str, Any]:
        return {"fname": self.field_name, "sf": self.source_field, "sid": self.source_id}
@dataclass(frozen=True)
class Package:
    """Recursive upward-packaged CLUnity entity wrapping child nodes or sub-packages with explicit boundary ports."""
    package_id: str; members: Tuple[str, ...]
    input_bindings: Tuple[PackageInput, ...] = (); output_bindings: Tuple[PackageOutput, ...] = ()
    action_targets: Tuple[str, ...] = (); candidate_principals: Tuple[str, ...] = (); contract_ids: Tuple[str, ...] = ()
    principal_law: Optional[PrincipalLaw] = None
    def to_json(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"atgts": list(self.action_targets), "cands": list(self.candidate_principals), "cids": list(self.contract_ids),
                "ins": [i.to_json() for i in sorted(self.input_bindings, key=lambda x: (x.port_id, x.target_id, x.target_port))],
                "members": list(self.members), "outs": [o.to_json() for o in sorted(self.output_bindings, key=lambda x: x.field_name)], "pid": self.package_id}
        if self.principal_law is not None: d["plaw"] = self.principal_law.to_json()
        return d
@dataclass(frozen=True)
class Graph:
    version: int; nodes: Tuple[Node, ...]; channels: Tuple[Channel, ...]; receivers: Tuple[Receiver, ...]; packages: Tuple[Package, ...] = ()
    def node_ids(self) -> Tuple[str, ...]: return tuple(n.node_id for n in self.nodes)
    def node(self, nid: str) -> Node:
        for n in self.nodes:
            if n.node_id == nid: return n
        raise KeyError(f"Unknown node {nid!r}")
    def package_ids(self) -> Tuple[str, ...]: return tuple(p.package_id for p in self.packages)
    def package(self, pid: str) -> Package:
        for p in self.packages:
            if p.package_id == pid: return p
        raise KeyError(f"Unknown package {pid!r}")
    def package_map(self) -> Dict[str, Package]: return {p.package_id: p for p in self.packages}
    def focus_entity_ids(self) -> Tuple[str, ...]: return tuple(sorted(set(self.node_ids()) | set(self.package_ids())))
    def parent_map(self) -> Dict[str, str]: return {mid: p.package_id for p in self.packages for mid in p.members}
    def atomic_members(self, entity_id: str, _seen: Optional[Tuple[str, ...]] = None) -> Tuple[str, ...]:
        if entity_id in set(self.node_ids()): return (entity_id,)
        seen = _seen or ()
        if entity_id in seen: raise ValueError(f"PACKAGE_CYCLE:{entity_id}")
        pkg, atoms = self.package(entity_id), []
        for mid in pkg.members: atoms.extend(self.atomic_members(mid, seen + (entity_id,)))
        return tuple(sorted(set(atoms)))
    def resolve_target(self, target_spec: str) -> Tuple[str, Tuple[str, ...]]:
        if "/" not in target_spec: return target_spec, self.atomic_members(target_spec)
        parts = target_spec.split("/")
        if any(not p for p in parts): raise ValueError(f"Invalid hierarchical target path: {target_spec!r}")
        pmap, cur = self.package_map(), parts[0]
        if cur not in pmap: raise KeyError(f"Unknown root package {cur!r} in {target_spec!r}")
        for nxt in parts[1:]:
            if nxt not in pmap[cur].members: raise ValueError(f"{nxt!r} is not a member of {cur!r} in {target_spec!r}")
            cur = nxt
        return cur, self.atomic_members(cur)
    def add_members_to_parent(self, existing_member: str, extra_members: Sequence[str]) -> Tuple[Package, ...]:
        parent_id = self.parent_map().get(existing_member)
        if parent_id is None or not extra_members: return self.packages
        extras = [m for m in extra_members if m]
        return tuple(Package(p.package_id, tuple(sorted(set(p.members) | set(extras))), p.input_bindings, p.output_bindings, tuple(sorted(set(p.action_targets) | set(extras))), p.candidate_principals, p.contract_ids, p.principal_law) if p.package_id == parent_id else p for p in self.packages)
    def receiver_map(self) -> Dict[str, Receiver]:
        return {r.receiver_id: r for r in self.receivers}
    def replace_node(self, new_node: Node, new_version: Optional[int] = None) -> Graph:
        v = self.version + 1 if new_version is None else new_version
        return Graph(v, tuple(new_node if n.node_id == new_node.node_id else n for n in self.nodes), self.channels, self.receivers, self.packages)
    def to_json(self) -> Dict[str, Any]:
        doc: Dict[str, Any] = {
            "channels": [
                {"channel_id": c.channel_id, "delay": c.delay, "dest_id": c.dest_id, "dest_is_external": 1 if c.dest_is_external else 0,
                 "dest_slot": c.dest_slot, "immutable_old": 1 if c.immutable_old else 0,
                 "init_value": None if c.init_value is None else encode_val(c.init_value), "principal_bound": 1 if c.principal_bound else 0,
                 "source_field": c.source_field, "source_id": c.source_id, "source_is_external": 1 if c.source_is_external else 0}
                for c in sorted(self.channels, key=lambda x: x.channel_id)
            ],
            "nodes": [
                {**{"actions": list(n.actions), "bias": [b.to_json() for b in n.bias], "candidate_principals": list(n.candidate_principals),
                    "capacity_limit": n.capacity_limit, "factored_sizes": list(n.factored_transition.factor_sizes) if n.factored_transition else None,
                    "init_bucket": n.init_bucket, "node_id": n.node_id, "num_buckets": n.num_buckets, "outputs": [o.to_json() for o in n.outputs],
                    "transitions": [[q, a, list(cv), qn] for q, a, cv, qn in n.transitions], "weights": [[w.to_json() for w in row] for row in n.weights]},
                 **({"plaw": n.principal_law.to_json()} if n.principal_law is not None else {})}
                for n in sorted(self.nodes, key=lambda x: x.node_id)
            ],
            "version": self.version,
        }
        if self.packages:
            doc["packages"] = [p.to_json() for p in sorted(self.packages, key=lambda x: x.package_id)]
        return doc
    def semantic_digest(self) -> str:
        return canonical_sha256(self.to_json())
@dataclass(frozen=True)
class InFlightPacket:
    channel_id: str
    source_id: str
    dest_id: str
    arrival_tick: int
    value: Any
    emitted_version: int = 1
    dest_slot: str = ""
    dest_is_external: bool = False
    immutable_old: bool = False
    def to_json(self) -> Dict[str, Any]:
        return {"arr": self.arrival_tick, "cid": self.channel_id, "did": self.dest_id, "dext": 1 if self.dest_is_external else 0, "dslot": self.dest_slot, "imm": 1 if self.immutable_old else 0, "sid": self.source_id, "val": encode_val(self.value), "ver": self.emitted_version}
@dataclass(frozen=True)
class Snapshot:
    version: int
    tick_idx: int
    live_step_seq: int
    buckets: Tuple[Tuple[str, int], ...]
    focus: Tuple[Tuple[str, Optional[str]], ...]
    buffers: Tuple[InFlightPacket, ...] = ()
    draining: Tuple[InFlightPacket, ...] = ()
    def bucket_map(self) -> Dict[str, int]:
        return dict(self.buckets)
    def focus_map(self) -> Dict[str, Optional[str]]:
        return dict(self.focus)
    def buffer_map(self) -> Dict[str, InFlightPacket]:
        return {p.channel_id: p for p in self.buffers}
def make_snapshot(graph: Graph, focus: Optional[Mapping[str, Optional[str]]] = None) -> Snapshot:
    fmap = focus or {}
    sorted_nids = sorted(graph.node_ids())
    bks = tuple((nid, graph.node(nid).init_bucket) for nid in sorted_nids)
    fcs = tuple((eid, fmap.get(eid, None)) for eid in sorted(graph.focus_entity_ids()))
    init_bufs = tuple(InFlightPacket(ch.channel_id, ch.source_id, ch.dest_id, 0, ch.init_value, graph.version, ch.dest_slot, ch.dest_is_external, ch.immutable_old)
                      for ch in sorted(graph.channels, key=lambda x: x.channel_id) if ch.delay == 1 and ch.init_value is not None)
    return Snapshot(graph.version, 0, 0, bks, fcs, init_bufs, ())
@dataclass(frozen=True)
class Frame:
    actions: Mapping[str, str] = field(default_factory=dict)
    external_inputs: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    env_readings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    def to_json(self) -> Dict[str, Any]:
        return {"act": dict(sorted(self.actions.items())), "env": {k: {fk: encode_val(fv) for fk, fv in sorted(d.items())} for k, d in sorted(self.env_readings.items())},
                "ext": {k: {fk: encode_val(fv) for fk, fv in sorted(d.items())} for k, d in sorted(self.external_inputs.items())}}
@dataclass(frozen=True)
class ContractCase:
    case_id: str
    init_buckets: Tuple[Tuple[str, int], ...]
    frames: Tuple[Frame, ...]
    receiver_id: str
    slot_name: str
    expected_seq: Tuple[Any, ...]
    focus: Optional[Tuple[Tuple[str, Optional[str]], ...]] = None
    channel_init: Tuple[InFlightPacket, ...] = ()
    def to_json(self) -> Dict[str, Any]:
        return {"ch_init": [p.to_json() for p in self.channel_init], "exp": [None if v is None else encode_val(v) for v in self.expected_seq],
                "focus": None if self.focus is None else [[k, v] for k, v in sorted(self.focus)], "frames": [f.to_json() for f in self.frames],
                "id": self.case_id, "init_b": [[k, v] for k, v in sorted(self.init_buckets)], "rec": self.receiver_id, "slot": self.slot_name}
@dataclass(frozen=True)
class TaskContract:
    contract_id: str
    receiver_id: str
    slot_name: str
    cases: Tuple[ContractCase, ...]
    immutable_old: bool = False
    rmse_cap: Optional[int] = None
    max_err_cap: Optional[int] = None
    def to_json(self) -> Dict[str, Any]:
        return {"cases": [c.to_json() for c in self.cases], "id": self.contract_id, "imm": 1 if self.immutable_old else 0,
                "mcap": self.max_err_cap, "rcap": self.rmse_cap, "rec": self.receiver_id, "slot": self.slot_name}
@dataclass(frozen=True)
class Receipt:
    uid: str
    version: int
    tick_idx: int
    live_step_seq: int
    source_id: str
    receiver_id: str
    slot_name: str
    observed_value: Any
    signature: str
class OracleAuthority:
    def __init__(self, secret: str) -> None:
        self._key = secret.encode("utf-8")
    def _sign(self, rec_fields: Tuple[Any, ...]) -> str:
        uid, ver, t, lseq, src, rec_id, slot, obs = rec_fields
        msg = canonical_json_dumps({"lseq": int(lseq), "obs": encode_val(obs), "rec": str(rec_id), "slot": str(slot), "src": str(src), "t": int(t), "uid": str(uid), "v": int(ver)}).encode("utf-8")
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()
    def issue(self, *, uid: str, version: int, tick_idx: int, live_step_seq: int, source_id: str, receiver_id: str, slot_name: str, observed_value: Any) -> Receipt:
        sig = self._sign((uid, version, tick_idx, live_step_seq, source_id, receiver_id, slot_name, observed_value))
        return Receipt(uid, version, tick_idx, live_step_seq, source_id, receiver_id, slot_name, observed_value, sig)
    def verify(self, rec: Receipt) -> bool:
        expected = self._sign((rec.uid, rec.version, rec.tick_idx, rec.live_step_seq, rec.source_id, rec.receiver_id, rec.slot_name, rec.observed_value))
        return hmac.compare_digest(expected, rec.signature)
@dataclass(frozen=True)
class Obstruction:
    """Typed diagnostic obstruction: NONE | SAME_VISIBLE_CONFLICT | EXPRESSIVITY_INSUFFICIENT | CAPACITY_WALL | COUPLED_INFEASIBLE | UNKNOWN."""
    kind: str
    scope: str
    witness: Any = None
@dataclass(frozen=True)
class Proposal:
    proposal_id: str
    base_version: int
    commit_token: str
    candidate_graph: Graph
    proposed_focus: Tuple[Tuple[str, Optional[str]], ...]
    old_contracts: Tuple[TaskContract, ...]
    new_contracts: Tuple[TaskContract, ...]
    receipt_uids: Tuple[str, ...]
    state_migration: Tuple[Tuple[str, Tuple[Tuple[int, int], ...]], ...]
    edit_kind: str
    regime_sig: Tuple[int, ...] = ()
    switch_witness: Any = None
