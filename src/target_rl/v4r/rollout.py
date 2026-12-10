"""Paired, same-snapshot certified rollouts under one frozen parent policy."""

from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
import time

from target_rl.plan_evidence import (
    close_evidence, flight_result, restore_flight,
)
from target_rl.plan_identity import content_hash, snapshot_hash

from .actions import MacroAction, action_manifest, execute_macro
from .observation import observe
from .validation import validate_outcome


@dataclass(frozen=True)
class ParentPolicy:
    """An immutable policy description and its deterministic selection routine."""

    manifest: dict
    selector: object

    def __post_init__(self):
        object.__setattr__(self, "manifest", deepcopy(self.manifest))
        object.__setattr__(self, "_identity", content_hash(self.manifest))

    @property
    def identity(self):
        if content_hash(self.manifest) != self._identity:
            raise ValueError("A frozen parent policy was modified")
        return self._identity

    def choose(self, observation) -> int:
        return int(self.selector(observation))


def legacy_parent(cfg: dict, morph: bool, experiment_id: str | None = None) -> ParentPolicy:
    options = action_manifest(cfg, morph)
    baseline = next(action.action_id for action in options if action.legacy)
    manifest = dict(
        schema="v4r-parent/1", stages=[], morph=bool(morph),
        macro=cfg["macro"], start_rule=cfg["start_rule"],
        action_manifest=[vars(action) for action in options],
        label_continuation=cfg["v4r"]["label_continuation"],
        experiment_id=experiment_id,
    )
    return ParentPolicy(manifest, lambda observation: baseline)


def initial_parent(cfg: dict, morph: bool, experiment_id: str | None = None) -> ParentPolicy:
    """New experiment only: improve on an unchanged strong initial controller."""
    from .profiles import is_pcinit
    parent = legacy_parent(cfg, morph, experiment_id)
    if not is_pcinit(cfg) or not morph:
        return parent
    from .pcinit import SPEC
    baseline = next(a.action_id for a in action_manifest(cfg, morph) if a.name == 'STRONG_PC')
    manifest = deepcopy(parent.manifest)
    manifest['initializer'] = dict(schema='v4r-strong-pc-initializer/1', controller=deepcopy(SPEC))
    return ParentPolicy(manifest, lambda observation: baseline)


def parent_from_manifest(cfg: dict, manifest: dict) -> ParentPolicy:
    """Reload the complete frozen stage chain; reject semantic/hash mismatches."""
    from .learning import staged_parent
    factory = initial_parent if 'initializer' in manifest else legacy_parent
    parent = factory(cfg, bool(manifest["morph"]), manifest.get("experiment_id"))
    for stage in manifest["stages"]:
        parent = staged_parent(parent, stage, cfg)
    if parent.manifest != manifest:
        raise ValueError("Frozen V4R policy manifest cannot be reloaded exactly")
    return parent


def run_from_snapshot(
    snapshot: dict,
    parent: ParentPolicy,
    cfg: dict,
    *,
    override_action_id: int | None = None,
    evidence_path=None,
    metadata=None,
) -> dict:
    """Run to the actual flight terminal, consulting parent at each later macro boundary."""
    options = action_manifest(cfg, parent.manifest["morph"])
    _ = parent.identity
    if parent.manifest["action_manifest"] != [vars(action) for action in options]:
        raise ValueError("Frozen parent action dictionary differs from the current run")
    if parent.manifest["macro"] != cfg["macro"] or parent.manifest["start_rule"] != cfg["start_rule"]:
        raise ValueError("Frozen parent control semantics differ from the current run")
    if snapshot["attributes"]["morph"] != parent.manifest["morph"]:
        raise ValueError("Snapshot geometry permission does not match parent")
    env = restore_flight(snapshot, evidence_path, metadata)
    if env.phys:
        raise ValueError("V4R labels require the certified surrogate/OCP chain")
    choices = []
    decisions = []
    start = time.perf_counter()
    while not env.done:
        observation = observe(env)
        parent_action = parent.choose(observation)
        if not 0 <= parent_action < len(options):
            raise ValueError("Parent chose an invalid macro action")
        action_id = parent_action if override_action_id is None else int(override_action_id)
        if not 0 <= action_id < len(options):
            raise ValueError("Candidate chose an invalid macro action")
        override_action_id = None
        choices.append(dict(
            t=float(env.t), action_id=action_id, parent_action_id=parent_action,
            observation=observation.as_dict(),
        ))
        execute_macro(env, options[action_id], cfg, decisions)
    if env.G is None:
        raise RuntimeError("Certified flight ended without a task return")
    result = flight_result(env, time.perf_counter() - start)
    validate_outcome(result, context='same-snapshot certified suffix', cfg=cfg)
    close_evidence(env)
    return dict(result=result, choices=choices, decisions=decisions)


def paired_label(
    snapshot: dict,
    parent: ParentPolicy,
    candidate: MacroAction,
    cfg: dict,
    *,
    experiment_id: str,
    scenario_id: str,
    target_id: str,
    case_id: str,
    baseline: dict | None = None,
    evidence_path=None,
) -> dict:
    """One tested alternative, followed by the same frozen parent on the new state."""
    baseline_action = parent.choose(observe(restore_flight(snapshot)))
    options = action_manifest(cfg, parent.manifest["morph"])
    if candidate.action_id not in range(len(options)) or candidate != options[candidate.action_id]:
        raise ValueError("Candidate macro action differs from the frozen dictionary")
    if baseline is None:
        baseline = run_from_snapshot(snapshot, parent, cfg)
    candidate_outcome = run_from_snapshot(
        snapshot, parent, cfg, override_action_id=candidate.action_id,
        evidence_path=evidence_path,
        metadata=dict(experiment_id=experiment_id, case_id=case_id,
                      parent_policy_hash=parent.identity, action_id=candidate.action_id),
    )
    base_result = baseline["result"]
    candidate_result = candidate_outcome["result"]
    validate_outcome(base_result, context='paired baseline', cfg=cfg)
    validate_outcome(candidate_result, context='paired candidate', cfg=cfg)
    if candidate.action_id == baseline_action:
        for key in ("G", "t_end", "range_km", "V_end", "reason", "n_switches"):
            if candidate_result[key] != base_result[key]:
                raise RuntimeError("Parent action failed the same-snapshot zero-advantage check: " + key)
    label = dict(
        schema="v4r-advantage-label/1",
        experiment_id=experiment_id,
        scenario_id=scenario_id, target_id=target_id, case_id=case_id,
        snapshot_hash=snapshot_hash(snapshot),
        parent_policy_hash=parent.identity,
        action_manifest_hash=content_hash(parent.manifest["action_manifest"]),
        action_id=candidate.action_id, baseline_action_id=baseline_action,
        observation=candidate_outcome["choices"][0]["observation"],
        baseline=base_result, candidate=candidate_result,
        advantage=float(candidate_result["G"] - base_result["G"]),
        macro_choices=candidate_outcome["choices"],
        low_level_decisions=candidate_outcome["decisions"],
        wall_s=float(candidate_result["wall_s"]),
    )
    if not -5.0000001 <= label["advantage"] <= 5.0000001:
        raise ValueError("Advantage falls outside the inherited reward bound")
    return label
