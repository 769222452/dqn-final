"""Time-extended actions that retain the existing 12 s certified control step."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from target_rl import flight as F
from target_rl import policy
from target_rl.joint_plan import nearest_index


@dataclass(frozen=True)
class MacroAction:
    action_id: int
    name: str
    r: float | None
    w: float | None

    @property
    def legacy(self) -> bool:
        return self.name == "LEGACY_RULE"


def action_manifest(cfg: dict, morph: bool) -> list[MacroAction]:
    spec = cfg["macro"]
    if spec["schema"] != "v4r-macro-actions/1":
        raise ValueError("Unknown V4R macro-action schema")
    if spec["legacy"] != "LEGACY_RULE":
        raise ValueError("The inherited start rule must retain its fixed action name")
    r_levels = tuple(map(float, spec["r_levels"]))
    w_levels = tuple(map(float, spec["w_levels"]))
    if r_levels != (0.30, 0.45, 0.60, 0.80, 0.95):
        raise ValueError("V4R r levels changed")
    if w_levels != (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        raise ValueError("V4R w levels changed")
    rows = []
    for r in r_levels:
        for w in (w_levels if morph else (0.0,)):
            rows.append(MacroAction(len(rows), f"r={r:.2f},w={w:.1f}", r, w))
    rows.append(MacroAction(len(rows), "LEGACY_RULE", None, None))
    from .profiles import is_pcinit
    if is_pcinit(cfg) and morph:
        rows.append(MacroAction(len(rows), "STRONG_PC", None, None))
    if len(rows) != ((32 if is_pcinit(cfg) else 31) if morph else 6):
        raise AssertionError("Unexpected V4R action dictionary size")
    return rows


def manifest_json(cfg: dict, morph: bool) -> list[dict]:
    return [asdict(action) for action in action_manifest(cfg, morph)]


def low_level_action(env, action: MacroAction, cfg: dict) -> int:
    """Calculate a fresh 12 s command from the state reached by the last step."""
    if action.name == 'STRONG_PC':
        from .profiles import is_pcinit
        from .pcinit import pc_action
        if not is_pcinit(cfg) or not env.morph:
            raise ValueError('STRONG_PC macro is restricted to the independent PC-init profile')
        return pc_action(env)
    if action.legacy:
        start = dict(cfg["start_rule"], kind="pfb", morph=env.morph)
        return int(policy.initial_action(start, env.features(extra=True)))
    if not env.morph and action.w != 0:
        raise ValueError("Fixed-geometry macro actions cannot request morphing")
    p = env.w["prot"]
    desired = F.law_cl(
        env.w["model"], env.x, env.q(), action.r, env.w["qmax"],
        p["kp"], p["kg"],
    ) + env.kg * env.x[2]
    i_cl = nearest_index(env.w["cl_levels"], desired - env.cl_t)
    i_w = nearest_index(env.w["w_levels"], action.w if env.morph else 0.0)
    return F.encode(i_cl, i_w, env.morph)


def execute_macro(env, action: MacroAction, cfg: dict, decisions=None):
    """Hold one macro option while its feedback computes each 12 s command."""
    duration = float(cfg["macro"]["duration_s"])
    decision = float(cfg["mission"]["decision_s"])
    mission_end = float(cfg["mission"]["duration_s"])
    if duration not in (24.0, 48.0, 96.0) or abs(duration / decision - round(duration / decision)) > 1e-9:
        raise ValueError("Macro period must contain complete original decisions")
    if env.done or env.t >= mission_end - 1e-9:
        raise ValueError("A macro cannot begin after the flight has ended")
    if abs(env.t / duration - round(env.t / duration)) > 1e-8:
        raise ValueError("Macro selection is allowed only at a macro boundary")
    end = min(env.t + duration, mission_end)
    while not env.done and env.t < end - 1e-9:
        t0 = float(env.t)
        chosen = low_level_action(env, action, cfg)
        before_cl = float(env.cl_t)
        env.step(chosen)
        if decisions is not None:
            decisions.append(dict(
                t=t0, macro_action_id=action.action_id, low_action=chosen,
                CL_target_before=before_cl, CL_target_after=float(env.cl_t),
                requested_w=float(env.w_cur), t_end=float(env.t),
                reason=env.reason,
            ))
        if not env.done and abs(env.t - (t0 + decision)) > 1e-7:
            raise RuntimeError("Original certified decision did not advance by 12 s")
    return env
