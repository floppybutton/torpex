"""Engineering optimizers for Torpex salvo sequencing and physical system sizing (US Customary Units).

Provides two transient-ODE-backed optimization workflows:
1. :func:`optimize_salvo_sequence` — holds all physical hardware fixed and finds
   the fastest feasible operational salvo sequence (firing order, round
   allocation, concurrent tube preps, and inter-tube firing delay).
2. :func:`optimize_physical_conditions` — holds the current pipe-run layout (ft)
   and operational environment fixed and optimizes pipe diameters (in),
   pressures (psi), and (optionally) pump/compressor capacities (gpm/scfm)
   within user-defined engineering bounds.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

from sim.transient import run_transient_simulation

FIRING_SEQUENCES: tuple[str, ...] = (
    "alternating_upper_first",
    "alternating_lower_first",
    "port_then_stbd",
    "stbd_then_port",
    "fastest_pipe_first",
)

ROUND_ALLOCATIONS: tuple[str, ...] = (
    "balanced",
    "bias_fast_tubes",
)

# Default US Customary engineering bounds for physical optimization
DEFAULT_PHYSICAL_BOUNDS: list[dict[str, Any]] = [
    {"section": "hydraulics", "key": "main_pipe_diameter_in", "label": "Hydraulic pipe diam", "unit": "in", "lo": 1.0, "hi": 4.0, "is_pump": False},
    {"section": "hydraulics", "key": "accumulator_target_pressure_psi", "label": "Hyd accumulator target P", "unit": "psi", "lo": 2400.0, "hi": 4500.0, "is_pump": False},
    {"section": "pneumatics", "key": "air_main_pipe_diam_in", "label": "HP air main diam", "unit": "in", "lo": 1.0, "hi": 4.0, "is_pump": False},
    {"section": "pneumatics", "key": "impulse_pipe_diam_in", "label": "Impulse discharge diam", "unit": "in", "lo": 2.0, "hi": 8.0, "is_pump": False},
    {"section": "pneumatics", "key": "vent_valve_diam_in", "label": "Vent valve/line diam", "unit": "in", "lo": 0.75, "hi": 4.0, "is_pump": False},
    {"section": "pneumatics", "key": "air_bank_target_pressure_psi", "label": "HP air bank target P", "unit": "psi", "lo": 3000.0, "hi": 5500.0, "is_pump": False},
    {"section": "pneumatics", "key": "impulse_pressure_psi", "label": "Impulse tank target P", "unit": "psi", "lo": 600.0, "hi": 2500.0, "is_pump": False},
    {"section": "atp", "key": "max_ejection_pressure_psi", "label": "Regulated max eject ΔP", "unit": "psi", "lo": 40.0, "hi": 140.0, "is_pump": False},
    {"section": "flood_drain", "key": "flood_pipe_diam_in", "label": "Flood/drain pipe diam", "unit": "in", "lo": 2.0, "hi": 8.0, "is_pump": False},
    {"section": "flood_drain", "key": "equalize_valve_diam_in", "label": "Equalize valve diam", "unit": "in", "lo": 1.0, "hi": 4.0, "is_pump": False},
    {"section": "flood_drain", "key": "flood_pump_max_flow_gpm", "label": "Flood pump Q_max", "unit": "gpm", "lo": 528.0, "hi": 1850.0, "is_pump": True},
    {"section": "flood_drain", "key": "drain_pump_max_flow_gpm", "label": "Drain pump Q_max", "unit": "gpm", "lo": 396.0, "hi": 1585.0, "is_pump": True},
    {"section": "hydraulics", "key": "hpu_flow_gpm", "label": "HPU pump flow", "unit": "gpm", "lo": 80.0, "hi": 396.0, "is_pump": True},
    {"section": "pneumatics", "key": "compressor_flow_scfm", "label": "HP air compressor flow", "unit": "scfm", "lo": 35.0, "hi": 212.0, "is_pump": True},
]


def _score_summary(
    summary: Dict[str, Any],
    target_rounds: int,
    max_peak_g: float | None = None,
    parsimony_penalty: float = 0.0,
) -> Tuple[float, bool]:
    """Return ``(objective_score, is_feasible)`` — lower is better."""
    shortfall = max(0, target_rounds - int(summary.get("rounds_fired", 0)))
    air_def = max(0.0, float(summary.get("air_bank_min_limit_psi", 0.0)) - float(summary.get("min_air_bank_psi", 0.0)))
    acc_def = max(0.0, float(summary.get("acc_min_limit_psi", 0.0)) - float(summary.get("min_acc_psi", 0.0)))
    imp_lim = float(summary.get("imp_min_limit_psi", 0.0))
    imp_def = max(0.0, imp_lim - float(summary.get("min_imp_p_psi", 0.0))) + max(
        0.0, imp_lim - float(summary.get("min_imp_s_psi", 0.0))
    )
    g_def = 0.0
    if max_peak_g is not None and max_peak_g > 0:
        g_def = max(0.0, float(summary.get("peak_g", 0.0)) - max_peak_g)

    feasible = (shortfall == 0) and (air_def <= 1e-6) and (acc_def <= 1e-6) and (imp_def <= 1e-6) and (g_def <= 1e-6)
    penalty = shortfall * 1e5 + (air_def + acc_def + imp_def) * 50.0 + g_def * 500.0
    tie_break = 0.002 * float(summary.get("hyd_loader_wait_s", 0.0)) - 1e-4 * float(summary.get("min_air_bank_psi", 0.0))
    score = float(summary.get("total_time_s", 2400.0)) + penalty + parsimony_penalty + tie_break
    return score, feasible


def optimize_salvo_sequence(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Find the most efficient salvo sequence under the current physical hardware."""
    base_manifest = copy.deepcopy(manifest)
    sys_cfg = base_manifest.get("system", {})
    num_tubes = max(1, min(4, int(sys_cfg.get("num_tubes", 4))))
    target_rounds = max(1, min(36, int(sys_cfg.get("salvo_rounds", 8))))

    baseline_res = run_transient_simulation(
        manifest_override=base_manifest, scenario="full_salvo", record_timeline=False
    )
    baseline_summary = baseline_res["summary"]
    base_score, base_feasible = _score_summary(baseline_summary, target_rounds)

    best_score = base_score
    best_feasible = base_feasible
    best_manifest = copy.deepcopy(base_manifest)
    best_summary = baseline_summary
    evaluated = 1
    records: list[dict[str, Any]] = [
        {
            "firing_sequence": baseline_summary.get("firing_sequence", "alternating_upper_first"),
            "round_allocation": baseline_summary.get("round_allocation", "balanced"),
            "max_concurrent_prep": int(sys_cfg.get("max_concurrent_prep", num_tubes)),
            "inter_tube_delay_s": round(float(sys_cfg.get("salvo_inter_tube_delay_s", 2.0)), 2),
            "total_time_s": baseline_summary["total_time_s"],
            "fire_rate_rpm": baseline_summary["avg_fire_rate_rpm"],
            "hyd_loader_wait_s": baseline_summary.get("hyd_loader_wait_s", 0.0),
            "min_air_bank_psi": baseline_summary["min_air_bank_psi"],
            "margins_ok": baseline_summary.get("pressure_margins_ok", True),
            "_score": base_score,
        }
    ]
    seen: set[tuple[str, str, int, float]] = {
        (
            str(sys_cfg.get("firing_sequence", "alternating_upper_first")),
            str(sys_cfg.get("round_allocation", "balanced")),
            int(sys_cfg.get("max_concurrent_prep", num_tubes)),
            round(float(sys_cfg.get("salvo_inter_tube_delay_s", 2.0)), 2),
        )
    }

    def _eval_candidate(seq: str, alloc: str, conc_prep: int, delay_s: float) -> tuple[float, bool, Dict[str, Any]]:
        nonlocal best_score, best_feasible, best_manifest, best_summary, evaluated
        d_round = round(max(0.0, delay_s), 2)
        key = (seq, alloc, conc_prep, d_round)
        if key in seen:
            return float("inf"), False, {}
        seen.add(key)

        cand = copy.deepcopy(base_manifest)
        cand.setdefault("system", {})
        cand["system"]["firing_sequence"] = seq
        cand["system"]["round_allocation"] = alloc
        cand["system"]["max_concurrent_prep"] = conc_prep
        cand["system"]["salvo_inter_tube_delay_s"] = d_round

        res = run_transient_simulation(manifest_override=cand, scenario="full_salvo", record_timeline=False)
        summ = res["summary"]
        sc, feas = _score_summary(summ, target_rounds)
        evaluated += 1
        records.append(
            {
                "firing_sequence": seq,
                "round_allocation": alloc,
                "max_concurrent_prep": conc_prep,
                "inter_tube_delay_s": d_round,
                "total_time_s": summ["total_time_s"],
                "fire_rate_rpm": summ["avg_fire_rate_rpm"],
                "hyd_loader_wait_s": summ.get("hyd_loader_wait_s", 0.0),
                "min_air_bank_psi": summ["min_air_bank_psi"],
                "margins_ok": summ.get("pressure_margins_ok", True),
                "_score": sc,
            }
        )
        if sc < best_score - 1e-6:
            best_score = sc
            best_feasible = feas
            best_manifest = cand
            best_summary = summ
        return sc, feas, summ

    coarse_delays = (0.0, 0.5, 1.5, 4.0, 8.0, 14.0)
    for seq in FIRING_SEQUENCES:
        for alloc in ROUND_ALLOCATIONS:
            for delay in coarse_delays:
                _eval_candidate(seq, alloc, num_tubes, delay)

    win_seq = str(best_manifest["system"].get("firing_sequence", "alternating_upper_first"))
    win_alloc = str(best_manifest["system"].get("round_allocation", "balanced"))
    win_delay = float(best_manifest["system"].get("salvo_inter_tube_delay_s", 0.0))

    for conc in range(1, num_tubes + 1):
        for delay in (0.0, win_delay, max(0.0, win_delay - 0.5), win_delay + 0.5, 2.0, 6.0):
            _eval_candidate(win_seq, win_alloc, conc, delay)

    win_conc = int(best_manifest["system"].get("max_concurrent_prep", num_tubes))
    win_delay = float(best_manifest["system"].get("salvo_inter_tube_delay_s", 0.0))
    for delta in (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 3.0):
        _eval_candidate(win_seq, win_alloc, win_conc, max(0.0, win_delay + delta))

    best_sim = run_transient_simulation(
        manifest_override=best_manifest, scenario="full_salvo", record_timeline=True
    )
    best_summary = best_sim["summary"]
    improvement_s = round(baseline_summary["total_time_s"] - best_summary["total_time_s"], 2)
    improvement_pct = (
        round((improvement_s / baseline_summary["total_time_s"]) * 100.0, 2)
        if baseline_summary["total_time_s"] > 0
        else 0.0
    )

    records.sort(key=lambda r: r["_score"])
    top_candidates = [{k: v for k, v in r.items() if k != "_score"} for r in records[:8]]

    return {
        "mode": "salvo_sequence",
        "baseline": baseline_summary,
        "best_manifest": best_manifest,
        "best_sim": best_sim,
        "improvement_s": improvement_s,
        "improvement_pct": improvement_pct,
        "feasible": best_feasible,
        "candidates_evaluated": evaluated,
        "top_candidates": top_candidates,
    }


def _halton(index: int, base: int) -> float:
    """Deterministic van der Corput / Halton low-discrepancy sequence in [0, 1)."""
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def optimize_physical_conditions(
    manifest: Dict[str, Any],
    *,
    bounds_override: Dict[str, Tuple[float, float]] | None = None,
    include_pumps: bool = True,
    max_peak_g: float = 18.0,
) -> Dict[str, Any]:
    """Optimize USCS pipe diameters (in), pressures (psi), and optional pump/compressor flows
    while keeping the boat's current pipe run lengths (``pipe_runs`` in ft) fixed.
    """
    base_manifest = copy.deepcopy(manifest)
    sys_cfg = base_manifest.get("system", {})
    target_rounds = max(1, min(36, int(sys_cfg.get("salvo_rounds", 8))))

    active_specs: list[dict[str, Any]] = []
    for spec in DEFAULT_PHYSICAL_BOUNDS:
        if spec["is_pump"] and not include_pumps:
            continue
        s_copy = dict(spec)
        full_key = f"{spec['section']}.{spec['key']}"
        if bounds_override and full_key in bounds_override:
            lo_ov, hi_ov = bounds_override[full_key]
            s_copy["lo"] = min(float(lo_ov), float(hi_ov))
            s_copy["hi"] = max(float(lo_ov), float(hi_ov))
        if full_key == "hydraulics.accumulator_target_pressure_psi":
            hyd = base_manifest.get("hydraulics", {})
            floor_p = max(
                float(hyd.get("accumulator_precharge_psi", 2000.0)) + 200.0,
                float(hyd.get("accumulator_min_pressure_psi", 2200.0)) + 100.0,
            )
            s_copy["lo"] = max(s_copy["lo"], floor_p)
            s_copy["hi"] = max(s_copy["hi"], s_copy["lo"] + 100.0)
        active_specs.append(s_copy)

    def _apply_vector(vec: List[float]) -> Dict[str, Any]:
        cand = copy.deepcopy(base_manifest)
        for val, spec in zip(vec, active_specs):
            sec = cand.setdefault(spec["section"], {})
            sec[spec["key"]] = round(float(val), 3)
        if "hydraulics" in cand:
            cand["hydraulics"]["operating_pressure_psi"] = cand["hydraulics"]["accumulator_target_pressure_psi"]
            cand["hpu_flow_gpm"] = cand["hydraulics"]["hpu_flow_gpm"]
            cand["pump_flow_gpm"] = cand["hydraulics"]["hpu_flow_gpm"]
        if "pneumatics" in cand:
            bank_p = float(cand["pneumatics"]["air_bank_target_pressure_psi"])
            cand["source_pressure_psi"] = bank_p
            if float(cand["pneumatics"]["impulse_pressure_psi"]) > bank_p * 0.85:
                cand["pneumatics"]["impulse_pressure_psi"] = round(bank_p * 0.85, 1)
        return cand

    def _normalized_effort(vec: List[float]) -> float:
        if not active_specs:
            return 0.0
        total = 0.0
        for val, spec in zip(vec, active_specs):
            span = max(spec["hi"] - spec["lo"], 1e-6)
            total += max(0.0, min(1.0, (val - spec["lo"]) / span))
        return 0.15 * (total / len(active_specs))

    base_vec_raw = [
        float(base_manifest.get(sp["section"], {}).get(sp["key"], 0.5 * (sp["lo"] + sp["hi"])))
        for sp in active_specs
    ]
    base_vec_clamped = [
        max(sp["lo"], min(sp["hi"], v)) for v, sp in zip(base_vec_raw, active_specs)
    ]

    baseline_res = run_transient_simulation(
        manifest_override=base_manifest, scenario="full_salvo", record_timeline=False
    )
    baseline_summary = baseline_res["summary"]
    base_score, base_feas = _score_summary(
        baseline_summary, target_rounds, max_peak_g=max_peak_g, parsimony_penalty=_normalized_effort(base_vec_clamped)
    )

    best_vec = list(base_vec_clamped)
    best_manifest = copy.deepcopy(base_manifest)
    best_score = base_score
    best_feas = base_feas
    evaluations = 1

    def _eval_vec(vec: List[float]) -> tuple[float, bool]:
        nonlocal best_vec, best_manifest, best_score, best_feas, evaluations
        clamped = [max(sp["lo"], min(sp["hi"], v)) for v, sp in zip(vec, active_specs)]
        cand = _apply_vector(clamped)
        res = run_transient_simulation(manifest_override=cand, scenario="full_salvo", record_timeline=False)
        sc, feas = _score_summary(
            res["summary"], target_rounds, max_peak_g=max_peak_g, parsimony_penalty=_normalized_effort(clamped)
        )
        evaluations += 1
        if sc < best_score - 1e-6:
            best_score = sc
            best_feas = feas
            best_vec = clamped
            best_manifest = cand
        return sc, feas

    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
    for sample_idx in range(1, 15):
        cand_vec = [
            sp["lo"] + _halton(sample_idx, primes[dim % len(primes)]) * (sp["hi"] - sp["lo"])
            for dim, sp in enumerate(active_specs)
        ]
        _eval_vec(cand_vec)

    _eval_vec([sp["lo"] + 0.8 * (sp["hi"] - sp["lo"]) for sp in active_specs])

    for frac in (0.25, 0.10, 0.04):
        improved_pass = False
        for dim, sp in enumerate(active_specs):
            step = frac * (sp["hi"] - sp["lo"])
            if step <= 1e-6:
                continue
            cur_best = best_score
            for direction in (-1.0, 1.0):
                trial = list(best_vec)
                new_val = max(sp["lo"], min(sp["hi"], trial[dim] + direction * step))
                if abs(new_val - trial[dim]) < 1e-6:
                    continue
                trial[dim] = new_val
                sc, _ = _eval_vec(trial)
                if sc < cur_best - 1e-6:
                    cur_best = sc
                    improved_pass = True
                    break
        if not improved_pass and frac <= 0.10:
            break

    best_sim = run_transient_simulation(
        manifest_override=best_manifest, scenario="full_salvo", record_timeline=True
    )
    best_summary = best_sim["summary"]
    improvement_s = round(baseline_summary["total_time_s"] - best_summary["total_time_s"], 2)
    improvement_pct = (
        round((improvement_s / baseline_summary["total_time_s"]) * 100.0, 2)
        if baseline_summary["total_time_s"] > 0
        else 0.0
    )

    changes: list[dict[str, Any]] = []
    for sp, old_v in zip(active_specs, base_vec_raw):
        new_v = float(best_manifest[sp["section"]][sp["key"]])
        delta = new_v - old_v
        changes.append(
            {
                "Parameter": sp["label"],
                "Unit": sp["unit"],
                "Current": round(old_v, 3),
                "Optimized": round(new_v, 3),
                "Delta": round(delta, 3),
                "Bounds": f"[{sp['lo']:.2f}, {sp['hi']:.2f}]",
            }
        )

    return {
        "mode": "physical_conditions",
        "baseline": baseline_summary,
        "best_manifest": best_manifest,
        "best_sim": best_sim,
        "improvement_s": improvement_s,
        "improvement_pct": improvement_pct,
        "feasible": best_feas,
        "evaluations": evaluations,
        "parameter_changes": changes,
    }
