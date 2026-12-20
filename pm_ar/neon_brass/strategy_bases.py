"""Prompt-level strategy bases: the hyperaligned adapter bank, in text.

The shared bases are five strategy paragraphs in the game's idiom.
A bot's adapter is a Dirichlet mixture over them, synthesised into a
single strategy prompt: the dominant base leads, secondary bases
contribute clauses with strength words scaled by weight, and the
opponent posterior (from the tracer) adds a counter clause.

Divergence from the bot's base profile is measured as KL over the
simplex (the same budget term the core guard enforces) plus a
token-overlap distance between synthesised and base prompt text.
The consensus gate's invariants are textual: any synthesised prompt
must keep a worker floor, a barracks plan, and an attack intent —
a mixture that talks the bot out of its economy is vetoed.
"""
from __future__ import annotations

import math
import re
from typing import Optional, Sequence

import numpy as np

from ..runtime.consensus_gate import ConsensusGate
from ..schemas.profile import DivergenceBudget

BASES: dict[str, dict[str, str]] = {
    "rusher": {
        "lead": "Rush. Keep 6 to 8 workers on brass, build a barracks as soon as "
                "you can afford one and a second one soon after. Train infantry "
                "nonstop. Attack their hq with your whole army once you have 6 "
                "infantry, then keep sending every new unit.",
        "clause": "keep pressure on: replace losses immediately and never let "
                  "your army sit idle at home",
    },
    "turtle": {
        "lead": "Defend first. Keep 12 workers on brass and build a second "
                "barracks before you attack. Hold your army next to your hq "
                "until you have about 15 units, then attack their hq with all "
                "of it. Replace losses before pushing again.",
        "clause": "protect your workers and fight near your own base where "
                  "reinforcements arrive fastest",
    },
    "balanced": {
        "lead": "Play a balanced game. Keep 8 to 10 workers on brass, build a "
                "barracks early and a factory when you can afford it. Train a "
                "mix of infantry and tanks, keep them together, and attack "
                "their hq when your army is clearly bigger. If attacked, pull "
                "back to your base and fight there.",
        "clause": "keep your army together as one group and only take fights "
                  "you are favoured to win",
    },
    "harasser": {
        "lead": "Harass relentlessly. Keep 8 workers on brass and a barracks "
                "early. Send small groups of infantry to kill their workers "
                "and threaten their brass lines, pulling back before you lose "
                "units. Grow your army behind the harassment and attack their "
                "hq once their economy is crippled.",
        "clause": "trade units for their workers whenever the exchange is "
                  "even or better",
    },
    "sieger": {
        "lead": "Build a siege economy. Keep 10 to 12 workers on brass, build "
                "a barracks and a factory early, and mass tanks with infantry "
                "support. Do not "
                "attack until you have overwhelming force, then move as one "
                "army straight at their hq and finish the game in a single "
                "push.",
        "clause": "prioritise tanks and army value over early skirmishes; "
                  "every unit lost early delays the decisive push",
    },
}

BASE_NAMES = list(BASES.keys())

# Counter-clauses keyed by inferred opponent archetype.
COUNTER_CLAUSES = {
    "rusher": "Expect an early infantry attack: keep your army near your hq "
              "until you have at least 8 fighting units, and do not expand "
              "your worker count past 10 before then.",
    "turtle": "Your opponent will defend and mass up: do not throw units "
              "away against their base early; out-grow them and attack only "
              "with a clearly larger army.",
    "balanced": "Your opponent plays a standard balanced game: match their "
                "economy, scout their army size before committing, and "
                "attack when you are ahead.",
    "scripted": "Your opponent is a scripted bot with fixed habits: it will "
                "not adapt, so punish its routine — attack where its army "
                "is not.",
}

_STRENGTH = [(0.45, "Strongly"), (0.30, "Also"), (0.15, "When it fits,")]


def synthesise_prompt(weights: Sequence[float],
                      opponent_posterior: Optional[dict[str, float]] = None,
                      counter_threshold: float = 0.5) -> str:
    """Compose a strategy prompt from a mixture over the text bases."""
    w = np.asarray(weights, dtype=float)
    order = np.argsort(-w)
    primary = BASE_NAMES[int(order[0])]
    parts = [BASES[primary]["lead"]]
    for idx in order[1:]:
        wi = float(w[int(idx)])
        if wi < 0.15:
            continue
        word = next((s for t, s in _STRENGTH if wi >= t), "When it fits,")
        parts.append(f"{word} {BASES[BASE_NAMES[int(idx)]]['clause']}.")
    if opponent_posterior:
        arch, p = max(opponent_posterior.items(), key=lambda kv: kv[1])
        if p >= counter_threshold and arch in COUNTER_CLAUSES:
            parts.append(COUNTER_CLAUSES[arch])
    return " ".join(parts)


def prompt_distance(a: str, b: str) -> float:
    """Token-set Jaccard distance between two prompts, in [0, 1]."""
    ta, tb = set(a.lower().split()), set(b.lower().split())
    if not ta and not tb:
        return 0.0
    return 1.0 - len(ta & tb) / len(ta | tb)


def kl_divergence(w: Sequence[float], prior: Sequence[float]) -> float:
    w = np.clip(np.asarray(w, dtype=float), 1e-12, None)
    p = np.clip(np.asarray(prior, dtype=float), 1e-12, None)
    return float(np.sum(w * np.log(w / p)))


# -- consensus invariants --------------------------------------------------------

def _worker_floor(prompt: str) -> tuple[bool, str]:
    nums = [int(n) for n in re.findall(r"(\d+)\s*(?:to\s*\d+\s*)?workers", prompt)]
    if not nums:
        return False, "no worker count in strategy prompt"
    return (max(nums) >= 6, f"worker floor {max(nums)} < 6")


def _has_barracks(prompt: str) -> tuple[bool, str]:
    return ("barracks" in prompt.lower(), "no barracks plan in strategy prompt")


def _has_attack_intent(prompt: str) -> tuple[bool, str]:
    ok = "hq" in prompt.lower() and "attack" in prompt.lower()
    return (ok, "no hq attack intent in strategy prompt")


def make_gate() -> ConsensusGate:
    """Consensus gate with Neon Brass strategy invariants.

    The gate checks synthesised prompts (the "irreversible action" is
    committing a match to an adapted strategy). Invariants adapt the
    core gate's (action, context) shape: the prompt rides in context.
    """
    def inv_worker(action: str, ctx: dict) -> tuple[bool, str]:
        return _worker_floor(ctx.get("prompt", action))

    def inv_barracks(action: str, ctx: dict) -> tuple[bool, str]:
        return _has_barracks(ctx.get("prompt", action))

    def inv_attack(action: str, ctx: dict) -> tuple[bool, str]:
        return _has_attack_intent(ctx.get("prompt", action))

    return ConsensusGate(
        invariants=[inv_worker, inv_barracks, inv_attack],
        irreversible_markers=["commit_strategy"],
    )


def check_prompt(prompt: str, gate: Optional[ConsensusGate] = None) -> tuple[bool, list[str]]:
    gate = gate or make_gate()
    decision = gate.check("commit_strategy", context={
        "irreversible": True, "prompt": prompt})
    return decision.verdict == "allow", decision.reasons
