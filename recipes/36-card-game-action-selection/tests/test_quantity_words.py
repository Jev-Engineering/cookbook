"""Quantities the notebook and README state in words about this recipe's committed fixtures and
structure. Each test re-derives the quantity from the fixtures or helpers and checks the prose
still states that number, so editing either side alone fails here."""

import inspect
import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.evaluation import select_confidence_threshold
from jev_cookbook.fixtures import load_inputs, load_labels, select_split
from jev_cookbook.simulation import IllegalActionError

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)

# The coverage floor the notebook's selection cell passes (pinned against the notebook's own
# cell by tests/test_helpers.py).
MIN_COVERAGE = 0.75


def _normalised(text):
    return " ".join(text.split())


def _notebook_prose():
    nb = json.loads((RECIPE / "notebook.ipynb").read_text("utf-8"))
    return _normalised(
        "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    )


NOTEBOOK = _notebook_prose()
README = _normalised((RECIPE / "README.md").read_text("utf-8"))


def _states(text, *phrases):
    missing = [phrase for phrase in phrases if phrase not in text]
    assert not missing, f"the prose no longer states: {missing}"


def _backend():
    return get_backend(script=helpers.script, seed=helpers.SEED)


def _answers(backend, examples):
    return [
        helpers.decide_turn(backend, e.fields, helpers.legal_actions_from_hand(e.fields["hand"]))
        for e in examples
    ]


def _frozen_gate(backend, examples, labels):
    val = select_split(examples, "validation")
    answers = _answers(backend, val)
    return select_confidence_threshold(
        [a.choice == labels[e.id] for a, e in zip(answers, val, strict=True)],
        [a.confidence for a in answers],
        min_coverage=MIN_COVERAGE,
    )


def test_a_two_player_game():
    """The prose says Card Duel is a two-player game: the player and the opponent each hold a
    hand."""
    snapshot = helpers.CardDuel(seed=0).snapshot()
    hands = sorted(key for key in snapshot if key.endswith("_hand"))
    assert hands == ["opponent_hand", "player_hand"]
    assert len(hands) == 2
    _states(NOTEBOOK, "A two-player card game")


def test_two_demo_turns():
    """The prose says two demo turns are shown and never scored."""
    labels = load_labels(RECIPE)
    demo = [e for e in load_inputs(RECIPE) if e.split == "demo"]
    assert len(demo) == 2
    assert not any(e.id in labels for e in demo)
    _states(NOTEBOOK, "the two `demo` turns shown earlier")
    _states(README, "and the two demo turns", "(the two `demo` turns are not scored)")


def test_five_card_values_and_five_turns():
    """The prose says the prize order permutes the five card values over the five turns."""
    assert helpers.N_CARDS == 5
    result = helpers.play_game(helpers.rule_based_policy, seed=0)
    assert len(result.trajectory) == 5
    sim = helpers.CardDuel(seed=0)
    assert sorted(sim.snapshot()["prize_order"]) == [1, 2, 3, 4, 5]
    _states(NOTEBOOK, "a permutation of the five card values", "assigned to the five turns")


def _policies(backend, gate):
    return {
        "random": lambda seed: helpers.make_random_policy(f"{helpers.RECIPE_SLUG}:random:{seed}"),
        "rule": lambda seed: helpers.rule_based_policy,
        "gated": lambda seed: helpers.make_gated_policy(backend, gate),
        "raw": lambda seed: helpers.make_raw_policy(backend),
    }


def test_four_policies_two_of_them_model_driven():
    """The prose says whole games are played under four policies, two of them driven by the
    model (gated and ungated)."""
    policy_builders = {
        name: value
        for name, value in vars(helpers).items()
        if "policy" in name and inspect.isfunction(value)
    }
    assert set(policy_builders) == {
        "make_random_policy",
        "rule_based_policy",
        "make_gated_policy",
        "make_raw_policy",
    }
    assert len(policy_builders) == 4
    model_driven = [
        name
        for name, function in policy_builders.items()
        if "backend" in inspect.signature(function).parameters
    ]
    assert sorted(model_driven) == ["make_gated_policy", "make_raw_policy"]
    assert len(model_driven) == 2
    _states(NOTEBOOK, "under four policies", "at task level: four policies")
    _states(NOTEBOOK, "separates the four policies")
    _states(README, "two different model-driven policies")


def test_three_wrong_turns_clear_the_gate_on_test():
    """The prose says three wrong test turns clear the frozen gate anyway."""
    backend = _backend()
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    gate = _frozen_gate(backend, examples, labels)
    test = select_split(examples, "test")
    answers = _answers(backend, test)
    auto_played = [(a, e) for a, e in zip(answers, test, strict=True) if a.confidence >= gate]
    wrong = [e.id for a, e in auto_played if a.choice != labels[e.id]]
    assert len(auto_played) == 40
    assert len(wrong) == 3
    _states(NOTEBOOK, "three wrong turns clear it anyway")


def test_zero_illegal_actions_on_replay():
    """The prose says no illegal action was played: every validation and test game under every
    policy replays through Simulator.replay without a rejection."""
    backend = _backend()
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    gate = _frozen_gate(backend, examples, labels)
    seeds = sorted({e.fields["game_seed"] for e in examples if e.split in ("validation", "test")})
    illegal = 0
    replayed = 0
    for factory in _policies(backend, gate).values():
        for seed in seeds:
            result = helpers.play_game(factory(seed), seed=seed)
            try:
                helpers.CardDuel(seed=seed).replay(result.trajectory, seed=seed)
            except IllegalActionError:
                illegal += 1
            replayed += len(result.trajectory)
    assert replayed == 480
    assert illegal == 0
    _states(NOTEBOOK, "Zero illegal actions, independently reproved")
