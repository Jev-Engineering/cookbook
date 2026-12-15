"""Quantities the notebook and README state in words about this recipe's committed fixtures and
structure. Each test re-derives the quantity from the fixtures or helpers and checks the prose
still states that number, so editing either side alone fails here."""

import json
from pathlib import Path

from jev_cookbook import get_backend, load_helpers
from jev_cookbook.fixtures import load_inputs, load_labels, responses_path, select_split

RECIPE = Path(__file__).resolve().parent.parent
helpers = load_helpers(RECIPE)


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


def test_six_features():
    """The prose says there are six features, six questions and six thresholds."""
    assert len(helpers.FEATURES) == 6
    assert len(helpers.build_questions()) == 6
    labels = load_labels(RECIPE)
    assert {len(record["features"]) for record in labels.values()} == {6}
    _states(
        NOTEBOOK,
        "A fixed list of six semantic features",
        "Jev answers all six as independent",
        "the six features, the split that each text belongs to",
        "There are six questions",
        "because the six outcomes are not mutually exclusive",
        "one five-or-six-way",
        "Python builds all six from one fixed list",
        "one text's six typed answers",
        "The six answers below are decided together",
        "Jev supplies six independent probabilities",
        "Each of the six thresholds is chosen separately",
        "applies all six comparisons at once",
        "pooled across all six features",
        "the six thresholds, the baseline, the classifier",
        "never computed from the six features",
        "each text carries six feature decisions",
        "Pooled across all six features",
        "beside the six per-feature ones above",
        "rather than six times",
        "with none of the six features present",
        "neither the six thresholds nor the baseline",
        "32 texts times six features",
        "with the six feature values",
        "the pattern this recipe applies six times",
    )
    _states(
        README,
        "Jev answers six independent",
        "composes the six into a feature vector",
        "all six features' propositions together",
        "Each scored text carries six feature decisions",
        "spread across all six features",
        "over the six composed features",
        "none of the six features present",
    )


ALPHA_GRID = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0)


def test_the_frozen_smoothing_constant_ties_with_two_larger_constants_on_test():
    """The prose says the frozen smoothing constant is tied on test with two larger constants."""
    backend = get_backend(fixtures=responses_path(RECIPE))
    questions = helpers.build_questions()
    examples = load_inputs(RECIPE)
    labels = load_labels(RECIPE)
    answers = {e.id: backend.decide(helpers.build_state(e.fields), questions) for e in examples}
    validation = select_split(examples, "validation")
    gold = {name: [labels[e.id]["features"][name] for e in validation] for name in helpers.FEATURES}
    noul = {name: [answers[e.id][name].noul for e in validation] for name in helpers.FEATURES}
    thresholds = helpers.select_feature_thresholds(gold, noul)

    def rows(split):
        chosen = select_split(examples, split)
        vectors = [
            helpers.feature_vector(helpers.compose_features(answers[e.id], thresholds))
            for e in chosen
        ]
        return vectors, [labels[e.id]["escalate"] for e in chosen]

    train_vectors, train_targets = rows("train")
    test_vectors, test_targets = rows("test")

    def test_accuracy(alpha):
        model = helpers.fit_naive_bayes(train_vectors, train_targets, alpha=alpha)
        predicted = [helpers.predict_naive_bayes(model, vector) for vector in test_vectors]
        return sum(p == t for p, t in zip(predicted, test_targets, strict=True))

    frozen = helpers.LAPLACE_ALPHA
    best = test_accuracy(frozen)
    assert best == max(test_accuracy(alpha) for alpha in ALPHA_GRID)
    tied = [alpha for alpha in ALPHA_GRID if alpha != frozen and test_accuracy(alpha) == best]
    assert len(tied) == 2
    assert all(alpha > frozen for alpha in tied)
    _states(NOTEBOOK, "tied there with two larger constants")
