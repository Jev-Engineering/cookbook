# Jev Cookbook documentation

[Cookbook](../README.md) · [100 recipes](../README.md#the-recipes) · [25 decision labs](../labs/README.md) · [Glossary](glossary.md)

## Start here

1. [Install the cookbook](getting-started.md) and compare two corrections to a café order. No API key is needed.
2. [Open the guided workbook](../labs/notebook.ipynb) to see five worked comparisons, from ambiguous dates to a misplaced box.
3. Try a full notebook. [Classify a review](../recipes/01-sentiment-classification/README.md) or [spot a screenshot error](../recipes/61-screenshot-error-state-recognition/README.md). Both use `Choice`. A lab run with a key takes the flags in [two ways to run a lab](live.md#two-ways-to-run-a-lab); recipes read the environment instead, so unset the key and switch first.

## Build and evaluate a decision

| I want to… | Read |
| --- | --- |
| Understand what an offline result means | [Offline and live](offline-and-live.md) |
| Replay an answer or script a new one | [Backends](backends.md) · [Fixtures](fixtures.md) |
| Choose a threshold and check errors on held-out examples | [Evaluation](evaluation.md) |
| Simulate actions, queues or state changes | [Simulation](simulation.md) |
| Follow a target across crops or frames | [Multimodal track](multimodal-track.md) · [Image coordinates and frames](vision.md) |
| Draw repeatable test images | [Synthetic images and gallery](synthetic-images.md) |
| Opt in to the API and limit requests | [Live backend and recorder](live.md) |
| Add a predict-and-reset notebook for a decision lab | [Lab notebooks](lab-notebooks.md) |

## Contribute

Start with the [contribution guide](../CONTRIBUTING.md) and [working template](../recipes/_template/README.md). Use the [template walkthrough](recipe-template.md) and [notebook style guide](notebook-style.md) when writing an example.

For verification, see [development and tests](development.md), [notebook CI](notebook-ci.md) and [merge readiness](merge-readiness.md).
