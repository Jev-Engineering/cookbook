# Rebuild an outline from wrapped text

Easy · [All labs](README.md) · [Notebook](outline_reflow/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/outline_reflow.py)

A field note lost its headings and bullets during export. The line after
“Look for herons” reads “near the jetty.” Where should the line break go?

```sh
python -m jev_cookbook.labs outline_reflow --compare
```

Append `--json` to see both outlines and the rendered Markdown. Add `--trace`
to inspect the line pairs and their probabilities.

## Follow a line through both passes

The first pass asks a `Noul` question about each neighboring pair of nonblank
lines. A blank line always starts a new block. Python joins a pair at 0.80
or higher and keeps it separate at 0.20 or lower. Between those values it
keeps the break and marks the second line for review.

| Run | Lines 3 and 4 | Join probability | Result |
| --- | --- | ---: | --- |
| Default | “Look for herons” and “near the jetty.” | 0.98 | One sentence |
| Challenge | “Morning watch” and “Cove at dawn” | 0.50 | Two blocks, review line 4 |

The second pass shows each block and its neighbors to a `Choice` question.
The label can be a title, section heading, list item or ordinary text.
A winning probability below 0.80 leaves the block as prose and flags it.
Python adds the Markdown marks and extracts the headings into `details.outline`.

Both runs make five decisions about breaks. The default needs six more
decisions for the blocks and produces this Markdown in `details.markdown`.

```markdown
# Harbor survey

## Bird count

Look for herons near the jetty.

## What to pack

- Pocket guide
- Warm socks
```

The challenge needs seven block decisions. Check `details.review_lines` to
find the doubtful break in the original note, before Markdown adds spacing.

## When Jev joins a different pair

The two cases differ in one input: the text. The default wraps “Look for
herons” and “near the jetty.”; the challenge has “Morning watch” and “Cove at
dawn,” which may stand alone. A live run asks every join and every role again,
so any of them can come back differently.

Python joins a pair at 0.80 or higher and keeps it apart at 0.20 or lower. A
pair in between goes to review, and the second line of that pair is listed in
`review_lines`. A block whose role is below 0.80 becomes ordinary text and is
listed there too. A confident join is not listed at all.

If two lines you read as separate are joined, open the original lines and the
pair's probability in `--trace`. An empty `review_lines` means no join was
doubtful. It does not mean every join is right.

## Try it

Call `run(challenge=True, pair_join=0.8)`, which sets the scripted join
probability for “Morning watch” and “Cove at dawn” from `0.5` to `0.8`. The
[notebook](outline_reflow/notebook.ipynb) makes the same change in a control
cell.

This offline exercise uses scripted answers and plain text without existing
Markdown. The cutoffs are examples for exploring the code.

## Source

TypeSafe's [structure recovery guide](https://docs.typesafe.ai/cookbooks/autoformat)
inspired the two passes. The guide batches each pass into one request.
Here each pair and each block has a separate trace entry so you can inspect
what changed between passes.
