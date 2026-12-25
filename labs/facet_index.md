# Refresh a product facet index

Easy · [All labs](README.md) · [Notebook](facet_index/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/facet_index.py)

A customer filters a stationery catalog for refillable writing tools. The
store has a rollerball (A), a fountain pen (B) and a ring notebook (C).
All three take refills. How do you keep the notebook out of the results and
the results current when a supplier changes a listing?

```sh
python -m jev_cookbook.labs facet_index --compare
```

## Follow a listing through two imports

A facet is a property shoppers can filter by. For each new listing, one call
asks a `Choice` for the shelf and two `Noul` questions for the refillable and
erasable tags. The notebook gets the `paper` shelf. SQLite joins shelf and tag
when you search, so only A and B match.

Python requires a winning shelf probability of at least 0.80. It adds each
tag at 0.80 or above and omits it at 0.20 or below. A less certain shelf or
an in-between tag sends the entire item to review and clears its tags.

On a second import, Python skips a product if its listing and policy version
both match the stored row. In the challenge the supplier reuses A for a
“Single-use pen with erasable ink.” SQLite replaces its shelf and all its
tags in one transaction.

| Run | Initial calls | Second import | Tags on A | Matches |
| --- | ---: | --- | --- | --- |
| Default | 3 | 0 calls | refillable | A, B |
| Challenge | 3 | 1 call for A | erasable | B |

## When Jev sorts a changed listing differently

The default and challenge runs differ in one input: the supplier replaces
listing A with a single-use erasable pen. The other two listings are the same.
A live run draws every answer again, so any listing can come back differently
in either run.

Python keeps a shelf only at 0.80 or higher, and a tag only at 0.80 or higher.
A shelf below 0.80, or a tag between 0.20 and 0.80, sends the whole item to
review and clears its tags. The outcome says how many items are waiting, and
`details.review` names them.

If an item lands on a different shelf, check it against the listing in
`--trace`. Items that are waiting are not in the match count, so read
`details.review` before you trust the number.

## Try it

Call `run(policy="v2")`. Both runs now make six calls. The scripted answers
stay the same. Bump this version when you want to apply revised rules to
unchanged listings. The [notebook](facet_index/notebook.ipynb) has a control
cell that sets the policy.

This offline example uses synthetic answers and an in-memory database. It
processes inserts and updates only. Removing a listing from a feed leaves its
stored row intact until the database closes.

## Source

[nexibeo’s product index](https://github.com/nexibeo/jev-cookbook/blob/3e0207dfcbab0043ef317df73ddc2343a094ef9c/recipes/02-database-indexing/index-products.mjs#L77-L106)
inspired the separate shelf and tag records. This exercise adds a version
check and a replacement that would otherwise leave a stale search result.
