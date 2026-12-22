# A café order with a correction

Beginner · [All labs](README.md) · [Implementation](../src/jev_cookbook/labs/cafe_cart.py)

A customer orders “A regular chai for Blue and a regular cocoa for Gold.”
Then they change one size. Either cup costs the same to upgrade. Can the
barista tell which drink to make large?

```sh
python -m jev_cookbook.labs cafe_cart --compare
```

## Read the order one cup at a time

The first call asks two `Choice` questions for Blue. The drink options are
chai and cocoa, and the sizes are regular and large. Each question also has
an `ask` option. The second call repeats the pair for Gold. Both runs start
with the same two regular drinks, worth 325 + 290 = 615 cents.

The third call sees that cart and asks for the cup and the new size together.

| Correction | Cup | Size | Result | Total in cents |
| --- | --- | --- | --- | ---: |
| “Make Blue a large.” | Blue (0.95) | large (0.98) | Quote $6.90 | 690 |
| “Make one of those large.” | ask (1.00) | large (0.98) | Clarify the correction | 615 |

Python needs a specific answer with at least 0.75 probability for **each**
field. A clear size alone leaves both cups unchanged. When both fields pass,
Python replaces one size and adds up the entire cart in integer cents. A
large drink adds 75 cents exactly once. Compare the third call's cart with
`details.cart` to see which cup changed.

## Try it

Change the large size in `SIZE_CENTS` from `75` to `100`. The same answers
now give a $7.15 quote. The challenge still shows 615 cents because both
drinks remain regular.

The answers are scripted offline. This lab handles one drink per named
cup and one size correction. It never sends an order or takes payment.

## Source

[TypeSafe's cart cookbook](https://docs.typesafe.ai/cookbooks/cart_from_primitives)
inspired the repeated menu questions. This café uses the cup names to
connect a later correction to an earlier item.
