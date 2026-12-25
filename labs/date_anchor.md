# Which day is pickup?

Beginner · [All labs](README.md) · [Notebook](date_anchor/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/date_anchor.py)

On Thursday, December 31, 2026, the camera desk receives this note.

> I'll pick up the camera next Thursday. Send a reminder next Tuesday.

Tuesday comes first on the calendar. Putting the camera on hold only until
Tuesday would leave the customer two days short.

```sh
python -m jev_cookbook.labs date_anchor --compare
```

## Follow the two mentions

Python finds “next” followed by a full English weekday name. It accepts
uppercase and lowercase ASCII letters and labels the matches in reading
order. One `Choice` asks which mention commits to pickup. It can also answer
`ask` if neither mention is a firm commitment.

| Note | Thursday | Tuesday | Ask | Result |
| --- | ---: | ---: | ---: | --- |
| Pickup and reminder | 0.94 | 0.04 | 0.02 | Pickup on 2027-01-07 |
| “I could pick up the camera next Thursday or next Tuesday. Let me check.” | 0.45 | 0.45 | 0.10 | Confirm which day is pickup |

Both runs make one call. A date needs a winning probability of at least 0.75
in this exercise. Even though the tied answer lists `day_1` as its choice,
the challenge leaves `details.pickup_date` empty.

The desk defines “next” as the first occurrence **after** receipt. Python
counts forward to the chosen weekday. When both weekdays are Thursday,
the offset is zero, so the desk adds seven days. Python handles the year change.

## When Jev chooses differently

The two cases differ in one input: the note. The confirmed note names one
pickup day, and the ambiguous note names two days that both look like pickup.
A live run draws every answer again, so Jev can choose a different mention
from the scripted one.

Python reads Jev's probability for each mention and for `ask`. It books a
date only when one mention reaches 0.75. Otherwise the outcome asks for
confirmation and gives no date. The date itself comes from counting forward,
not from Jev.

If Jev chooses the other mention on the confirmed note, read the note and
check which day the customer commits to. On the ambiguous note, a confident
`ask` and a tie end the same way: the outcome asks for confirmation and no
date is booked.

## Try it

In `run`, change the receipt date to `date(2026, 12, 30)`. The same Thursday
answer now means December 31, just one day later. The challenge still asks.

The script supplies both sets of probabilities offline. The matcher only
covers this weekday format. A note saying “tomorrow” stops before any call.

## Source

[TypeSafe's date extraction cookbook](https://docs.typesafe.ai/cookbooks/date_extraction_cookbook)
inspired the split between reading a note and resolving a date. Here the
camera desk sets its own rule for “next” and chooses among whole phrases.
