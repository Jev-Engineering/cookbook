# Preview a smart light command

Easy · [All labs](README.md) · [Notebook](smart_lights/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/smart_lights.py)

“Set the hall pendant to half brightness.” What happens if the speaker
changes just one word and asks for the **studio** pendant?

```sh
python -m jev_cookbook.labs smart_lights --compare
```

Append `--trace` to see each question, its answer and the resulting preview.

## Read one request four ways

One call asks four `Choice` questions together. Python reads intent first.
If the speaker is asking a question, the program ignores any guesses about
the room, device and action. For a command, each answer needs at least
0.80 probability. An unclear answer or a tie prompts clarification.
An explicitly unsupported answer stops the preview.

| Run | Intent | Room | Device | Action | Result |
| --- | --- | --- | --- | --- | --- |
| Default | command | hall | pendant | half | Preview at 50% |
| Challenge | command | studio | pendant | half | Reject unsupported combination |

Look up the pair of room and device in `SUPPORTED`. The hall pendant can
dim. So can the studio desk lamp. The studio pendant has a simple switch.
Even though each challenge answer has at least 0.97 probability, Python
rejects that specific combination and leaves `details.preview` empty.

For a supported command, Python converts the action to a percentage using
`BRIGHTNESS`. Both runs use offline scripted answers and a fictional
inventory. The program only returns a preview and never contacts a device.

## When Jev reads a different room

The two requests differ in one input: the room, hall or studio. The rest of
the request is the same. A live run asks all four questions again, so any
field can come back differently in either run.

Python needs 0.80 for each field. An unclear answer or a tie asks for
clarification and names the field. An explicit `other` or `unsupported` stops
at that field. Only a complete command reaches the support table, which
rejects a combination it does not list.

If a preview does not match the request, compare each field's answer in
`--trace` with the words of the request. A preview on the studio request means
at least one field was read differently from the words, because the studio
pendant cannot dim.

## Try it

Use `temporary(smart_lights, SUPPORTED=...)` to add `"half"` to the settings
for `("studio", "pendant")` for one run. The
[notebook](smart_lights/notebook.ipynb) does this in a control cell.

## Sources

TypeSafe's [smart home assistant demo](https://docs.typesafe.ai/demos/smart-home)
inspired the command questions. Its [speculative fan-out guide](https://docs.typesafe.ai/patterns/fan-out)
explains why the program can ask about a device before it knows whether
the user wants to control one.
