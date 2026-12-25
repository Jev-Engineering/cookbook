# Wait for the end of a voice request

Intermediate · [All labs](README.md) · [Notebook](end_of_turn/notebook.ipynb) · [Implementation](../src/jev_cookbook/labs/end_of_turn.py)

A speaker pauses after “Send a message to” and then adds “Sarah saying I
have the map.” When should a voice assistant stop listening? This offline lab
uses scripted text and a simulated clock. It records no audio and sends no
messages.

```sh
python -m jev_cookbook.labs end_of_turn --compare
```

## Follow the challenge in arrival order

Each revision gets one `Noul` question about whether the request sounds
complete. Python queues the replies by delivery time. A new revision starts
a fresh 800 ms silence timer and invalidates all earlier judgments. New words
win a tie with a reply or a timeout.

1. At 0 ms the text reads “Send a message.” The scripted probability of a
   complete request is 0.90, but the reply takes 520 ms.
2. At 100 ms the speaker adds “to.” This reply arrives at 180 ms with 0.06.
   A probability below 0.30 extends the wait to 1,800 ms after the last words.
3. The reply at 520 ms belongs to the first revision. Python discards it,
   even though its probability would otherwise be high enough to stop.
4. The revision naming Sarah gets 0.96 after 90 ms. At 0.85 or above Python
   can end the turn once at least 240 ms have passed since the latest words.

| Simulated time from start | Default | Challenge |
| --- | ---: | ---: |
| Sarah’s name and the message arrive | 400 ms | 1,400 ms |
| A fixed silence timer would stop | 1,200 ms | 900 ms |
| The lab stops | 640 ms | 1,640 ms |

Both runs make three calls. Add `--trace` to see their requests and replies.
In the challenge, `silence_only_cut_off` is true
because the fixed timer expires before Sarah’s name arrives. The lab keeps
the complete text. These times illustrate the policy with invented delays.

## Try it

Change the reply for “Send a message to” from `0.06` to `0.50`. An uncertain
answer keeps the ordinary timer, as does a reply that arrives too late. The
challenge now stops at 900 ms after two calls, with `cut_off` set to true.

## Sources

[Jev Voice Turn](https://github.com/dabit3/jev-experiments/tree/main/jev-voice-turn)
inspired the hesitation before a name and the stale reply check. Its
[turn policy](https://github.com/dabit3/jev-experiments/blob/main/jev-voice-turn/Sources/TurnPolicy.swift)
combines a minimum pause with a longer wait for unfinished speech.
[LiveKit’s guide to turns](https://docs.livekit.io/agents/logic/turns/)
explains how a voice application can also use acoustic cues.
