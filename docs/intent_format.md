# Intent and entity files

<!-- agent-hint
covers: template syntax, .intent and .entity files, blacklisted words, required keywords
source: ovos_padatious/util.py, ovos_padatious/train_data.py, ovos_padatious/padaos.py, ovos_padatious/intent_container.py
generated: no
verify: python3 docs/check_examples.py
see: docs/matching.md
-->

This page gives the syntax of the sentences that define an intent.
Each line of a file is one template.

## Template syntax

The plugin expands templates with `ovos_spec_tools.expand`.
The grammar is [OVOS-INTENT-1](https://github.com/OpenVoiceOS/architecture/blob/dev/intent-1.md).

| Syntax | Meaning |
|---|---|
| `turn on the lights` | Literal words. Case does not matter. |
| `(turn on\|switch on) the lights` | One of the alternatives. |
| `[please] turn on the lights` | An optional part. `(please \|)` means the same. |
| `search for {query}` | A slot. The match returns its value as `query`. |

Write slot names with lowercase letters and underscores.
The exact-match layer and the context fill do not find a slot name with a digit.

The pipeline skips a line that breaks the grammar, with a warning, and keeps the other lines.
For example, it skips a line with only a slot, or with two adjacent slots.
When no line is valid, the pipeline does not add the intent to the engine.
A direct `IntentContainer` skips such a line for the networks only. The exact-match layer still reads it.
Thus, in a direct container, a line with only a slot can match any utterance with a score of 1.0.

Do not use `//` to disable a line. The exact-match layer still matches the words of such a line.
The networks do not train on it, except when the pipeline removes the `//` with `cast_to_ascii`.
`load_intent` reads a line that starts with `#` as a sentence, not as a comment ([issue 28](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/28)).

## Intent files

```text
turn on the [living room] lights
switch on [all] the lights
lights on
```

Load the file into a container, or give the lines in Python.

```python
container.load_intent("home.lights", "home.lights.intent")
container.add_intent("home.lights", ["turn on the lights", "lights on"])
```

A direct `IntentContainer` gives the raw line to the exact-match layer.
That layer reads `(a|b)` but it does not read `[x]` as optional.
In Python, write `(x|)` when the exact match must work without `x`.
The pipeline expands each template first, so both forms work there.

## Entity files

An entity file lists example values of a slot.

```text
monday
tuesday
wednesday
```

```python
container.add_intent("weather", ["will it rain on {weekday}"])
container.load_entity("weekday", "weekday.entity")
container.train()
```

The values are hints.
A value that is not in the list can still match, usually with a lower score.
A listed value gets the full entity score.

For the networks, a skill-scoped entity (`<skill_id>:<name>`) applies before a global entity of the same name.
In the exact-match layer, the order of the first registration decides: the entity that was registered later applies.

## Blacklisted words and required keywords

```python
container.add_intent("play_music", ["play {song}"], blacklisted_words=["video"])
container.add_intent("howto", ["how do i {query}"], required_keywords=["wikihow", "wiki how"])
```

- The first intent never matches an utterance with the word `video`.
- The second intent matches only an utterance with `wikihow` or `wiki how`.

Both lists match whole words.
They apply to the exact match and to the neural match, and only to their own intent.
On the bus, the fields are `blacklisted_words` (legacy topic) or `blacklist` (template topic), and `required_keywords`.

## The `#` and `:0` forms

`#` stands for a digit. It is deprecated, and the engine logs a warning for it.
Use a `{slot}` instead.
The pipeline removes a `#` at the end of a line before it trains.

`:0` stands for one word in the exact-match layer.

---
[← Prev](matching.md) · [Home](index.md) · [Next →](ovos_pipeline.md)
