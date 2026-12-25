# How scoring works

<!-- agent-hint
covers: the exact-match layer, the intent networks, slot extraction, stale models
source: ovos_padatious/padaos.py, ovos_padatious/simple_intent.py, ovos_padatious/entity_edge.py, ovos_padatious/pos_intent.py, ovos_padatious/negatives.py
generated: no
verify: python3 docs/check_examples.py
see: docs/architecture.md
-->

This page tells how the engine gets a score for an utterance.

## The exact-match layer

`padaos.py` compares a template of words and punctuation only with the words of the query.
A template with a digit, a slot, a group, or one of `#`, `:`, `\` or `~` becomes a regular expression.

- `(a|b)` becomes a group of alternatives.
- `{name}` becomes a named capture group, limited to the entity values when an entity is registered.

Both forms of the comparison ignore case, and spaces and punctuation are flexible.

An entity with more than 64 values does not go into the expression.
The slot captures any text, and the engine then checks the value against the entity.
An unlisted value goes to the networks.

## The intent networks

Each intent has one network with layers `[vocabulary, 10, 1]`.
`fann.py` runs and trains it with numpy, and writes the `FANN_FLO_2.1` file format.

The input of a sentence holds these values.

1. A `1.0` for each word of the sentence that the intent knows.
2. The share of unknown words.
3. The sentence length divided by 1, 2, 3 and 4.

A digit in a number counts as `#`, so `42` and `99` are the same word.
Word order does not count.

When the sentence has no known word and the intent has no slot, the score is 0.

### Training rows

| Row | Target |
|---|---|
| A sentence of the intent | 1.0 |
| Each word alone | Its share of the cubed word lengths. A slot gets 0. |
| A sentence of the intent with `:null:` words at the start or the end | 0.6 |
| A sentence of another intent | 0.0 |
| A sentence of the intent with each slot replaced by `:null:` | 0.0 |
| An empty sentence, and `:null:` alone | 0.0 |

Equal inputs are merged, and the highest target wins.

The engine makes up to 10 attempts of up to 1000 epochs each.
It keeps the best attempt.
It stops when no row is out of the limit of 0.1, or when an attempt is not better.
The start weights come from the training rows, so the same rows in the same order give the same model.
The pipeline does not keep the order of the sentences.
Thus, two trainings of the same skill can give different scores.

## Slot extraction

Each slot of an intent has two small networks, one for its left edge and one for its right edge.
Each has layers `[vocabulary, 3, 1]`.
The input holds each known word on that side, weighted by the inverse of its distance.
It also holds the inverse of the distance to the sentence boundary on that side.

The engine tries every pair of positions.
Both edge scores must be at least 0.2.
The left position must not come after the right one, and the range must hold no other slot.

An entity gives a value score.
A listed value scores 1.0.
An unlisted value keeps at least 0.8, so an entity does not close the set of values.

With slot bonus `sqrt(edge score * entity score) - 0.5` for each slot, the score of a match is:

```text
score = sqrt((mean bonus + 0.5) * sentence score)
```

With no slot, the mean bonus is 0, so the score is at most 0.71.

## Domains

With `domain_engine`, one network set scores the skills first.
The plugin then scores only the intents of two skills: the first two of the skill score list.
The list is not sorted by score ([issue #223](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/223)).

## Stale models

A change in one intent can change the negative rows of another.
`negatives.py` keeps a digest of those rows for each network, in the `.intent.seen` file.
`refresh` trains again only the networks whose digest differs.

A removed skill leaves its lines in the other models. The engine finds this only after it gets an intent or entity with lines that those models have not seen.
For an entity with more than 128 values, or with more than 128 values in other entities, the engine trains on a sample.
A change can move that sample without an added row, and then the entity is not trained again.

---
[← Prev](api_reference.md) · [Home](index.md) · [Next →](architecture.md)
