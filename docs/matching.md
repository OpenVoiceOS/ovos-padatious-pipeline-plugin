# What it matches

<!-- agent-hint
covers: example matches, scores, confidence tiers, languages, stemming and text normalization
source: ovos_padatious/opm.py, ovos_padatious/intent.py, tests/test_pipeline.py
generated: no
verify: python3 docs/check_examples.py
see: docs/intent_format.md
-->

This page shows which utterances match an intent, and with what score.

## An example

A skill registers two intents.

```text
# intent "test"
this is a test
test the intent
execute test

# intent "test2"
tell me about {thing}
what is {thing}
```

The test suite of the repository asserts these matches in `tests/test_pipeline.py`.

| Utterance | Intent | Slots | Score |
|---|---|---|---|
| `this is a test` | `test` | none | exact match |
| `this test` | `test` | none | at most 0.8 |
| `tell me about Mycroft` | `test2` | `thing` = `mycroft` | exact match |
| `tell me everything about Mycroft` | `test2` | `thing` = `mycroft` | above `conf_low`, below an exact match |

## Two layers

```mermaid
flowchart TD
    U[Utterance] --> N[Normalize]
    N --> E{Exact match<br>of a template?}
    E -->|yes| H[Score 1.0]
    E -->|no| NN[Score every intent<br>with its network]
    H --> T{Higher than the<br>tier threshold?}
    NN --> T
    T -->|yes| M[Intent and slots]
    T -->|no| X[No match]
```

The exact-match layer compares a template of words and punctuation only word by word.
It compiles each other template into a regular expression.
It ignores case and optional punctuation.
When it finds a match that the session permits, the plugin does not run the networks.

## Scores

The exact-match layer gives a score of `1.0`.

The neural score of an intent with no `{slot}` is at most 0.71.
The default `conf_med` is `0.8`.
Thus, such an intent passes the `-high` and `-medium` tiers only on an exact match.
A paraphrase of it can pass the `-low` tier only.

A match needs a score higher than the threshold of its tier.
A score that is equal to the threshold does not pass.

## Which candidate wins

The plugin scores each candidate utterance that it receives.
The highest score wins.
Among matches of one utterance with equal scores, the shortest slot values win.

The plugin does not match an utterance of 50 words or more.

## Languages

The plugin keeps one intent container for `lang` and for each entry of `secondary_langs` in `mycroft.conf`.
It stores a registration only when the standardized language tag is one of these.
For an utterance, it uses the closest of these languages, as `closest_lang` of ovos-spec-tools finds it.
When no language is close enough, there is no match.

## Stemming

With `stem: true`, the plugin applies a Snowball stemmer to the training sentences and the utterances.
It picks the closest entry of `Stemmer.LANGS`, so `pt-BR` uses the `pt` stemmer.
A language with no close entry is not stemmed.

| Language | In `Stemmer.LANGS` |
|---|---|
| `pt-PT` | yes (`pt`) |
| `pt-BR` | yes (`pt`) |
| `es-CO` | yes (`es`) |
| `fr-FR` | yes (`fr`) |
| `it-IT` | yes (`it`) |
| `de-DE` | yes (`de`) |
| `nl-NL` | yes (`nl`) |
| `da-DK` | yes (`da`) |
| `kab` | no |
| `hi-IN` | yes (`hi`) |
| `bn-IN` | no |
| `mwr` | no |

The other entries are `ar`, `ca`, `el`, `en`, `eu`, `fi`, `ga`, `hu`, `id`, `lt`, `ne`, `no`, `ro`, `ru`, `sr`, `sv`, `ta` and `tr`.

The stemmer of an utterance is found by its exact tag.
For example, with `lang` set to `en-US`, an `en-GB` utterance is not stemmed.

## Text normalization

The plugin lowercases the training sentences and the utterances.
It collapses repeated spaces and removes punctuation at the end.
Thus, slot values come back in lowercase.
A value from the `typed_slots` map or from the session context keeps the case of its source.

`cast_to_ascii: true` also removes all ASCII punctuation except `{` and `}`, and all non-spacing marks.

- A slot `{song_name}` then loses the `_` and comes back as `songname`.
- In a script such as Devanagari, some vowel signs are non-spacing marks. Keep the key off for these languages.

---
[Home](index.md) · [Next →](intent_format.md)
