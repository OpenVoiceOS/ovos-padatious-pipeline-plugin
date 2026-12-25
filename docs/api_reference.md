# From Python

<!-- agent-hint
covers: IntentContainer, DomainIntentContainer, MatchData, the command line
source: ovos_padatious/intent_container.py, ovos_padatious/domain_container.py, ovos_padatious/match_data.py, ovos_padatious/__main__.py
generated: no
verify: python3 docs/check_examples.py
see: docs/intent_format.md
-->

This page lists the public classes of `ovos_padatious`.
Use them to match text without OpenVoiceOS.

```python
from ovos_padatious import IntentContainer, DomainIntentContainer, MatchData
```

## IntentContainer

```python
IntentContainer(cache_dir=None, disable_padaos=False, inference_workers=None, pattern_cache_name="padaos-patterns.json")
```

`cache_dir` holds the trained models. The default is `mycroft/intent_cache` in the XDG data folder.

```python
IntentContainer.add_intent(name, lines, reload_cache=False, must_train=True, blacklisted_words=None, required_keywords=None)
IntentContainer.load_intent(name, file_name, reload_cache=False, must_train=True)
IntentContainer.add_entity(name, lines, reload_cache=False, must_train=True)
IntentContainer.load_entity(name, file_name, reload_cache=False, must_train=True)
IntentContainer.remove_intent(name)
IntentContainer.remove_entity(name)
IntentContainer.train(debug=True, force=False, single_thread=None, timeout=None, refresh=True)
IntentContainer.refresh()
IntentContainer.calc_intent(query)
IntentContainer.calc_intents(query)
IntentContainer.calc_exact_intents(query)
IntentContainer.clear()
IntentContainer.shutdown(wait=True)
IntentContainer.instantiate_from_disk()
IntentContainer.get_training_args()
IntentContainer.apply_training_args(data)
```

- Give an entity name without braces.
- `train` trains only what changed. A model with the same hash loads from the cache. `single_thread` and `timeout` are ignored.
- `refresh=False` skips the models that other intents made stale. Call `refresh()` after the last registration.
- Call `train` before you query. A query on an untrained container starts a background pass and waits up to 3 seconds.
- `calc_intent` returns the best match, or a `MatchData` with an empty `name`.
- `calc_intents` returns a match for each scored intent, in no fixed order.
- `calc_exact_intents` uses only the exact-match layer.
- `clear` empties the container. It does not delete the cache files.
- `instantiate_from_disk` reads `.intent` and `.entity` text files in `cache_dir`. The cache does not write these text files.
- `get_training_args` returns the recorded calls, and `apply_training_args` replays them.

## DomainIntentContainer

It holds one `IntentContainer` for each domain, and one that picks the domain.
The pipeline uses the skill id as the domain.

```python
DomainIntentContainer(cache_dir=None, disable_padaos=False, inference_workers=None)
```

```python
DomainIntentContainer.add_domain_intent(domain_name, intent_name, intent_samples, blacklisted_words=None, required_keywords=None)
DomainIntentContainer.add_domain_entity(domain_name, entity_name, entity_samples)
DomainIntentContainer.remove_domain_intent(domain_name, intent_name)
DomainIntentContainer.remove_domain_entity(domain_name, entity_name)
DomainIntentContainer.remove_domain(domain_name)
DomainIntentContainer.train(refresh=True)
DomainIntentContainer.calc_domain(query)
DomainIntentContainer.calc_domains(query)
DomainIntentContainer.calc_intent(query, domain=None)
DomainIntentContainer.calc_intents(query, domain=None, top_k_domains=2)
```

Without a `domain`, `calc_intents` searches the first `top_k_domains` domains that `calc_domains` returns, and sorts the matches by score.
`calc_domains` does not sort the domains by score ([issue #223](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/223)).

## MatchData

| Attribute | Content |
|---|---|
| `name` | The intent name. |
| `sent` | The query in lowercase tokens. An exact match gives a list. A neural match gives a string, with the `{slot}` name in place of each slot value. |
| `conf` | The score, from 0 to 1. |
| `matches` | The slot values, keyed by slot name. |

`result["query"]`, `"query" in result` and `result.get("query")` read the slot values.
An exact match keeps the case of the query in the values.
A neural match returns the values in lowercase.

## Command line

The module trains `.intent` and `.entity` files into a folder.
The name of a file, without the suffix, is the name of the intent or entity.

```bash
python -m ovos_padatious train intent_cache weather.intent weekday.entity
```

---
[← Prev](ovos_pipeline.md) · [Home](index.md) · [Next →](theory.md)
