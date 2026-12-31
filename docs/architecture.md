# Architecture

<!-- agent-hint
covers: modules, threads, the model cache, fixed limits
source: ovos_padatious/opm.py, ovos_padatious/cache_store.py, ovos_padatious/training_manager.py, ovos_padatious/intent_container.py
generated: no
verify: python3 docs/check_examples.py
see: docs/ovos_pipeline.md
-->

This page is for a person who changes the plugin or looks after its cache.

## Modules

| Module | Role |
|---|---|
| `opm.py` | The pipeline plugin: bus handlers, normalization, training worker. |
| `intent_container.py` | `IntentContainer`, the engine for one language. |
| `domain_container.py` | `DomainIntentContainer`, one container for each domain. |
| `padaos.py` | The exact-match layer. |
| `intent_manager.py`, `entity_manager.py` | The sets of intents and entities. |
| `training_manager.py`, `train_data.py`, `trainable.py` | Hashes, training queue and training sentences. |
| `intent.py`, `simple_intent.py`, `entity.py` | The intent and entity networks. |
| `pos_intent.py`, `entity_edge.py` | Slot extraction. |
| `negatives.py` | Digests of the rows from other intents. |
| `fann.py`, `id_manager.py`, `util.py` | Network code, word ids, tokenizer and hashes. |
| `match_data.py` | `MatchData`, the result of a match. |
| `bracket_expansion.py` | Deprecated classes. Use `ovos_spec_tools.expand`. |
| `cache_store.py` | The files of the model cache. |

## Threads

The pipeline trains on one background worker, unless `instant_train` is on.
A query can also start a background pass of one container.
It takes a copy of the training data, and it swaps each trained model in when the model is ready.
Each intent container has a thread pool that scores the intents.
The match result cache holds 128 entries, and each registration or removal clears it.

## The model cache

The default folder is `mycroft/intent_cache` in the XDG data folder, usually `~/.local/share/mycroft/intent_cache`.
The environment variable `OVOS_CONFIG_BASE_FOLDER` replaces `mycroft` in this path.
Each language has a subfolder.
The options `domain_engine`, `stem` and `cast_to_ascii` add `_domain`, `_stemmer` and `_normalized` to the folder name.

```text
<intent_cache>/<lang>/
  .padatious-intent-cache        marker of a folder that the cache made
  <name>.hash                    hash of the training lines, written last
  <name>.intent.net  .intent.ids  .intent.seen
  <name>.pos  <name>.pos.<token>.<l|r>.net  .ids
  {<entity>}.hash  .intent.net  .intent.ids  .intent.seen
  {<entity>}.samples             the values for the exact entity score
  <skill_id>:{<entity>}.*        the same files for a skill entity
  padaos-patterns.json           regular expressions of lines and entity values
  padaos-patterns.json.lock
  .commit.lock
  .staging-<random>/             a save in progress
```

A model loads from the cache when its hash equals the hash of the registered lines.
The hash covers the lines and `TRAINING_FORMAT`, not the package version.
Change `TRAINING_FORMAT` when a change makes old models wrong. All models then train again.

A save goes into a staging folder first, and the hash moves in last.
Thus, a killed process leaves no hash, or a hash with complete files.
Commits of one process run one at a time.
Between processes, this needs a system with `flock`.

At start, the plugin removes staging folders and model files with no hash that are older than one hour.
When the entries of all languages are larger than `intent_cache_max_mb`, it removes entries in the order of their last use, the oldest first.
It removes entries down to 90 % of the limit.
It touches only folders that hold the marker.
With `persistent_intent_cache: false`, shutdown removes the temporary folder.
A process that is killed, or that exits while a training still runs, leaves this folder on disk.
Its name starts with `padatious-intent-cache-`, in the temporary folder of the system. No later start uses it or removes it.

Known limits of the cache:

- A save can wait with no time limit for a held commit lock ([issue 214](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/214)).
- The cleanup deletes the pattern file of a domain whose name holds `.pos.` or `.intent.` ([issue 213](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/213)).

## Fixed limits

These values are constants in the code. No configuration key changes them.

| Constant | Value | File | Meaning |
|---|---|---|---|
| `_TRAIN_DEBOUNCE_S` | `2.0` | `intent_container.py` | Quiet seconds before training. |
| `_TRAIN_MAX_DEFER_S` | `60.0` | `intent_container.py` | Longest wait for quiet. |
| `_REFRESH_QUIET_S` | `60.0` | `intent_container.py` | Quiet seconds before stale models train. |
| `FIRST_COMPILE_WAIT_S` | `3.0` | `intent_container.py` | Longest query wait for the first training. |
| `_COMPILE_BACKOFF_BASE_S` | `2.0` | `opm.py` | First retry delay. |
| `_COMPILE_BACKOFF_CAP_S` | `300.0` | `opm.py` | Longest retry delay. |
| `_COMPILE_MAX_CONSECUTIVE_FAILURES` | `5` | `opm.py` | Failures before the worker stops. |
| `_EPHEMERAL_SHUTDOWN_WAIT_S` | `30.0` | `opm.py` | Shutdown wait for training with a temporary cache. |
| `_INTENT_CACHE_SIZE` | `128` | `opm.py` | Entries of the match result cache. |
| `PADAOS_ENTITY_INLINE_CAP` | `64` | `padaos.py` | Largest entity in a regular expression. |
| `SAVE_LOCK_WAIT_SECONDS` | `2.0` | `padaos.py` | Wait for the pattern file lock. |
| `ENTITY_NET_TRAINING_CAP` | `128` | `entity.py` | Most own values, and most values of other entities, that train an entity network. |
| `ENTITY_HINT_FLOOR` | `0.8` | `pos_intent.py` | Lowest entity score in a slot. |
| `STALE_STAGING_SECONDS` | `3600.0` | `cache_store.py` | Age of a staging folder that is removed. |
| `TRAINING_FORMAT` | `"2.3"` | `training_manager.py` | Part of each model hash. |

---
[← Prev](theory.md) · [Home](index.md)
