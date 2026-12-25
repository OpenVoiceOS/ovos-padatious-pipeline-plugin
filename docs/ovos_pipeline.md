# In OpenVoiceOS

<!-- agent-hint
covers: bus topics, match result, session filters, context, training
source: ovos_padatious/opm.py
generated: no
verify: python3 docs/check_examples.py
see: docs/architecture.md
-->

This page tells how the `PadatiousPipeline` plugin talks to the rest of OpenVoiceOS.
The [README](../README.md#where-it-goes-in-the-pipeline) gives the pipeline ids and the configuration keys.
The old ids `padatious_high`, `padatious_medium` and `padatious_low` are mapped to these ids by ovos-core.

## Bus messages that the plugin reads

A skill registers its intents on one of two sets of topics.
The plugin reads both, and one name from both sets is one intent.

| Topic | Handler | Purpose |
|---|---|---|
| `padatious:register_intent` | `register_intent` | Register an intent (legacy topic). |
| `padatious:register_entity` | `register_entity` | Register an entity (legacy topic). |
| `ovos.intent.register.template` | `handle_register_template` | Register an intent. |
| `ovos.entity.register` | `handle_register_entity_spec` | Register an entity. |
| `ovos.intent.deregister` | `handle_deregister_intent_spec` | Remove an intent. |
| `ovos.entity.deregister` | `handle_deregister_entity_spec` | Remove an entity. |
| `ovos.skill.deregister` | `handle_deregister_skill_spec` | Remove all intents and entities of a skill. |
| `ovos.intent.enable` | `handle_enable_intent_spec` | Enable an intent for one session. |
| `ovos.intent.disable` | `handle_disable_intent_spec` | Disable an intent for one session. |
| `detach_intent` | `handle_detach_intent` | Remove an intent (legacy topic). |
| `detach_skill` | `handle_detach_skill` | Remove all intents of a skill (legacy topic). |
| `mycroft.skills.train` | `train` | Start training. |
| `intent.service.padatious.get` | `handle_get_padatious` | Ask for the best intent of an utterance. |
| `intent.service.padatious.manifest.get` | `handle_padatious_manifest` | Ask for the intent names. |
| `intent.service.padatious.entities.manifest.get` | `handle_entity_manifest` | Ask for the entity registrations. |

The plugin does not read `ovos.intent.register.keyword`.

- A legacy registration needs `skill_id` in the message context.
- A template registration needs `skill_id` and `intent_name` or `entity_name` in the data, and `samples`.
- The plugin removes a `.intent` suffix from an intent name.
- A deregistration ignores `lang` and acts on all languages ([issue 150](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/150)).
- With `domain_engine: true`, a deregistration does not remove an entity from the engine.

## Bus messages that the plugin sends

| Topic | When |
|---|---|
| `mycroft.skills.trained` | A training pass succeeds, or there is nothing to train. |
| `intent.service.padatious.reply` | Answer to `intent.service.padatious.get`. |
| `intent.service.padatious.manifest` | Answer to the manifest question. |
| `intent.service.padatious.entities.manifest` | Answer to the entity manifest question. |

The `get` question applies no threshold, no stemming and no `cast_to_ascii`.

## Match result

A match has these values.

| Field | Value |
|---|---|
| `match_type` | The intent name, such as `<skill_id>:<intent_name>`. |
| `match_data` | The slot values. |
| `skill_id` | The part of the name before the first `:`. |
| `utterance` | The normalized utterance. |

## Session filters

The plugin skips the intents in `session.blacklisted_intents` and the skills in `session.blacklisted_skills`.

`ovos.intent.disable` applies to the session of the message only.
A disable under the default session does not reach named sessions ([issue 219](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/219)).

## Context and typed slots

A registration can carry `requires_context` and `excludes_context`.
The plugin drops a match when the session context does not satisfy them.

When the utterance gives no value for a declared slot, the session context can fill it.

A registration can list values that a slot must not take, in `slot_blacklist`.
The plugin drops a slot value that is equal to such a value, then the context can fill the slot.
This comparison fails for a value that normalization changes ([issue 220](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/220)).

For a typed slot such as `{number:count}`, the plugin reads the `typed_slots` map of the utterance message.
The plugin looks for each listed value in the normalized utterance, at the position that the map gives.
When it finds a value of that type there, the slot must overlap such a value.
A listed value that normalization changes or moves does not cause the plugin to drop a match. Examples are a value with an uppercase letter, and a value after a word that the stemmer made shorter.
When the slot overlaps a listed value, the slot takes that value, in the case of the utterance.
A slot value that does not occur in the utterance, for example a stem, stays as it is.

## Training

A registration starts a background worker.
The worker waits until no registration arrives for 2 seconds, then trains.
It waits 60 seconds at most.
`mycroft.skills.train` starts the same worker.

Queries do not wait for training, with one exception.
Before the first training of a language ends, a query can wait up to 3 seconds.
After that, the old models answer while the worker trains their replacements.
A removed intent stops matching at once.
An added intent matches after its training.
A changed intent loses its old exact match at once, and keeps its old network until the replacement is ready.

After 60 seconds without a registration, the worker trains again the models that other intents made stale.

With `instant_train: true`, an intent registration, removal or deregistration trains on the calling thread.
An entity registration still trains in the background.

When the training of a language fails, the worker tries again after 2 seconds, then doubles the delay.
The delay is at most 300 seconds.
After 5 failures in a row, it stops until a registration changes that language.

A test or a tool can wait for training with `PadatiousPipeline.wait_until_trained(timeout=...)`.
It returns `False` when the time ends first.

---
[← Prev](intent_format.md) · [Home](index.md) · [Next →](api_reference.md)
