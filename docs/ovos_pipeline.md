# OVOS Pipeline Plugin

`PadatiousPipeline` integrates Padatious as a confidence-based intent matcher in the OVOS pipeline system.

## Entry Point

The plugin is registered via `setup.py` / `setup.cfg` entry points and discovered automatically by OVOS.

```
ovos.pipeline.padatious = ovos_padatious.opm:PadatiousPipeline
```

## Configuration

Place configuration under `"intent_boxes"` → `"ovos-padatious-pipeline-plugin"` in your OVOS `mycroft.conf`:

```json
{
  "intent_boxes": {
    "ovos-padatious-pipeline-plugin": {
      "conf_high": 0.95,
      "conf_med": 0.8,
      "conf_low": 0.5,
      "domain_engine": false,
      "instant_train": false,
      "intent_cache": "~/.local/share/mycroft/intent_cache",
      "persistent_intent_cache": true,
      "intent_cache_max_mb": 512,
      "inference_workers": 4,
      "disable_padaos": false,
      "cast_to_ascii": false,
      "stem": false,
      "blacklisted_labels": []
    }
  }
}
```

### Configuration Keys

| Key | Type | Default | Description |
|---|---|---|---|
| `conf_high` | `float` | `0.95` | Minimum confidence for `match_high`. |
| `conf_med` | `float` | `0.80` | Minimum confidence for `match_medium`. |
| `conf_low` | `float` | `0.50` | Minimum confidence for `match_low`. |
| `domain_engine` | `bool` | `false` | Use `DomainIntentContainer` instead of `IntentContainer`. Groups intents by skill for faster disambiguation. |
| `instant_train` | `bool` | `false` | Trigger training immediately after each intent registration instead of waiting for the `mycroft.skills.train` bus event. |
| `intent_cache` | `str` | XDG data home | Override the directory where trained models are cached. |
| `persistent_intent_cache` | `bool` | `true` | `false` keeps the trained models in a temporary directory that is deleted at shutdown, so every start trains every intent again. |
| `intent_cache_max_mb` | `number` | `512` | Pruning threshold for the model entries of the whole cache, every language included, checked at start: above it the cache loses its models that were used longest ago, down to 90 % of it. Each start also removes the network files that no hash owns and that are older than an hour, whatever this value is. The limit counts and removes only the plugin's own entries, in language directories that carry the `.padatious-intent-cache` marker; other files and directories under `intent_cache` are never counted or removed. Not a cap: the cache grows until the next start. `0` means no limit: no model is removed for size. A value that is not a finite number of at least 0 (a boolean, `inf`, `nan`, a negative number, a text that is not a number) logs a warning and uses `512`. |
| `inference_workers` | positive `int` | Python default | Maximum reusable worker threads **per `IntentContainer`** — not per language. Must be a positive integer (zero, negatives and booleans are rejected). With `domain_engine` enabled one language owns a domain-classifier container plus one container per domain, and each gets its own pool of this size, so the per-language ceiling is `inference_workers x (1 + domains)`. |
| `disable_padaos` | `bool` | `false` | Disable the fast regex exact-match layer (padaos). Only the neural network is used. |
| `cast_to_ascii` | `bool` | `false` | Strip accented characters and punctuation from utterances before matching. |
| `stem` | `bool` | `false` | Apply Snowball stemming to utterances and training samples. Improves recall for inflected languages. |
| `blacklisted_labels` | `list[str]` | `[]` | Intent labels excluded from training and matching. Each entry is either an exact `<skill_id>:<intent_name>` id or an fnmatch glob (e.g. `some-skill.openvoiceos:*` blacklists a whole skill). Applied both at registration, where a matching intent is never trained, and again at match emission, where a result whose label matches is filtered out. |

The pipeline resolves deterministic Padaos matches before scheduling neural
inference. Neural matching still runs when there is no allowed exact match, and
the public `calc_intents()` API continues to return both neural and exact
candidates.

### Cache directory suffixes

The actual cache path is modified automatically based on active options:

| Option active | Suffix appended |
|---|---|
| `domain_engine: true` | `_domain` |
| `stem: true` | `_stemmer` |
| `cast_to_ascii: true` | `_normalized` |

This allows switching between configurations without invalidating unrelated caches.

## Messagebus Events

The plugin subscribes to and emits the following events on the OVOS messagebus.

### Subscribed (incoming)

| Event | Handler | Description |
|---|---|---|
| `padatious:register_intent` | `register_intent` | Register a new intent from a skill. |
| `padatious:register_entity` | `register_entity` | Register a new entity from a skill. |
| `detach_intent` | `handle_detach_intent` | Remove a specific intent. |
| `detach_skill` | `handle_detach_skill` | Remove all intents belonging to a skill. |
| `intent.service.padatious.get` | `handle_get_padatious` | Parse an utterance and return the best intent. |
| `intent.service.padatious.manifest.get` | `handle_padatious_manifest` | Return a list of all registered intent names. |
| `intent.service.padatious.entities.manifest.get` | `handle_entity_manifest` | Return a list of all registered entity definitions. |
| `mycroft.skills.train` | `train` | Trigger training of all pending intents (asynchronous - see below). |
| `ovos.intent.register.template` | `handle_register_template` | Register an intent (OVOS-INTENT-4 §6). |
| `ovos.entity.register` | `handle_register_entity_spec` | Register an entity (OVOS-INTENT-4 §7). |
| `ovos.intent.deregister` | `handle_deregister_intent_spec` | Remove an intent. |
| `ovos.entity.deregister` | `handle_deregister_entity_spec` | Remove an entity. |
| `ovos.skill.deregister` | `handle_deregister_skill_spec` | Remove all intents and entities of a skill. |
| `ovos.intent.disable` | `handle_disable_intent_spec` | Stop an intent from matching and keep its registration (see below). |
| `ovos.intent.enable` | `handle_enable_intent_spec` | Make a disabled intent match again. |

### Emitted (outgoing)

| Event | When |
|---|---|
| `mycroft.skills.trained` | After training completes (or when there is nothing to train). |
| `intent.service.padatious.reply` | In response to `intent.service.padatious.get`. |
| `intent.service.padatious.manifest` | In response to `intent.service.padatious.manifest.get`. |
| `intent.service.padatious.entities.manifest` | In response to `intent.service.padatious.entities.manifest.get`. |

### Disable and enable an intent

The data of `ovos.intent.disable` and `ovos.intent.enable` needs `skill_id` (the
skill that owns the intent) and `intent_name` (without the `skill_id:` prefix).
The session in the context sets the scope. The `default` session is the local
device. A named session belongs to one client, for example a satellite.

| Context of the disable | The intent stops matching |
|---|---|
| no session, or `{"session": {"session_id": "default"}}` | in every session, satellites included |
| `{"session": {"session_id": "kitchen"}}` | in the session `kitchen` only |

**Skills of `ovos-workshop`:** the plugin cannot keep the scope for them. A
loaded `ovos-workshop` skill that has an intent with this `intent_name` removes
it on any disable, also when `skill_id` names another skill. The intent then
stops in every session, until an enable under any session restores it.

`kitchen` stands for the `session_id` in the context of a message that the
client sent.

An enable cancels only a disable that was sent under the same session. A second
registration keeps the intent disabled. The removal of the intent or of its
skill clears the disabled state in all sessions. A disable for an intent that is
not registered has no effect. The plugin ignores `lang` and sends no reply. The
manifest messages also list disabled intents.

## Training Is Asynchronous

Training and compiling always happen on a single background worker, never
on the thread that made a query or a registration — including a
container's very first pass ever, `mycroft.skills.train` (`train`, the
same method register handlers call), and `domain_engine: true`
(`DomainIntentContainer` mirrors the same rule for its cross-domain
container and every per-domain sub-container, including their shared
debounce/quiet-window logic). The one exception is `instant_train` mode:
an explicit, opt-in config flag that promises a registration is fully
trained by the time the triggering call returns, at the cost of blocking
that call for the full compile+train duration.

Outside `instant_train`, the `intent.service.padatious.get` getter and
every other match-path entry point NEVER wait for a compile - they answer
immediately from whatever state already exists. This holds while a compile
is actually in flight, not just between passes: the background pass builds
its regexes against a private snapshot and takes the padaos lock only to
snapshot and to publish, so neither a query nor a registration arriving mid-pass
- both delivered on the same bus thread - waits for it. What a match sees
in that window is the following:

- Before a container has EVER compiled, the padaos exact-match layer has
  nothing to contribute and answers no match at all, but the neural tier
  can still answer from a hash-cache-hit object it already loaded
  synchronously at registration time (see `TrainingManager.add`) - so a
  query in this window may get a real, if lower-confidence, match rather
  than a hard `None`.
- Once a compile has landed at least once, a **removal or a disable**
  (`detach_intent`/`detach_skill`, OVOS-INTENT-4 §8.5 enable/disable) is
  reflected immediately - a removed intent is dropped from the served
  state right away, and a disabled intent is filtered at match time by
  name - never waiting on a recompile to forget it.
- An **addition or a replacement** (a new intent/entity, or re-registering
  an existing name with different samples) only becomes matchable once the
  background pass actually compiles it. A replacement's OLD compiled
  template stops matching immediately, though - dropped the moment the
  new registration lands, the same as an outright removal - so a query in
  between never gets a stale match, only no match until the new content
  compiles. This holds at the pipeline's own query cache too: registering
  invalidates it right away, so a query answered from the old definition
  moments earlier does not keep echoing that answer until the next
  compile.
- A match answered "no match" before a container's first compile pass
  landed is not cached forever: the pass, however it was triggered
  (including one kicked off by the query itself rather than by
  `mycroft.skills.train`), invalidates that cached answer so the same
  utterance is re-evaluated fresh once the pass completes.

A lang whose compile keeps raising is retried with exponential backoff
(starting at 2 seconds, doubling, capped at 5 minutes) instead of at the
worker's normal debounce cadence. After enough consecutive failures for a
given language, that language stops retrying until a registration change
touches it again; `mycroft.skills.trained` is only ever emitted for a pass
that actually trained something, never for one that raised.

A test or tool that registers something and needs to query it
deterministically right afterward — without polling internal container
flags — can call `PadatiousPipeline.wait_until_trained(timeout=...)`. It
joins the background worker (spawning one if none is running, then
waiting on it) and never trains on the calling thread itself, so the
`timeout` is honoured even while a pass is already in flight; it returns
`False` rather than hanging past the deadline. This is a synchronization
helper for tests and tooling; production skills should rely on
`mycroft.skills.trained` instead.

## Multilingual Support

The pipeline maintains a separate `IntentContainer` per language. Languages are taken from the OVOS `lang` and `secondary_langs` core configuration keys.

When matching, the pipeline finds the closest registered language with `ovos_spec_tools.closest_lang` (a distance of 10 or less is accepted).

```json
{
  "lang": "en-US",
  "secondary_langs": ["de-DE", "fr-FR"]
}
```

## Stemming Support

When `stem: true` is set, a `Stemmer` wrapping [Snowball](https://snowballstem.org/) is created per language. Supported language codes:

`ar`, `eu`, `ca`, `da`, `nl`, `en`, `fi`, `fr`, `de`, `el`, `hi`, `hu`, `id`, `ga`, `it`, `lt`, `ne`, `no`, `pt`, `ro`, `ru`, `sr`, `es`, `sv`, `ta`, `tr`

Utterances for unsupported languages are passed through without stemming.

## Confidence Tiers

The OVOS pipeline calls matchers at three confidence levels in sequence:

1. `match_high` (≥ `conf_high`, default 0.95): very confident matches
2. `match_medium` (≥ `conf_med`, default 0.8): good matches
3. `match_low` (≥ `conf_low`, default 0.5): lower-confidence fallback

Exact regex matches from the padaos layer always receive a confidence of `1.0` and will therefore always satisfy `match_high`.

## Word Limit

Utterances longer than **50 words** are silently skipped to avoid excessive computation. This limit is not configurable.

---
[← API Reference](api_reference.md) · [Home](README.md) · [Architecture →](architecture.md)
