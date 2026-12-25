# Padatious

<!-- agent-hint
covers: what the pipeline plugin does, install, pipeline ids, configuration keys, one Python example
source: ovos_padatious/opm.py, ovos_padatious/intent_container.py, pyproject.toml, tests/test_container.py
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

This [OpenVoiceOS](https://openvoiceos.org/) pipeline plugin matches an utterance to an intent.
A skill gives example sentences for each intent.
The plugin matches those sentences exactly, and trains one small neural network for each intent.
It holds a fork of [padatious](https://github.com/MycroftAI/padatious) from Mycroft AI, written with numpy.

## Status

This plugin is legacy and gets limited maintenance.
Do not start a deployment with it.

- The network of an intent knows only the words of that intent. Each intent needs many worded variations.
- Each network trains against the sentences of all other intents. Training time grows with the number of sentences.

Use [ovos-m2v-pipeline](https://github.com/OpenVoiceOS/ovos-m2v-pipeline), a classifier-based intent engine, instead.
[nebulento](https://github.com/OpenVoiceOS/nebulento), a fuzzy-matching intent engine, is another choice.

## Install

```bash
uv pip install --prerelease=allow ovos-padatious
```

The package name on PyPI is `ovos-padatious`.
`--prerelease=allow` is necessary, because the stable release does not hold the numpy engine that these pages describe.
Run the command in the environment that runs OpenVoiceOS, then restart OpenVoiceOS.

## Where it goes in the pipeline

The entry point is `ovos-padatious-pipeline-plugin`, in the `opm.pipeline` group.
It gives three matcher ids for the `intents.pipeline` list of `mycroft.conf`.

| Pipeline id | A match needs a score higher than |
|---|---|
| `ovos-padatious-pipeline-plugin-high` | `conf_high` |
| `ovos-padatious-pipeline-plugin-medium` | `conf_med` |
| `ovos-padatious-pipeline-plugin-low` | `conf_low` |

The default `intents.pipeline` list of ovos-config holds this plugin.
That list shows the tiers in use.
To use another tier, put its id in the list.

## Configuration

```json
{
  "intents": {
    "ovos-padatious-pipeline-plugin": {
      "conf_high": 0.95,
      "conf_med": 0.8,
      "conf_low": 0.5,
      "stem": false,
      "cast_to_ascii": false
    }
  }
}
```

The plugin reads the section `intents.ovos-padatious-pipeline-plugin`.
When that section is absent or empty, it reads `intents.padatious`.
It does not merge the two sections.

| Key | Default | Effect |
|---|---|---|
| `conf_high` | `0.95` | Threshold of the `-high` id. A value of `0` is read as the default. |
| `conf_med` | `0.8` | Threshold of the `-medium` id. A value of `0` is read as the default. |
| `conf_low` | `0.5` | Threshold of the `-low` id. A value of `0` is read as the default. |
| `stem` | `false` | Stem the training sentences and the utterances. A slot value is then a stem. See [the languages](docs/matching.md#stemming). |
| `cast_to_ascii` | `false` | Remove punctuation and diacritical marks. See [the effects](docs/matching.md#text-normalization). |
| `disable_padaos` | `false` | Turn off the exact-match layer. See [the score limit](docs/matching.md#scores). |
| `domain_engine` | `false` | Score the skills first, then match the intents of two skills only. The engine takes the first two skills of the score list, and the list is not sorted by score ([issue #223](https://github.com/OpenVoiceOS/ovos-padatious-pipeline-plugin/issues/223)). |
| `instant_train` | `false` | Train an intent registration or removal at once, on the thread that delivers the message. |
| `inference_workers` | `null` | Worker threads of each intent container. A positive integer, or `null` for the Python default. |
| `intent_cache` | `null` | Folder for the trained models. `null` means `mycroft/intent_cache` in the XDG data folder. |
| `persistent_intent_cache` | `true` | `false` keeps the models in a temporary folder, so each start trains them again. |
| `intent_cache_max_mb` | `512` | Size limit of the model cache, checked at start. `0` means no limit. |
| `blacklisted_labels` | `[]` | Intent ids that the plugin does not train or match. An entry can be a glob, such as `my-skill.author:*`. |

## Example

The engine works without OpenVoiceOS.

```python
from ovos_padatious import IntentContainer

container = IntentContainer("intent_cache")
container.add_intent("song", ["play {song}"])
container.add_intent("news", ["play the news"])
container.train()

result = container.calc_intent("play the news")
print(result.name)  # news
print(result.conf)  # 1.0
```

## Documentation

| Page | What you get there |
|---|---|
| [What it matches](docs/matching.md) | Utterances with their matches, scores, languages and text normalization. |
| [Intent files](docs/intent_format.md) | The syntax of `.intent` and `.entity` files. |
| [In OpenVoiceOS](docs/ovos_pipeline.md) | Bus messages, session filters, context and training. |
| [From Python](docs/api_reference.md) | The classes and methods of the engine. |
| [How scoring works](docs/theory.md) | The two matching layers and the neural networks. |
| [Architecture](docs/architecture.md) | Modules, threads, the model cache and the fixed limits. |
| [OVOS technical manual](https://openvoiceos.github.io/beta-technical-manual/padatious-pipeline/) | The place of this plugin in OpenVoiceOS. |

## Credits

The engine comes from [Mycroft AI padatious](https://github.com/MycroftAI/padatious), by Matthew Scholefield.

## License

Apache 2.0. See [LICENSE](LICENSE).
