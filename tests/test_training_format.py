# Copyright 2026 OpenVoiceOS
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A change of the trained models must come with a decision about TRAINING_FORMAT."""
import hashlib
from pathlib import Path

from ovos_padatious.intent_container import IntentContainer
from ovos_padatious.training_manager import TRAINING_FORMAT

#: TRAINING_FORMAT, and the digest of the files that it saves for the lines below.
#: Training steps depend only on the sign of a gradient, so the digest is the
#: same with each numpy build and each Python version.
KNOWN = ("2.3", "b87540aecc16cbc5174920cfcdb386df690a6531c63559aef6794d6e9c8017df")

#: One slot per intent: the saved order of two slots changes with the hash seed.
INTENTS = {
    "music": ["play {song}", "play {song} by the band", "put on some music"],
    "light": ["turn the light on", "turn (off|down) the light in {room}"],
    "timer": ["set a timer for 5 minutes"],
}


def test_changed_models_need_a_decision_about_the_training_format(tmp_path):
    container = IntentContainer(str(tmp_path), disable_padaos=True)
    for name, lines in INTENTS.items():
        container.add_intent(name, lines)
    container.add_entity("room", ["kitchen", "living room"])
    assert container.train(debug=False)
    container.shutdown()

    digest = hashlib.sha256()
    models = sorted(path for path in Path(tmp_path).rglob("*")
                    if path.suffix in (".net", ".ids", ".pos", ".samples"))
    for path in models:
        digest.update(path.relative_to(tmp_path).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")

    # 3 intents and 1 entity, 2 slots with 2 networks each
    assert len([path for path in models if path.suffix == ".net"]) == 8
    assert (TRAINING_FORMAT, digest.hexdigest()) == KNOWN, (
        "The trained models or their files changed. If a model from an older cache is no longer good, "
        "raise TRAINING_FORMAT in training_manager.py. Then put the new pair in KNOWN.")
