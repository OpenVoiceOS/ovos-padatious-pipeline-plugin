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
"""What the lines of the other intents look like to the network of one intent.

A network has one input per word of its own intent. Of a negative line it sees
only which of those words occur, how many other words there are, and the
length. Many different lines are therefore the same training row, and a line
that adds no row does not change the network.
"""
from typing import Dict, List

import numpy as np
from xxhash import xxh64_digest, xxh64_intdigest

from ovos_padatious.id_manager import IdManager
from ovos_padatious.train_data import TrainData

# odd constants that keep the three parts of a row apart in one 64-bit value
_MIX_WORDS = np.uint64(0x9E3779B97F4A7C15)
_MIX_KNOWN = np.uint64(0xC2B2AE3D27D4EB4F)


class Negatives:
    """The lines of every registered intent, indexed by word.

    Args:
        data (TrainData): The lines, not changed while this object is in use.
    """

    def __init__(self, data: TrainData) -> None:
        self._word_ids: Dict[str, int] = {}
        self._words_of: Dict[str, List[int]] = {}
        words, counts, starts, lengths, owners = [], [], [], [], []
        for owner, (name, sents) in enumerate(data.sent_lists.items()):
            own = set()
            for sent in sents:
                if not sent:
                    continue
                line: Dict[int, int] = {}
                for token in sent:
                    word = self._word_ids.setdefault(IdManager.adj_token(token), len(self._word_ids))
                    line[word] = line.get(word, 0) + 1
                own.update(line)
                starts.append(len(words))
                lengths.append(len(sent))
                owners.append(owner)
                words.extend(line)
                counts.extend(line.values())
            self._words_of[name] = list(own)
        self._owner = {name: i for i, name in enumerate(self._words_of)}
        self._words = np.array(words, np.intp)
        self._counts = np.array(counts, np.uint64)
        self._starts = np.array(starts, np.intp)
        self._lengths = np.array(lengths, np.uint64)
        self._owners = np.array(owners, np.intp)
        self._word_hashes = np.array([xxh64_intdigest(w.encode()) for w in self._word_ids], np.uint64)

    def digest(self, name: str) -> bytes:
        """Identify the set of negative rows that the network of ``name`` trains on.

        The order of the lines and of the intents does not change the result.
        """
        mine = self._words_of[name]
        others = self._owners != self._owner[name]
        if not others.any():
            return xxh64_digest(b"")
        hashes = np.zeros(len(self._word_ids), np.uint64)
        known = np.zeros(len(self._word_ids), np.uint64)
        hashes[mine] = self._word_hashes[mine]
        known[mine] = 1
        words_seen = np.add.reduceat(hashes[self._words], self._starts)
        known_seen = np.add.reduceat(known[self._words] * self._counts, self._starts)
        rows = (words_seen * _MIX_WORDS + known_seen) * _MIX_KNOWN + self._lengths
        return xxh64_digest(np.unique(rows[others]).astype("<u8").tobytes())
