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
"""What the lines of the other intents look like to the networks of one intent.

The network of an intent has one input per word of its own lines. Of a negative
line it sees only which of those words occur, how many other words there are,
and the length. The two networks of a slot have one input per word on their
side of the slot. Of each position in a negative line they see the distance to
those words and to the end of the line. Many different lines are therefore the
same training rows, and a line that adds no row does not change a network.
"""
from typing import Dict, Iterable, List

import numpy as np
from xxhash import xxh64_hexdigest, xxh64_intdigest

from ovos_padatious.id_manager import IdManager
from ovos_padatious.train_data import TrainData

# odd constants that keep the three parts of a row apart in one 64-bit value
_MIX_WORDS = np.uint64(0x9E3779B97F4A7C15)
_MIX_KNOWN = np.uint64(0xC2B2AE3D27D4EB4F)


def _mix(values: np.ndarray) -> np.ndarray:
    """Scramble 64-bit values, so that a sum of them identifies the set."""
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


class Negatives:
    """The lines of every registered intent, indexed by word.

    Args:
        data (TrainData): The lines, not changed while this object is in use.
    """

    def __init__(self, data: TrainData) -> None:
        self._word_ids: Dict[str, int] = {}
        self._words_of: Dict[str, List[int]] = {}
        words, counts, starts, lengths, owners = [], [], [], [], []
        # for each word of a line: where it is, first and last
        firsts, lasts = [], []
        for owner, (name, sents) in enumerate(data.sent_lists.items()):
            own = set()
            for sent in sents:
                if not sent:
                    continue
                line: Dict[int, int] = {}
                first: Dict[int, int] = {}
                last: Dict[int, int] = {}
                for i, token in enumerate(sent):
                    word = self._word_ids.setdefault(IdManager.adj_token(token), len(self._word_ids))
                    line[word] = line.get(word, 0) + 1
                    first.setdefault(word, i)
                    last[word] = i
                own.update(line)
                starts.append(len(words))
                lengths.append(len(sent))
                owners.append(owner)
                words.extend(line)
                counts.extend(line.values())
                firsts.extend(first.values())
                lasts.extend(last[word] for word in line)
            self._words_of[name] = list(own)
        self._owner = {name: i for i, name in enumerate(self._words_of)}
        self._words = np.array(words, np.intp)
        self._counts = np.array(counts, np.uint64)
        self._starts = np.array(starts, np.intp)
        self._lengths = np.array(lengths, np.uint64)
        self._firsts = np.array(firsts, np.intp)
        self._lasts = np.array(lasts, np.intp)
        self._positions = self._lengths.astype(np.intp)
        #: the line of each entry of _words
        self._line_of = np.repeat(np.arange(len(starts)), np.diff(starts + [len(words)]))
        #: number of the first position of each line, over all lines
        self._offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.intp)))
        #: for each position: its line, and its place in the line
        self._line_at = np.repeat(np.arange(len(lengths)), self._positions)
        self._place_at = np.arange(len(self._line_at)) - self._offsets[self._line_at]
        self._to_end = self._positions[self._line_at] - self._place_at
        self._owners = np.array(owners, np.intp)
        self._word_hashes = np.array([xxh64_intdigest(w.encode()) for w in self._word_ids], np.uint64)

    def digest(self, name: str) -> str:
        """Identify the set of negative rows that the network of ``name`` trains on.

        The order of the lines and of the intents does not change the result.
        """
        mine = self._words_of[name]
        others = self._owners != self._owner[name]
        if not others.any():
            return xxh64_hexdigest(b"")
        hashes = np.zeros(len(self._word_ids), np.uint64)
        known = np.zeros(len(self._word_ids), np.uint64)
        hashes[mine] = self._word_hashes[mine]
        known[mine] = 1
        words_seen = np.add.reduceat(hashes[self._words], self._starts)
        known_seen = np.add.reduceat(known[self._words] * self._counts, self._starts)
        rows = (words_seen * _MIX_WORDS + known_seen) * _MIX_KNOWN + self._lengths
        return xxh64_hexdigest(np.unique(rows[others]).astype("<u8").tobytes())

    def slot_digest(self, name: str, words: Iterable[str], direction: int) -> str:
        """Identify the set of negative rows that one side of a slot of ``name`` trains on.

        Args:
            name: The intent.
            words: The words that this network has an input for (EntityEdge.learn_words).
            direction: -1 for the left side of the slot, +1 for the right side.
        """
        known = np.zeros(len(self._word_ids), bool)
        known[[self._word_ids[w] for w in words if w in self._word_ids]] = True
        others = self._owners != self._owner[name]
        # EntityEdge.vectorize keeps the farthest place of a word that occurs twice
        places = self._lasts if direction > 0 else self._firsts
        entries = np.flatnonzero(known[self._words] & others[self._line_of])
        lines, places = self._line_of[entries], places[entries]
        # one row per position of a line; each word reaches the positions on its near side
        reach = places if direction > 0 else self._positions[lines] - 1 - places
        entry = np.repeat(np.arange(len(entries)), reach)
        distance = np.arange(len(entry)) - np.repeat(np.cumsum(reach) - reach, reach) + 1
        position = self._offsets[lines][entry] + places[entry] - direction * distance
        seen = np.zeros(self._offsets[-1], np.uint64)
        np.add.at(seen, position, _mix(self._word_hashes[self._words[entries]][entry]
                                       + distance.astype(np.uint64) * _MIX_WORDS))
        end = self._to_end if direction > 0 else self._place_at + 1
        # most positions see no known word: their row is only the distance to the end
        near = seen != 0
        ends = np.flatnonzero(np.bincount(end[~near & others[self._line_at]])).astype(np.uint64)
        rows = seen[near] * _MIX_KNOWN + end[near].astype(np.uint64)
        return xxh64_hexdigest(np.concatenate((ends, np.unique(rows))).astype("<u8").tobytes())
