# Copyright 2017 Mycroft AI, Inc.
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
import json
import os
from abc import ABCMeta, abstractmethod
from typing import Dict, FrozenSet


class Trainable:
    __metaclass__ = ABCMeta

    def __init__(self, name, hsh=b''):
        self.name = name
        self.hash = hsh
        #: network -> digest of the negative rows that it was trained on
        self.rows: Dict[str, str] = {}
        #: ids of the registrations those rows come from (registration_id)
        self.seen: FrozenSet[int] = frozenset()

    def load_hash(self, prefix):
        if os.path.isfile(prefix + '.hash'):
            with open(prefix + '.hash', 'rb') as f:
                self.hash = f.read()

    def save_hash(self, prefix):
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        with open(prefix + '.hash', 'wb') as f:
            f.write(self.hash)

    def load_seen(self, prefix):
        """Read what save_seen wrote; without the file nothing counts as seen."""
        if os.path.isfile(prefix + '.intent.seen'):
            with open(prefix + '.intent.seen') as f:
                record = json.load(f)
            self.rows, self.seen = record['rows'], frozenset(record['seen'])

    def save_seen(self, prefix):
        with open(prefix + '.intent.seen', 'w') as f:
            json.dump({'rows': self.rows, 'seen': sorted(self.seen)}, f)

    def digest_rows(self, negatives, data):
        """The value of ``rows`` for networks trained on ``data``, indexed by ``negatives``."""
        return {'': negatives.digest(self.name)}

    def reuse(self, live):
        """Take over the networks of ``live``, trained on the same lines, whose rows are the same."""

    @abstractmethod
    def train(self, data):
        pass

    @abstractmethod
    def save(self, prefix):
        pass

    @classmethod
    @abstractmethod
    def from_file(self, name, folder):
        pass
