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
import os
import struct
from abc import ABCMeta, abstractmethod
from typing import FrozenSet


class Trainable:
    __metaclass__ = ABCMeta

    def __init__(self, name, hsh=b''):
        self.name = name
        self.hash = hsh
        #: which negative rows the networks were trained on (Negatives.digest)
        self.negatives = b''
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
            with open(prefix + '.intent.seen', 'rb') as f:
                data = f.read()
            self.negatives = data[:8]
            self.seen = frozenset(struct.unpack(f'<{len(data) // 8 - 1}Q', data[8:]))

    def save_seen(self, prefix):
        # replaced in one step: a refresh rewrites it beside a model in use
        tmp = f'{prefix}.intent.seen.{os.getpid()}.tmp'
        with open(tmp, 'wb') as f:
            f.write(self.negatives.ljust(8, b'\0') + struct.pack(f'<{len(self.seen)}Q', *sorted(self.seen)))
        os.replace(tmp, prefix + '.intent.seen')

    def reuse(self, live):
        """Take from ``live``, trained on the same lines, what other objects do not affect."""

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
