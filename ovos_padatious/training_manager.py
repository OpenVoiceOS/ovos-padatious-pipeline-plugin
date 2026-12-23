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
from functools import partial
from os import replace
from os.path import join, isfile
from threading import Lock
from typing import Callable, Dict, List, Type, Union

from ovos_utils.log import LOG

from ovos_padatious.cache_store import commit_entry, staging_directory, touch_entry
from ovos_padatious.negatives import Negatives
from ovos_padatious.trainable import Trainable
from ovos_padatious.train_data import TrainData
from ovos_padatious.util import has_combining_marks, lines_hash, registration_id


#: Part of the hash of every cached model: another value retrains them all.
#: Raise it by hand, only when the training or the saved files change so that a
#: cached model is no longer good. The package version is not part of the hash.
#: "2.3" is what releases 2.3.x put there, so their caches stay valid.
TRAINING_FORMAT = "2.3"


def _train_and_save(obj: Trainable, cache: str, data: TrainData, print_updates: bool) -> None:
    """
    Internal function to train objects sequentially and save them.

    Args:
        obj (Trainable): Object to train (Intent or Entity).
        cache (str): Path to the cache directory.
        data (TrainData): Training data.
        print_updates (bool): Whether to print updates during training.
    """
    obj.train(data)
    # saved beside the cache and moved in with the hash last, so a process
    # killed mid-save never leaves a hash that names half-written networks
    with staging_directory(cache) as staging:
        obj.save(staging)
        commit_entry(staging, cache, obj.name)
    if print_updates:
        LOG.debug(f'Saving {obj.name} to cache ({cache})')


class TrainingManager:
    """
    Manages sequential training of either Intents or Entities.

    Args:
        cls (Type[Trainable]): Class to wrap (Intent or Entity).
        cache_dir (str): Path to the cache directory.
    """

    def __init__(self, cls: Type[Trainable], cache_dir: str) -> None:
        """
        Initializes the TrainingManager.

        Args:
            cls (Type[Trainable]): Class to be managed (Intent or Entity).
            cache_dir (str): Path where cache files are stored.
        """
        self.cls = cls
        self.cache = cache_dir
        self.objects: List[Trainable] = []
        self.objects_to_train: List[Trainable] = []
        self.train_data = TrainData()
        #: name -> registration_id of the lines in train_data
        self.registered: Dict[str, int] = {}
        # train_data, registered and objects_to_train change together: a pass
        # that copied only some of them would record lines it did not train on
        self._lines_lock = Lock()

    def add(self, name: str, lines: List[str], reload_cache: bool = False, must_train: bool = True) -> bool:
        """
        Adds a new intent or entity for training or loading from cache.

        Args:
            name (str): Name of the intent or entity.
            lines (List[str]): Lines of training data.
            reload_cache (bool): Whether to force reload of cache if it exists.
            must_train (bool): Whether training is required for the new intent/entity.

        Returns:
            bool: True if this registration actually requires (re)training -
            new content, a forced reload, or a cache load failure. False if
            an identical registration is being replayed and the existing
            cached/trained state already matches, so the caller has no
            reason to mark the container dirty (ovos-core's periodic skill
            registration reconciliation re-emits every intent unchanged on
            a fixed cadence; without this, every replay looked like new
            training work and the background trainer never went idle).
        """
        # Drop any previously queued-but-not-yet-trained duplicate for this
        # name (e.g. the legacy and OVOS-INTENT-4 wire contracts both
        # landing on the same canonical name, ovos-core#831) and any stale
        # queued training-data lines. The currently live, already-trained
        # object for this name (if any) is deliberately left untouched in
        # ``self.objects`` here - it keeps serving matches for the entire
        # compile window and is only swapped out atomically in ``train()``
        # once its freshly trained replacement actually exists. Evicting it
        # eagerly here (as this used to do via a blanket ``self.remove()``)
        # made every intent mid-retrain unmatchable for the whole pass, not
        # just newly registered ones - the "round 6" ser9 finding: a boot
        # drain of ~128 registrations left the previous, perfectly good
        # generation of intents unservable for minutes while the batch
        # compiled.
        # The lines stay in the training data until the ones of this
        # registration replace them, for a pass that starts in between.

        def _unqueue() -> None:
            self.objects_to_train = [i for i in self.objects_to_train if i.name != name]

        def _replace_live_object(new_obj) -> None:
            self.objects = [i for i in self.objects if i.name != name]
            self.objects.append(new_obj)

        if not must_train:
            LOG.debug(f"Loading {name} from intent cache")
            with self._lines_lock:
                _unqueue()
                self.train_data.remove_lines(name)
                self.registered.pop(name, None)
            _replace_live_object(self.cls.from_file(name=name, folder=self.cache))
            return False
        # general case: load resource (entity or intent) to training queue
        # or if no change occurred to memory data structures
        else:
            hash_fn = join(self.cache, name + '.hash')
            old_hsh = None
            # cache format 2: entities persist their value set in a .samples
            # sidecar for the exact-match path; salting the hash retrains
            # pre-sidecar caches once so the sidecar exists everywhere
            salt = [TRAINING_FORMAT, "format2"]
            if has_combining_marks(lines):
                # tokenize() keeps a combining mark inside its word since
                # #178; a network trained on the old split tokens must not
                # load as unchanged (only these intents retrain)
                salt.append("marks")
            new_hsh = lines_hash(salt + lines)

            if isfile(hash_fn):
                with open(hash_fn, 'rb') as g:
                    old_hsh = g.read()
                if old_hsh != new_hsh:
                    LOG.debug(f"{name} training data changed! retraining")
            else:
                LOG.debug(f"First time training '{name}")

            retrain = reload_cache or old_hsh != new_hsh
            live = next((i for i in self.objects if i.name == name), None)
            if not retrain and live is not None and live.hash == new_hsh:
                # the live object was trained on exactly these lines (it was
                # loaded or trained under this hash): reloading it from the
                # cache would rebuild an identical object. Every intent is
                # registered twice at boot (the legacy and the OVOS-INTENT-4
                # contract), and each reload parses its networks again.
                LOG.debug(f"{name} unchanged, keeping the loaded model")
            elif not retrain:
                try:
                    LOG.debug(f"Loading {name} from intent cache")
                    _replace_live_object(self.cls.from_file(name=name, folder=self.cache))
                    touch_entry(self.cache, name)
                except Exception as e:
                    LOG.error(f"Failed to load intent from cache: {name} - {str(e)}")
                    retrain = True
            with self._lines_lock:
                _unqueue()
                if retrain:
                    LOG.debug(f"Queuing {name} for training")
                    self.objects_to_train.append(self.cls(name=name, hsh=new_hsh))
                self.train_data.add_lines(name, lines)
                self.registered[name] = registration_id(name, new_hsh)
            return retrain

    def load(self, name: str, file_name: str, reload_cache: bool = False) -> None:
        """
        Loads an entity or intent from a file and adds it for training or caching.

        Args:
            name (str): Name of the intent or entity.
            file_name (str): Path to the file containing the training data.
            reload_cache (bool): Whether to reload the cache for this intent/entity.
        """
        with open(file_name) as f:
            self.add(name, f.read().split('\n'), reload_cache)

    def remove(self, name: str) -> None:
        """
        Removes an intent or entity from the training and cache.

        Args:
            name (str): Name of the intent or entity to remove.
        """
        self.objects = [i for i in self.objects if i.name != name]
        with self._lines_lock:
            self.objects_to_train = [i for i in self.objects_to_train if i.name != name]
            self.train_data.remove_lines(name)
            self.registered.pop(name, None)

    def _unchecked(self, registered: Dict[str, int]) -> List[Trainable]:
        """The live objects trained without some of the ``registered`` lines.

        Lines that an object was trained with and that are not registered do
        not count: while skills still load, most of them are missing.
        """
        ids = frozenset(registered.values())
        return [o for o in list(self.objects) if o.name in registered and not ids <= o.seen]

    @property
    def needs_refresh(self) -> bool:
        """Whether refresh() has an object to compare with the registered lines."""
        return bool(self._unchecked(dict(self.registered)))

    def refresh(self, stop: Callable[[], bool]) -> int:
        """
        Trains again each network of the live objects whose negative rows changed.

        Every network trains against the lines of all other objects, so a new
        or changed registration can make the others stale. The old model
        answers until its replacement is ready.

        Args:
            stop: Checked before each object; the pass ends early when it returns True.

        Returns:
            int: How many objects were trained.

        Raises:
            OSError: The cache cannot be written. A model trained now would be
                lost at the next start, so the pass ends.
        """
        with self._lines_lock:
            registered = dict(self.registered)
            data = self.train_data.copy()
        unchecked = self._unchecked(registered)
        if not unchecked:
            return 0
        ids = frozenset(registered.values())
        negatives = Negatives(data)
        trained = 0
        for live in unchecked:
            if stop():
                break
            try:
                rows = live.digest_rows(negatives, data)
                if rows == live.rows:
                    live.seen |= ids
                    with staging_directory(self.cache) as staging:
                        live.save_seen(join(staging, live.name))
                        record = live.name + '.intent.seen'
                        replace(join(staging, record), join(self.cache, record))
                    continue
                obj = self.cls(name=live.name, hsh=live.hash)
                obj.rows, obj.seen = rows, ids
                obj.reuse(live)
                _train_and_save(obj, self.cache, data, False)
                obj = self.cls.from_file(name=live.name, folder=self.cache)
                # a registration or removal during the training wins
                self.objects = [obj if o is live else o for o in self.objects]
                trained += 1
            except OSError:
                raise
            except Exception as e:
                LOG.error(f"Error refreshing {live.name}: {e}")
                live.seen |= ids  # not tried again before the next change or restart
        if trained:
            LOG.info(f"trained {trained} models again: lines of other objects changed")
        return trained

    def skip_refresh(self) -> None:
        """Keep the live models as they are until the next change or restart."""
        registered = dict(self.registered)
        for live in self._unchecked(registered):
            live.seen |= frozenset(registered.values())

    def train(self, debug: bool = True, single_thread: Union[None, bool] = None,
              timeout: Union[None, int] = None) -> None:
        """
        Trains all intents and entities sequentially.

        Args:
            debug (bool): Whether to print debug messages.
            single_thread (bool): DEPRECATED
            timeout (float): DEPRECATED
        """
        if single_thread is not None:
            LOG.warning("'single_thread' argument is deprecated and will be ignored")
        if timeout is not None:
            LOG.warning("'timeout' argument is deprecated and will be ignored")

        with self._lines_lock:
            registered = frozenset(self.registered.values())
            train_data = self.train_data.copy()  # copy for thread safety
            objs = list(self.objects_to_train)
        train = partial(_train_and_save, cache=self.cache, data=train_data, print_updates=debug)

        fails = []
        negatives = Negatives(train_data) if objs else None
        # Train objects sequentially. The previous, already-trained object
        # for each name (if any) is left serving matches in ``self.objects``
        # the entire time - each name's swap only happens right below, once
        # its own replacement is actually ready, one at a time. So a query
        # arriving mid-pass sees either the old or the new generation of
        # any given intent/entity, never a gap where it briefly vanishes.
        for obj in objs:
            try:
                obj.rows, obj.seen = obj.digest_rows(negatives, train_data), registered
                train(obj)
                new_obj = self.cls.from_file(name=obj.name, folder=self.cache)
                self.objects = [i for i in self.objects if i.name != obj.name]
                self.objects.append(new_obj)
            except Exception as e:
                LOG.error(f"Error training {obj.name}: {e}")
                fails.append(obj)
        with self._lines_lock:
            self.objects_to_train = [o for o in self.objects_to_train
                                     if o not in objs or o in fails]
