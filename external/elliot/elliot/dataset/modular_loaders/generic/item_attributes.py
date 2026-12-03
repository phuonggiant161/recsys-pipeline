from types import SimpleNamespace
import pandas as pd
import typing as t

from elliot.dataset.modular_loaders.abstract_loader import AbstractLoader


class ItemAttributes(AbstractLoader):
    def __init__(self, users: t.Set, items: t.Set, ns: SimpleNamespace, logger: object):
        self.logger = logger
        self.attribute_file = getattr(ns, "attribute_file", None)
        self.users = users
        self.items = items
        self.map_ = self.load_attribute_file(self.attribute_file)
        self.items = self.items & set(self.map_.keys())

    def get_mapped(self):
        return self.users, self.items

    def filter(self, users, items):
        self.users = self.users & users
        self.items = self.items & items

    def create_namespace(self):
        ns = SimpleNamespace()
        ns.__name__ = "ItemAttributes"
        ns.object = self
        ns.feature_map = self.map_
        ns.features = list({f for i in self.items for f in ns.feature_map[i]})
        ns.nfeatures = len(ns.features)
        ns.private_features = {p: f for p, f in enumerate(ns.features)}
        ns.public_features = {v: k for k, v in ns.private_features.items()}
        return ns

    def load_attribute_file(self, attribute_file, separator='\t'):
        # Match each attribute key to the item ID *as loaded from the
        # interaction files* (pandas infers int64 for all-numeric columns such
        # as H&M, str for mixed columns such as Amazon ASINs). Blindly casting
        # numeric-looking keys to int dropped Amazon items like "4639725418"
        # (str in interactions) and corrupted leading-zero keys ("0000042889").
        # Keys absent from the interactions stay raw strings; they are removed
        # by the intersection in __init__ anyway.
        item_by_text = {str(i): i for i in self.items}
        map_ = {}
        with open(attribute_file, encoding="utf-8") as file:
            for line in file:
                line = line.split(separator)
                int_list = [int(i) for i in line[1:]]
                key_str = line[0].strip()
                key = item_by_text.get(key_str, key_str)
                map_[key] = list(set(int_list))
        return map_
