from ma_ids.datasets.base import DatasetAdapter, DatasetBundle, DatasetSchema
from ma_ids.datasets.cicids2018 import CICIDS2018Adapter
from ma_ids.datasets.nsl_kdd import NSLKDDAdapter
from ma_ids.datasets.unsw_nb15 import UNSWNB15Adapter

ADAPTER_REGISTRY = {
    "nsl_kdd": NSLKDDAdapter,
    "cicids2018": CICIDS2018Adapter,
    "unsw_nb15": UNSWNB15Adapter,
}

__all__ = [
    "DatasetAdapter",
    "DatasetBundle",
    "DatasetSchema",
    "NSLKDDAdapter",
    "CICIDS2018Adapter",
    "UNSWNB15Adapter",
    "ADAPTER_REGISTRY",
]
