"""Dataset format adapters for CrowdDNA M3 & M4.

Provides adapters for MOT20, MOT17, PETS 2009, NYGC Grand Central,
Oxford Town Centre, Mall Dataset, and ShanghaiTech Part B datasets.
"""

from crowdflow_dna.dataset.adapters.base import DatasetAdapter
from crowdflow_dna.dataset.adapters.mall import MallDatasetAdapter
from crowdflow_dna.dataset.adapters.mot17 import MOT17Adapter
from crowdflow_dna.dataset.adapters.mot20 import MOT20Adapter
from crowdflow_dna.dataset.adapters.nygc import NYGCAdapter
from crowdflow_dna.dataset.adapters.pets2009 import PETS2009Adapter
from crowdflow_dna.dataset.adapters.shanghaitech import ShanghaiTechAdapter
from crowdflow_dna.dataset.adapters.town_centre import TownCentreAdapter

__all__ = [
    "DatasetAdapter",
    "MOT17Adapter",
    "MOT20Adapter",
    "MallDatasetAdapter",
    "NYGCAdapter",
    "PETS2009Adapter",
    "ShanghaiTechAdapter",
    "TownCentreAdapter",
]
