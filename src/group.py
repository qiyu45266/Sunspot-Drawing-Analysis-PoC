"""Group spots by heliographic angular distance using DBSCAN.

Working in (lat, lon) directly is fine because at the typical activity
latitudes (<=35 deg) the latitude cosine is close to 1, and we only care about
relative cluster identity, not absolute distances.
"""
from __future__ import annotations
from typing import List

import numpy as np
from sklearn.cluster import DBSCAN

from spot_params import SpotParam


def group(spots: List[SpotParam], eps_deg: float = 5.0,
          min_samples: int = 1) -> list[int]:
    if not spots:
        return []
    X = np.array([[s.lat_deg, s.lon_deg] for s in spots])
    db = DBSCAN(eps=eps_deg, min_samples=min_samples).fit(X)
    return db.labels_.tolist()
