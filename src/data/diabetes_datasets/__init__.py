# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

# Import existing dataset loaders

from .aleppo_2017.aleppo_2017 import Aleppo2017DataLoader
from .big_ideas.big_ideas import BigIdeasDataLoader
from .brown_2019.brown_2019 import Brown2019DataLoader
from .but_cgm.but_cgm import ButCgmDataLoader
from .cgmacros.cgmacros import CGMacrosDataLoader
from .colas_2019.colas_2019 import Colas2019DataLoader
from .hall_2018.hall_2018 import Hall2018DataLoader
from .lynch_2022.lynch_2022 import (
    Lynch2022DataLoader,
)
from .metabonet.metabonet import MetabonetDataLoader
from .shah_2019.shah_2019 import Shah2019DataLoader
from .shanghai_t1dm.shanghai_t1dm import ShanghaiT1DMDataLoader
from .shanghai_t2dm.shanghai_t2dm import ShanghaiT2DMDataLoader
from .sugimoto_2025.sugimoto_2025 import Sugimoto2025DataLoader
from .tamborlane_2008.tamborlane_2008 import (
    Tamborlane2008DataLoader,
)

# Export anything needed at package level (if applicable)
__all__ = [
    "Aleppo2017DataLoader",
    "Brown2019DataLoader",
    "Lynch2022DataLoader",
    "Tamborlane2008DataLoader",
    "MetabonetDataLoader",
    "CGMacrosDataLoader",
    "Hall2018DataLoader",
    "BigIdeasDataLoader",
    "ButCgmDataLoader",
    "Colas2019DataLoader",
    "Sugimoto2025DataLoader",
    "Shah2019DataLoader",
    "ShanghaiT1DMDataLoader",
    "ShanghaiT2DMDataLoader",
]
