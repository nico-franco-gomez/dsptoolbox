"""
Absorption of walls: materials and what follows from them for a room
"""

# The absorption coefficients of the materials were taken from pyroomacoustics
# (https://github.com/LCAV/pyroomacoustics), which is distributed under the
# following licence:
#
# Copyright (c) 2014-2017 EPFL-LCAV
# Copyright (c) 2018-2026 Robin Scheibler and pyroomacoustics contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

from .enums import Wall
from .octave_bands import _center_frequencies, _expand_bands


class AbsorptionMaterial(Enum):
    """Common materials with their absorption coefficients for diffuse sound
    incidence in octave bands from 125 Hz. They can be passed for each wall of a
    `ShoeboxRoom`.

    Attributes
    ----------
    category : str
        Kind of material.
    description : str
        Structure of the material.
    coefficients : tuple[float, ...]
        Absorption coefficients for the octave bands 125, 250, 500, 1000, 2000,
        4000 and, for some materials, 8000 Hz.

    References
    ----------
    - The data are a selection of the materials of pyroomacoustics:
      https://github.com/LCAV/pyroomacoustics

    """

    HardSurface = (
        "Massive constructions and hard surfaces",
        "Walls, hard surfaces average (brick walls, plaster, hard floors, etc.)",
        (0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.05),
    )
    RenderedBrickwork = (
        "Massive constructions and hard surfaces",
        "Walls, rendered brickwork",
        (0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04),
    )
    PaintedBrickwork = (
        "Massive constructions and hard surfaces",
        "Smooth brickwork with flush pointing, painted",
        (0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.02),
    )
    StuccoedBrickwork = (
        "Massive constructions and hard surfaces",
        "Brick wall, stuccoed with a rough finish",
        (0.03, 0.03, 0.03, 0.04, 0.05, 0.07, 0.07),
    )
    RoughConcrete = (
        "Massive constructions and hard surfaces",
        "Rough concrete",
        (0.02, 0.03, 0.03, 0.03, 0.04, 0.07, 0.07),
    )
    SmoothConcrete = (
        "Massive constructions and hard surfaces",
        "Smooth unpainted concrete",
        (0.01, 0.01, 0.02, 0.02, 0.02, 0.05, 0.05),
    )
    Limestone = (
        "Massive constructions and hard surfaces",
        "Limestone walls",
        (0.02, 0.02, 0.03, 0.04, 0.05, 0.05, 0.05),
    )
    CeramicTiles = (
        "Massive constructions and hard surfaces",
        "Ceramic tiles with a smooth surface",
        (0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02),
    )
    MarbleFloor = (
        "Massive constructions and hard surfaces",
        "Marble floor",
        (0.01, 0.01, 0.01, 0.02, 0.02, 0.02, 0.02),
    )
    ConcreteFloor = (
        "Massive constructions and hard surfaces",
        "Concrete floor",
        (0.01, 0.03, 0.05, 0.02, 0.02, 0.02, 0.02),
    )
    ReverberationChamber = (
        "Massive constructions and hard surfaces",
        "Reverberation chamber walls",
        (0.01, 0.01, 0.01, 0.02, 0.02, 0.04, 0.04),
    )
    Plasterboard = (
        "Lightweight constructions and linings",
        (
            "2 * 13 mm plasterboard on steel frame, 50 mm mineral wool in "
            "cavity, surface painted"
        ),
        (0.15, 0.1, 0.06, 0.04, 0.04, 0.05, 0.05),
    )
    WoodenLining = (
        "Lightweight constructions and linings",
        "Wooden lining, 12 mm fixed on frame",
        (0.27, 0.23, 0.22, 0.15, 0.1, 0.07, 0.06),
    )
    GlassPane = (
        "Glazing",
        "Single pane of glass, 3 mm",
        (0.08, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02),
    )
    GlassWindow = (
        "Glazing",
        "Glass window, 0.68 kg/m2",
        (0.1, 0.05, 0.04, 0.03, 0.03, 0.03, 0.03),
    )
    DoubleGlazingWideGap = (
        "Glazing",
        "Double glazing, 2–3 mm glass, > 30 mm gap",
        (0.15, 0.05, 0.03, 0.03, 0.02, 0.02, 0.02),
    )
    DoubleGlazingNarrowGap = (
        "Glazing",
        "Double glazing, 2–3 mm glass, 10 mm gap",
        (0.1, 0.07, 0.05, 0.03, 0.02, 0.02, 0.02),
    )
    WoodOnStuds = (
        "Wood",
        "16 mm wood on 40 mm studs",
        (0.18, 0.12, 0.1, 0.09, 0.08, 0.07, 0.07),
    )
    PlywoodPanelling = (
        "Wood",
        "Thin plywood panelling",
        (0.42, 0.21, 0.1, 0.08, 0.06, 0.06),
    )
    WoodenDoor = (
        "Wood",
        "Solid wooden door",
        (0.14, 0.1, 0.06, 0.08, 0.1, 0.1, 0.1),
    )
    StageFloor = (
        "Wood",
        "Wood, stage floor, 2 layers, 27 mm over airspace",
        (0.1, 0.07, 0.06, 0.06, 0.06, 0.06),
    )
    AudienceFloor = (
        "Wood",
        "Audience floor, 2 layers, 33 mm on sleepers over concrete",
        (0.09, 0.06, 0.05, 0.05, 0.05, 0.04),
    )
    Linoleum = (
        "Floor coverings",
        "Linoleum, asphalt, rubber, or cork tile on concrete",
        (0.02, 0.03, 0.03, 0.03, 0.03, 0.02),
    )
    CarpetThin = (
        "Floor coverings",
        "Thin carpet, cemented to concrete",
        (0.02, 0.04, 0.08, 0.2, 0.35, 0.4),
    )
    CarpetOnFoam = (
        "Floor coverings",
        "6 mm pile carpet bonded to open-cell foam underlay",
        (0.03, 0.09, 0.2, 0.54, 0.7, 0.72, 0.72),
    )
    CarpetOnFelt = (
        "Floor coverings",
        "9 mm tufted pile carpet on felt underlay",
        (0.08, 0.08, 0.3, 0.6, 0.75, 0.8, 0.8),
    )
    CarpetCotton = (
        "Floor coverings",
        "Cotton carpet",
        (0.07, 0.31, 0.49, 0.81, 0.66, 0.54, 0.48),
    )
    NeedleFelt = (
        "Floor coverings",
        "Needle felt 5 mm stuck to concrete",
        (0.02, 0.02, 0.05, 0.15, 0.3, 0.4, 0.4),
    )
    CurtainsLight = (
        "Curtains",
        "Curtains (0.2 kg/m2) hung 90 mm from wall",
        (0.05, 0.06, 0.39, 0.63, 0.7, 0.73, 0.73),
    )
    CurtainsCottonDraped = (
        "Curtains",
        ("Cotton curtains (0.5 kg/m2) draped to 3/4 area approx. 130 mm from wall"),
        (0.3, 0.45, 0.65, 0.56, 0.59, 0.71, 0.71),
    )
    CurtainsVelvet = (
        "Curtains",
        "Tight velvet curtains",
        (0.05, 0.12, 0.35, 0.45, 0.38, 0.36, 0.36),
    )
    CurtainsStudio = (
        "Curtains",
        "Studio curtains, 22 cm from wall",
        (0.36, 0.26, 0.51, 0.45, 0.62, 0.76),
    )
    VerticalBlinds = (
        "Curtains",
        "Vertical blinds, 15 cm from wall, half opened (45°)",
        (0.03, 0.09, 0.24, 0.46, 0.79, 0.76),
    )
    ChairsWooden = (
        "Seating",
        "Wooden chairs without cushion",
        (0.05, 0.08, 0.1, 0.12, 0.12, 0.12),
    )
    ChairsUpholstered = (
        "Seating",
        "Medium upholstered concert chairs, empty",
        (0.49, 0.66, 0.8, 0.88, 0.82, 0.7),
    )
    AudienceSparse = (
        "Audience",
        "Audience area, 1 person / m2",
        (0.16, 0.29, 0.55, 0.8, 0.92, 0.9),
    )
    AudienceDense = (
        "Audience",
        "Audience area, 2 persons / m2",
        (0.26, 0.46, 0.87, 0.99, 0.99, 0.99),
    )
    OrchestraOrChoir = (
        "Audience",
        "Areas with audience, orchestra or choir including narrow aisles",
        (0.6, 0.74, 0.88, 0.96, 0.93, 0.85, 0.85),
    )
    FabricCoveredPanel = (
        "Wall absorbers",
        "Fabric-covered panel, 6 pcf rockwool core",
        (0.46, 0.93, 1.0, 1.0, 1.0, 1.0, 1.0),
    )
    AcousticPlaster = (
        "Wall absorbers",
        "Acoustical plaster, approx. 25 mm thick, 3.5 kg/m2/cm",
        (0.17, 0.36, 0.66, 0.65, 0.62, 0.68),
    )
    Rockwool50mm = (
        "Wall absorbers",
        "Rockwool thickness = 50 mm, 40 kg/m3",
        (0.23, 0.59, 0.86, 0.86, 0.86, 0.86, 0.86),
    )
    MineralWoolWithCavity = (
        "Wall absorbers",
        "50 mm mineral wool (70 kg/m3) 300 mm in front of wall",
        (0.7, 0.45, 0.65, 0.6, 0.75, 0.65, 0.65),
    )
    PerforatedGypsumBoard = (
        "Wall absorbers",
        (
            "Gypsum board, perforation 19.6%, hole diameter 15 mm, backed "
            "by fibrous web 12 Rayl, 100 mm cavity filled with mineral "
            "fibre mat 1,05 kg/m2, 7,5 Rayl"
        ),
        (0.3, 0.69, 1.0, 0.81, 0.66, 0.62),
    )
    PerforatedChipboard = (
        "Wall absorbers",
        (
            "Perforated veneered chipboard, 50 mm, 1 mm holes, 3 mm "
            "spacing, 9% hole surface ratio, 150 mm cavity filled with 30 "
            "mm mineral wool"
        ),
        (0.41, 0.67, 0.58, 0.59, 0.68, 0.35),
    )
    CeilingPlasterboard = (
        "Ceiling absorbers",
        "Plasterboard ceiling on battens with large air-space above",
        (0.2, 0.15, 0.1, 0.08, 0.04, 0.02),
    )
    CeilingFibreAbsorber = (
        "Ceiling absorbers",
        (
            "Fibre absorber on perforated sheet metal cartridge, 0,5 mm "
            "zinc-plated steel, 1.5 mm hole diameter, 200 mm cavity filled "
            "with 20 mm mineral wool (20 kg/m3), inflammable"
        ),
        (0.48, 0.97, 1.0, 0.97, 1.0, 1.0, 1.0),
    )
    CeilingFissuredTile = (
        "Ceiling absorbers",
        "Fissured ceiling tile",
        (0.49, 0.53, 0.53, 0.75, 0.92, 0.99),
    )
    CeilingMelamineFoam = (
        "Ceiling absorbers",
        "Wedge-shaped, melamine foam, ceiling tile",
        (0.12, 0.33, 0.83, 0.97, 0.98, 0.95),
    )
    CeilingMetalPanel = (
        "Ceiling absorbers",
        (
            "Metal panel ceiling, backed by 20 mm Sillan acoustic tiles, "
            "panel width 85 mm, panel spacing 15 mm, cavity 35 cm"
        ),
        (0.59, 0.8, 0.82, 0.65, 0.27, 0.23),
    )
    MicroperforatedFoil = (
        "Special absorbers",
        "Microperforated foil “Microsorber” (Kaefer)",
        (0.06, 0.28, 0.7, 0.68, 0.74, 0.53),
    )
    HangingFoamPanels = (
        "Special absorbers",
        "Hanging absorber panels (foam), 400 mm depth, 400 mm distance",
        (0.25, 0.45, 0.8, 0.9, 0.85, 0.8),
    )

    category: str
    description: str
    coefficients: tuple[float, ...]

    def __init__(
        self, category: str, description: str, coefficients: tuple[float, ...]
    ) -> None:
        self.category = category
        self.description = description
        self.coefficients = coefficients

    @property
    def mean_coefficient(self) -> float:
        """Mean of the octave bands from 250 Hz to 2 kHz, to describe the
        material with a single number (the noise reduction coefficient without
        its rounding)."""
        return float(np.mean(self.coefficients[1:5]))


AbsorptionType: TypeAlias = (
    AbsorptionMaterial | float | Sequence[float] | NDArray[np.float64]
)
"""A material, one absorption coefficient for all frequencies, or one for each
octave band from 125 Hz."""


@dataclass(frozen=True)
class WallAbsorption:
    """Absorption of the walls of a room, and the reverberation time that follows
    from it with the equation of Sabine. It is created by `ShoeboxRoom`.

    Attributes
    ----------
    coefficients : NDArray[np.float64]
        Absorption coefficients with shape (wall, band). The walls are ordered
        as in `Wall`.
    center_frequencies_hz : NDArray[np.float64]
        Center frequencies of the octave bands. With a single band, it is valid
        for all frequencies.
    equivalent_area_m2 : NDArray[np.float64]
        Equivalent absorption area of each band.
    mean_coefficients : NDArray[np.float64]
        Mean absorption coefficient of each band, weighted with the area of the
        walls.
    t60_s : NDArray[np.float64]
        Reverberation time of each band.

    """

    coefficients: NDArray[np.float64]
    center_frequencies_hz: NDArray[np.float64]
    equivalent_area_m2: NDArray[np.float64]
    mean_coefficients: NDArray[np.float64]
    t60_s: NDArray[np.float64]

    @property
    def number_of_bands(self) -> int:
        return self.coefficients.shape[1]


def _wall_absorption(
    walls: Mapping[Wall, AbsorptionType], dimensions_m: NDArray[np.float64]
) -> WallAbsorption:
    """Collect the absorption of all walls. The one with the most octave bands
    defines their number, and the last band of the others is repeated."""
    assert set(walls) == set(Wall), (
        f"An absorption is needed for each of the walls {[w.name for w in Wall]}"
    )
    bands: list[NDArray[np.float64]] = []
    for wall in Wall:
        a = walls[wall]
        values = a.coefficients if isinstance(a, AbsorptionMaterial) else a
        bands.append(np.atleast_1d(np.asarray(values, dtype=np.float64)))
        assert np.all((bands[-1] >= 0) & (bands[-1] <= 1)), (
            f"Absorption coefficients of {wall} must be between 0 and 1"
        )
    number_of_bands = max(len(b) for b in bands)
    coefficients = np.array([_expand_bands(b, number_of_bands) for b in bands])

    volume = np.prod(dimensions_m)
    areas = np.array([volume / dimensions_m[wall.axis] for wall in Wall])
    equivalent_area = areas @ coefficients
    assert np.all(equivalent_area > 0), "At least one wall must absorb sound"
    return WallAbsorption(
        coefficients,
        _center_frequencies(number_of_bands),
        equivalent_area,
        equivalent_area / np.sum(areas),
        0.161 * volume / equivalent_area,
    )
