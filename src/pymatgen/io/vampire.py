"""Write VAMPIRE Monte Carlo inputs from an exchange graph and read its output."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.constants
from monty.json import MSONable

from pymatgen.io.core import InputSet

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pymatgen.core import Structure
    from pymatgen.core.graphs import StructureGraph
    from pymatgen.util.typing import PathLike

MAIN_INPUT_FILE = "input"
MATERIAL_FILE = "vampire.mat"
UNIT_CELL_FILE = "vampire.ucf"
OUTPUT_FILE = "output"

# VAMPIRE writes one output column per quantity, except one column per material
# for the material magnetisation and SUSCEPTIBILITY_COLUMNS for the susceptibility;
# from_file relies on this order.
REQUESTED_OUTPUTS = (
    "temperature",
    "mean-magnetisation-length",
    "material-mean-magnetisation-length",
    "mean-susceptibility",
    "mean-specific-heat",
)
# The x, y and z components of the susceptibility, then that of the magnetisation length.
SUSCEPTIBILITY_COLUMNS = 4
SPECIFIC_HEAT_COLUMNS = 1

JOULE_PER_MEV = scipy.constants.e * 1e-3
# Material constants the Curie-temperature run needs but the Heisenberg model does not fix.
DAMPING_CONSTANT = 1.0
UNIAXIAL_ANISOTROPY_CONSTANT = 1.0e-24  # J per atom


class MonteCarloSettings(MSONable):
    """Settings of a VAMPIRE Curie-temperature Monte Carlo run.

    A plain class, not a dataclass, so pydantic dumps it with monty's class tags.

    Args:
        system_size (float): Edge length of the cubic simulation box, in nm.
        equilibration_steps (int): Monte Carlo steps to equilibrate at each temperature.
        averaging_steps (int): Monte Carlo steps to average over at each temperature.
        min_temperature (float): First temperature of the scan, in K.
        max_temperature (float): Last temperature of the scan, in K.
        temperature_step (float): Temperature increment of the scan, in K.
    """

    def __init__(
        self,
        system_size: float = 5.0,
        equilibration_steps: int = 15000,
        averaging_steps: int = 30000,
        min_temperature: float = 5,
        max_temperature: float = 1000,
        temperature_step: float = 5,
    ) -> None:
        self.system_size = system_size
        self.equilibration_steps = equilibration_steps
        self.averaging_steps = averaging_steps
        self.min_temperature = min_temperature
        self.max_temperature = max_temperature
        self.temperature_step = temperature_step

    def __eq__(self, other: object) -> bool:
        return isinstance(other, MonteCarloSettings) and self.as_dict() == other.as_dict()


def _check_alignment(structure: Structure, sublattice_ids: list[int], igraph: StructureGraph) -> None:
    """Raise ValueError unless `structure`, `sublattice_ids` and `igraph` have one entry per site."""
    num_sites = len(structure)
    num_sublattice_ids = len(sublattice_ids)
    num_graph_sites = len(igraph.structure)
    if not num_sites == num_sublattice_ids == num_graph_sites:
        raise ValueError(
            f"The exchange inputs are misaligned: the structure has {num_sites} sites, "
            f"sublattice_ids {num_sublattice_ids} and igraph {num_graph_sites}."
        )


def _material_of_each_site(structure: Structure, sublattice_ids: list[int]) -> list[int]:
    """Return the 1-based VAMPIRE material id of each site of `structure`: one per (sublattice, spin sign)."""
    magmoms = cast("Sequence[float]", structure.site_properties["magmom"])
    groups = [(sublattice_id, float(magmom) > 0) for sublattice_id, magmom in zip(sublattice_ids, magmoms, strict=True)]
    material_ids: dict[tuple[int, bool], int] = {}
    for group in groups:
        material_ids.setdefault(group, len(material_ids) + 1)
    return [material_ids[group] for group in groups]


def _main_input_str(structure: Structure, settings: MonteCarloSettings) -> str:
    """Return the main VAMPIRE input of a Curie-temperature scan of `structure` with `settings`."""
    length_x, length_y, length_z = structure.lattice.abc
    lines = [
        f"material:unit-cell-file={UNIT_CELL_FILE}",
        f"material:file={MATERIAL_FILE}",
        "create:periodic-boundaries-x",
        "create:periodic-boundaries-y",
        "create:periodic-boundaries-z",
        f"dimensions:unit-cell-size-x = {length_x:.10f} !A",
        f"dimensions:unit-cell-size-y = {length_y:.10f} !A",
        f"dimensions:unit-cell-size-z = {length_z:.10f} !A",
        f"dimensions:system-size-x = {settings.system_size} !nm",
        f"dimensions:system-size-y = {settings.system_size} !nm",
        f"dimensions:system-size-z = {settings.system_size} !nm",
        "sim:integrator = monte-carlo",
        "sim:program = curie-temperature",
        f"sim:equilibration-time-steps = {settings.equilibration_steps}",
        f"sim:loop-time-steps = {settings.averaging_steps}",
        "sim:time-steps-increment = 1",
        f"sim:minimum-temperature = {settings.min_temperature}",
        f"sim:maximum-temperature = {settings.max_temperature}",
        f"sim:temperature-increment = {settings.temperature_step}",
        *(f"output:{quantity}" for quantity in REQUESTED_OUTPUTS),
    ]
    return "\n".join(lines)


def _material_file_str(structure: Structure, materials: list[int]) -> str:
    """Return the VAMPIRE material file of `structure` for the site materials `materials`."""
    magmoms = cast("Sequence[float]", structure.site_properties["magmom"])
    first_site_of_material: dict[int, int] = {}
    for site_index, material in enumerate(materials):
        first_site_of_material.setdefault(material, site_index)

    lines = [f"material:num-materials={len(first_site_of_material)}"]
    for material, site_index in sorted(first_site_of_material.items()):
        magmom = float(magmoms[site_index])
        spin_sign = 1 if magmom > 0 else -1
        element: str = structure[site_index].specie.symbol
        lines += [
            f"material[{material}]:material-element={element}",
            # Without its own category, every atom falls into material 1 and the
            # sublattices vanish. VAMPIRE stores the category as value - 1, which
            # matches the 0-based material column of the unit-cell file.
            f"material[{material}]:unit-cell-category={material}",
            f"material[{material}]:damping-constant={DAMPING_CONSTANT}",
            f"material[{material}]:uniaxial-anisotropy-constant={UNIAXIAL_ANISOTROPY_CONSTANT}",
            f"material[{material}]:atomic-spin-moment={abs(magmom):.2f} !muB",
            f"material[{material}]:initial-spin-direction=0,0,{spin_sign}",
        ]
    return "\n".join(lines)


def _unit_cell_file_str(structure: Structure, igraph: StructureGraph, materials: list[int]) -> str:
    """Return the VAMPIRE unit-cell file of `structure` with `igraph`'s exchange and the site materials `materials`."""
    lattice = structure.lattice
    # VAMPIRE reads the lengths from the size line and expects unit vectors for the shape.
    lattice_directions: list[list[float]] = (lattice.matrix / np.array(lattice.abc)[:, np.newaxis]).tolist()
    # VAMPIRE rejects atoms outside the unit cell, so each site moves in by a lattice translation.
    translations = np.floor(structure.frac_coords).astype(int)
    frac_coords_in_cell: list[list[float]] = (structure.frac_coords - translations).tolist()
    lines = [
        "# Unit cell size:",
        " ".join(f"{length:.10f}" for length in lattice.abc),
        "# Unit cell lattice vectors:",
        *(" ".join(f"{component:.10f}" for component in direction) for direction in lattice_directions),
        "# Atoms num_materials; id cx cy cz mat cat hcat",
        f"{len(structure)} {max(materials)}",
    ]
    for site_index, (frac_coords, material) in enumerate(zip(frac_coords_in_cell, materials, strict=True)):
        x, y, z = frac_coords
        lines.append(f"{site_index} {x:.10f} {y:.10f} {z:.10f} {material - 1} 0 0")

    interactions: list[str] = []
    for site_index in range(len(structure)):
        for neighbor in igraph.get_connected_sites(site_index):
            # Shifting the image by both sites' translations keeps the bond vector unchanged.
            image: list[int] = (
                np.array(neighbor.jimage) + translations[neighbor.index] - translations[site_index]
            ).tolist()
            dx, dy, dz = image
            exchange = neighbor.weight * JOULE_PER_MEV
            interactions.append(f"{site_index} {neighbor.index} {dx} {dy} {dz} {exchange!r}")
    lines += ["# Interactions", f"{len(interactions)} isotropic"]
    lines += [f"{interaction_index} {interaction}" for interaction_index, interaction in enumerate(interactions)]
    return "\n".join(lines)


class VampireInput(InputSet):
    """The input, material and unit-cell files of a VAMPIRE Curie-temperature run."""

    @classmethod
    def from_exchange_graph(
        cls,
        structure: Structure,
        sublattice_ids: list[int],
        igraph: StructureGraph,
        settings: MonteCarloSettings | None = None,
    ) -> VampireInput:
        """Return the VAMPIRE inputs that simulate the exchange `igraph` on `structure` with `settings`.

        Each VAMPIRE material is one (sublattice, spin sign) group of the sites, so the
        material magnetisations measure the sublattice order of the starting spin ordering.

        Args:
            structure (Structure): Magnetic-only simulation cell. Its "magmom" site property
                gives each spin's size and starting direction.
            sublattice_ids (list[int]): Sublattice id of each site of `structure`.
            igraph (StructureGraph): Exchange graph on the sites of `structure`. Each edge
                weight is the J_ij between two unit spins, in meV.
            settings (MonteCarloSettings): Box size, Monte Carlo steps and temperature
                range of the scan. Defaults to MonteCarloSettings().
        """
        settings = settings or MonteCarloSettings()
        _check_alignment(structure, sublattice_ids, igraph)
        materials = _material_of_each_site(structure, sublattice_ids)
        return cls(
            inputs={
                MAIN_INPUT_FILE: _main_input_str(structure, settings),
                MATERIAL_FILE: _material_file_str(structure, materials),
                UNIT_CELL_FILE: _unit_cell_file_str(structure, igraph, materials),
            }
        )


class VampireOutput(MSONable):
    """The temperature scan of a VAMPIRE Curie-temperature run.

    Reads only the column layout that VampireInput requests (REQUESTED_OUTPUTS). A plain
    class, not a dataclass, so pydantic dumps it with monty's class tags.

    Args:
        temperature (list[float]): Temperature of each step of the scan, in K.
        magnetisation (list[float]): Mean normalised magnetisation length at each temperature.
        material_magnetisation (list[list[float]]): material_magnetisation[m][t] is the mean
            normalised magnetisation length of material m + 1 at temperature t.
        susceptibility_components (list[list[float]]): susceptibility_components[a][t] is the
            mean susceptibility along axis a (x, y, z) at temperature t, in VAMPIRE's units.
        susceptibility (list[float]): Mean susceptibility of the magnetisation length at each
            temperature, in VAMPIRE's units.
        specific_heat (list[float]): Mean specific heat at each temperature, in VAMPIRE's
            units.
    """

    def __init__(
        self,
        temperature: list[float],
        magnetisation: list[float],
        material_magnetisation: list[list[float]],
        susceptibility_components: list[list[float]],
        susceptibility: list[float],
        specific_heat: list[float],
    ) -> None:
        self.temperature = temperature
        self.magnetisation = magnetisation
        self.material_magnetisation = material_magnetisation
        self.susceptibility_components = susceptibility_components
        self.susceptibility = susceptibility
        self.specific_heat = specific_heat

    @classmethod
    def from_file(cls, path: PathLike = OUTPUT_FILE) -> VampireOutput:
        """Return the scan read from the VAMPIRE output file at `path`.

        The columns between the magnetisation and the last SUSCEPTIBILITY_COLUMNS plus
        SPECIFIC_HEAT_COLUMNS are the materials.

        Raises:
            ValueError: If the file has no material column.
        """
        rows = np.loadtxt(path, comments="#", ndmin=2)
        trailing_columns = SUSCEPTIBILITY_COLUMNS + SPECIFIC_HEAT_COLUMNS
        min_columns = 3 + trailing_columns  # temperature, magnetisation and at least one material
        if rows.shape[1] < min_columns:
            raise ValueError(
                f"{path} has {rows.shape[1]} columns; expected temperature, magnetisation, one per "
                f"material, {SUSCEPTIBILITY_COLUMNS} for the susceptibility and "
                f"{SPECIFIC_HEAT_COLUMNS} for the specific heat."
            )
        material_columns = rows[:, 2:-trailing_columns]
        susceptibility_columns = rows[:, -trailing_columns:-SPECIFIC_HEAT_COLUMNS]
        return cls(
            temperature=rows[:, 0].tolist(),
            magnetisation=rows[:, 1].tolist(),
            material_magnetisation=material_columns.T.tolist(),
            susceptibility_components=susceptibility_columns[:, :3].T.tolist(),
            susceptibility=susceptibility_columns[:, 3].tolist(),
            specific_heat=rows[:, -1].tolist(),
        )

    @property
    def critical_temperature(self) -> float:
        """Return the temperature of the specific-heat peak, in K.

        The peak marks the order-disorder transition for ferro- and antiferromagnets
        alike, also for type-II antiferromagnets, whose sublattice magnetisations drop
        before the transition. It assumes one transition. Its resolution is the
        temperature step of the scan.

        Raises:
            ValueError: If the peak lies at the first or last temperature of the scan.
        """
        peak = int(np.argmax(self.specific_heat))
        if peak in (0, len(self.specific_heat) - 1):
            raise ValueError(
                f"The specific heat peaks at {self.temperature[peak]} K, an edge of the scan from "
                f"{self.temperature[0]} K to {self.temperature[-1]} K, so the transition may lie "
                "outside it. Widen the temperature range."
            )
        return float(self.temperature[peak])
