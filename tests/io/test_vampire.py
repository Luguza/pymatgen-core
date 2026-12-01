"""Tests for writing VAMPIRE inputs from an exchange graph and reading its output."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pytest import approx

from pymatgen.core import Lattice, Structure
from pymatgen.core.graphs import StructureGraph
from pymatgen.io.vampire import (
    JOULE_PER_MEV,
    MAIN_INPUT_FILE,
    MATERIAL_FILE,
    UNIT_CELL_FILE,
    MonteCarloSettings,
    VampireInput,
    VampireOutput,
)
from pymatgen.util.testing import TEST_FILES_DIR

if TYPE_CHECKING:
    from pathlib import Path

MNO_OUTPUT = TEST_FILES_DIR / "io" / "vampire" / "MnO" / "output"
EXCHANGE = 5.0  # meV, the one bond of the graph below
SUBLATTICE_IDS = [0, 0]  # both Mn sites on one sublattice


@pytest.fixture
def structure() -> Structure:
    """Two antiparallel Mn moments in a cubic cell."""
    return Structure(
        Lattice.cubic(4.0), ["Mn", "Mn"], [[0, 0, 0], [0.5, 0.5, 0.5]], site_properties={"magmom": [3.0, -3.0]}
    )


@pytest.fixture
def igraph(structure: Structure) -> StructureGraph:
    """One bond of EXCHANGE between the two Mn sites."""
    graph = StructureGraph.from_empty_graph(structure, edge_weight_name="exchange_constant", edge_weight_units="meV")
    graph.add_edge(0, 1, to_jimage=(0, 0, 0), weight=EXCHANGE)
    return graph


def scan(temperature: list[float], sublattice_order: list[float]) -> VampireOutput:
    """Return a one-material scan with `sublattice_order` at `temperature` and zero susceptibility."""
    zeros = [0.0] * len(temperature)
    return VampireOutput(
        temperature=temperature,
        magnetisation=sublattice_order,
        material_magnetisation=[sublattice_order],
        susceptibility_components=[zeros, zeros, zeros],
        susceptibility=zeros,
    )


def input_file(
    structure: Structure, igraph: StructureGraph, file_name: str, settings: MonteCarloSettings | None = None
) -> str:
    """Return the text of the VAMPIRE input `file_name` written for `igraph` on `structure` with `settings`."""
    text = VampireInput.from_exchange_graph(structure, SUBLATTICE_IDS, igraph, settings)[file_name]
    assert isinstance(text, str)
    return text


def unit_cell_blocks(ucf: str) -> tuple[list[str], int, list[str]]:
    """Return the atom lines, the declared material count and the interaction lines of `ucf`."""
    lines = ucf.splitlines()
    atoms_at = lines.index("# Atoms num_materials; id cx cy cz mat cat hcat")
    num_atoms, num_materials = (int(value) for value in lines[atoms_at + 1].split())
    interactions_at = lines.index("# Interactions")
    num_interactions = int(lines[interactions_at + 1].split()[0])
    atom_lines = lines[atoms_at + 2 : atoms_at + 2 + num_atoms]
    interaction_lines = lines[interactions_at + 2 :]
    assert len(atom_lines) == num_atoms
    assert len(interaction_lines) == num_interactions
    return atom_lines, num_materials, interaction_lines


class TestVampireInput:
    def test_write_input_writes_the_three_files(self, structure: Structure, igraph: StructureGraph, tmp_path: Path):
        VampireInput.from_exchange_graph(structure, SUBLATTICE_IDS, igraph).write_input(tmp_path)

        written_files = sorted(path.name for path in tmp_path.iterdir())
        assert written_files == sorted([MAIN_INPUT_FILE, MATERIAL_FILE, UNIT_CELL_FILE])
        main_input = (tmp_path / MAIN_INPUT_FILE).read_text()
        assert f"material:unit-cell-file={UNIT_CELL_FILE}" in main_input
        assert "output:material-mean-magnetisation-length" in main_input

    def test_settings_reach_the_main_input(self, structure: Structure, igraph: StructureGraph):
        settings = MonteCarloSettings(averaging_steps=123, max_temperature=400)
        main_input = input_file(structure, igraph, MAIN_INPUT_FILE, settings)

        assert "sim:loop-time-steps = 123" in main_input
        assert "sim:maximum-temperature = 400" in main_input

    def test_unit_cell_gives_lengths_and_unit_shape_vectors(self, structure: Structure, igraph: StructureGraph):
        # The 4 Angstrom edge belongs in the size line only; the shape is the unit matrix.
        lines = input_file(structure, igraph, UNIT_CELL_FILE).splitlines()
        size_at = lines.index("# Unit cell size:")
        vectors_at = lines.index("# Unit cell lattice vectors:")
        lengths = [float(value) for value in lines[size_at + 1].split()]
        shape = [[float(value) for value in line.split()] for line in lines[vectors_at + 1 : vectors_at + 4]]

        assert lengths == approx([4.0, 4.0, 4.0])
        assert shape == [approx([1, 0, 0]), approx([0, 1, 0]), approx([0, 0, 1])]

    def test_unit_cell_indices_stay_in_range(self, structure: Structure, igraph: StructureGraph):
        atom_lines, num_materials, interaction_lines = unit_cell_blocks(input_file(structure, igraph, UNIT_CELL_FILE))

        assert {int(line.split()[4]) for line in atom_lines} == set(range(num_materials))
        for line in interaction_lines:
            _, site_i, site_j = (int(value) for value in line.split()[:3])
            assert 0 <= site_i < len(atom_lines)
            assert 0 <= site_j < len(atom_lines)

    def test_exchange_is_written_in_joule(self, structure: Structure, igraph: StructureGraph):
        _, _, interaction_lines = unit_cell_blocks(input_file(structure, igraph, UNIT_CELL_FILE))

        # The bond appears once from each of its two sites.
        assert len(interaction_lines) == 2
        for line in interaction_lines:
            assert float(line.split()[-1]) == approx(EXCHANGE * JOULE_PER_MEV)

    def test_each_spin_direction_is_its_own_material(self, structure: Structure, igraph: StructureGraph):
        material_file = input_file(structure, igraph, MATERIAL_FILE)
        _, num_materials, _ = unit_cell_blocks(input_file(structure, igraph, UNIT_CELL_FILE))

        assert material_file.splitlines()[0] == "material:num-materials=2"
        assert num_materials == 2
        # Without one category per material, VAMPIRE puts every atom in material 1.
        categories = [line for line in material_file.splitlines() if "unit-cell-category" in line]
        assert categories == ["material[1]:unit-cell-category=1", "material[2]:unit-cell-category=2"]
        assert "material[1]:initial-spin-direction=0,0,1" in material_file
        assert "material[2]:initial-spin-direction=0,0,-1" in material_file

    def test_site_outside_the_cell_is_folded_in_with_its_bonds(self, structure: Structure, igraph: StructureGraph):
        # The same bond with site 1 one cell further along x: folding must give the same file.
        shifted_structure = structure.copy()
        shifted_structure.translate_sites([1], [1, 0, 0], frac_coords=True, to_unit_cell=False)
        shifted_igraph = StructureGraph.from_empty_graph(
            shifted_structure, edge_weight_name="exchange_constant", edge_weight_units="meV"
        )
        shifted_igraph.add_edge(0, 1, to_jimage=(-1, 0, 0), weight=EXCHANGE)

        assert input_file(shifted_structure, shifted_igraph, UNIT_CELL_FILE) == input_file(
            structure, igraph, UNIT_CELL_FILE
        )

    def test_misaligned_inputs_are_rejected(self, structure: Structure, igraph: StructureGraph):
        structure_with_extra_site = structure.copy()
        structure_with_extra_site.append("Al", [0.5, 0, 0], properties={"magmom": 0.0})

        with pytest.raises(ValueError, match="misaligned"):
            VampireInput.from_exchange_graph(structure_with_extra_site, SUBLATTICE_IDS, igraph)


class TestMonteCarloSettings:
    def test_round_trips_through_as_dict(self):
        settings = MonteCarloSettings(system_size=3.0, temperature_step=10)

        assert MonteCarloSettings.from_dict(settings.as_dict()) == settings


class TestVampireOutput:
    def test_reads_the_mno_scan(self):
        output = VampireOutput.from_file(MNO_OUTPUT)

        assert len(output.temperature) == 100
        assert output.temperature[0] == 5
        assert output.temperature[-1] == 995
        assert len(output.material_magnetisation) == 2  # the two antiparallel Mn sublattices
        assert output.material_magnetisation[0][0] == approx(0.996027)
        assert len(output.susceptibility_components) == 3
        assert len(output.susceptibility) == 100

    def test_critical_temperature_of_mno_is_the_sublattice_order_drop(self):
        # The sublattice magnetisation falls fastest from 0.33 at 415 K to 0.25 at 425 K.
        assert VampireOutput.from_file(MNO_OUTPUT).critical_temperature == 420

    def test_critical_temperature_is_the_midpoint_of_the_steepest_drop(self):
        output = scan([0, 10, 20, 30], [1.0, 0.9, 0.1, 0.0])

        assert output.critical_temperature == 15

    @pytest.mark.parametrize(
        "sublattice_order",
        [
            [1.0, 0.95, 0.9, 0.8, 0.7],  # transition above the scan
            [0.05, 0.04, 0.03, 0.03, 0.02],  # transition below the scan
            [1.0, 0.95, 0.9, 0.85, 0.1],  # drop in the last interval: may continue above the scan
            [1.0, 0.1, 0.05, 0.04, 0.03],  # drop in the first interval: may start below the scan
        ],
        ids=["still_ordered", "already_disordered", "drop_at_end", "drop_at_start"],
    )
    def test_critical_temperature_rejects_a_scan_that_misses_the_transition(self, sublattice_order: list[float]):
        output = scan([0, 10, 20, 30, 40], sublattice_order)

        with pytest.raises(ValueError, match="does not bracket"):
            _ = output.critical_temperature

    def test_splits_the_material_and_susceptibility_columns(self, tmp_path: Path):
        # temperature, magnetisation, two materials, then chi_x, chi_y, chi_z and chi of the length
        output_file = tmp_path / "output"
        output_file.write_text("# header\n5 0.9 0.8 0.7 1 2 3 4\n10 0.6 0.5 0.4 5 6 7 8\n")
        output = VampireOutput.from_file(output_file)

        assert output.material_magnetisation == [[0.8, 0.5], [0.7, 0.4]]
        assert output.susceptibility_components == [[1, 5], [2, 6], [3, 7]]
        assert output.susceptibility == [4, 8]

    def test_rejects_an_output_without_material_columns(self, tmp_path: Path):
        output_file = tmp_path / "output"
        output_file.write_text("# header\n5 0.9 1 2 3 4\n10 0.8 5 6 7 8\n")

        with pytest.raises(ValueError, match="columns"):
            VampireOutput.from_file(output_file)
