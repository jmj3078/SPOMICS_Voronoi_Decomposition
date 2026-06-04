import pytest
import anndata

from spomics_voronoi.simulation import SPOMICSSimulator
from spomics_voronoi.graph import SpatialMolecularGraph
from spomics_voronoi.simulation.well_grid import WellGrid


@pytest.fixture(scope="session")
def small_adata() -> anndata.AnnData:
    sim = SPOMICSSimulator(
        grid_shape=(4, 4),
        n_cell_types=2,
        n_genes=20,
        cells_per_well_range=(1, 3),
        n_spatial_domains=2,
        random_state=0,
    )
    return sim.simulate()


@pytest.fixture(scope="session")
def small_graph(small_adata) -> SpatialMolecularGraph:
    g = SpatialMolecularGraph(small_adata, k_neighbors=4)
    g.build()
    return g


@pytest.fixture(scope="session")
def small_well_grid(small_adata) -> WellGrid:
    return small_adata.uns["well_grid_obj"]
