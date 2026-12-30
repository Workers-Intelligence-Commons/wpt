"""What the tests of the corpus build (support/corpus_build.py) start
from: a new depot, served, and the decider's declaration."""

import pytest

from depots import Declaration, Depot

ME = Declaration("Ada Lovelace", "ada@example.org", True)


@pytest.fixture
def me():
    return ME


@pytest.fixture
def make_depot(tmp_path):
    """make_depot(name): a new depot in the test's folder, with the license
    CC0-1.0."""
    def make(name="depot"):
        depot = Depot.new(tmp_path / f"{name}.sqlite", name)
        depot.add_license("CC0-1.0", "Creative Commons Zero v1.0 Universal", "The CC0 text.")
        return depot
    return make
