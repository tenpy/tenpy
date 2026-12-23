import pytest


@pytest.fixture(scope='session')
def doctest_namespace():
    # Note: duplicate setup in doc/conf.py. This here is for pytest.
    import numpy
    import scipy
    import scipy.linalg

    import tenpy

    return {'tenpy': tenpy, 'np': numpy, 'npc': tenpy.linalg.np_conserved, 'scipy': scipy, 'scipy.linalg': scipy.linalg}
