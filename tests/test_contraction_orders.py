"""Tests of the hard-coded contraction orders of the fixed :class:`lasyten.PlanarDiagram` of tenpy."""

# Copyright (C) TeNPy Developers, Apache license

import lasyten as lasy
import numpy as np
import pytest
from lasyten.models import sites

from tenpy.algorithms import mps_common
from tenpy.networks import mpo, mps

# All diagrams of tenpy that are fixed at import time, with the cost of their contraction order.
# The orders are hard-coded in the diagram definitions, since lasyten does not (yet) optimize them
# (tenpy/lasyten#168). The costs are those of the optimal order for chi >> w, d (for 'LP2 @ bra-W-ket3',
# 'LP3 @ bra-W-ket2' and 'bra-W-ket3 @ RP2' only if w <= d) and are guarded by test_contraction_cost,
# such that a change of a diagram (or of the default order of lasyten) shows up.
# Symbols: chi = MPS bond, d = physical leg, w = MPO bond (or bond of a coupling), c = leg of a charge.
DIAGRAMS = {
    'ZeroSiteH.op': (mps_common.ZeroSiteH.op_diagram, 'chi^4 w^1'),
    'ZeroSiteH.matvec': (mps_common.ZeroSiteH.matvec_diagram, 'chi^3 w^1'),
    'OneSiteH.op': (mps_common.OneSiteH.op_diagram, 'chi^2 d^2 w^2 + chi^4 d^2 w^1'),
    'OneSiteH.matvec': (mps_common.OneSiteH.matvec_diagram, 'chi^2 d^2 w^2 + chi^3 d^1 w^1'),
    'TwoSiteH.op': (mps_common.TwoSiteH.op_diagram, 'chi^2 d^4 w^2 + chi^4 d^4 w^1'),
    'TwoSiteH.matvec': (mps_common.TwoSiteH.matvec_diagram, 'chi^2 d^3 w^2 + chi^3 d^2 w^1'),
    'DummyTwoSiteH.matvec': (mps_common.DummyTwoSiteH.matvec_diagram, 'chi^1 d^2 x^1'),
    'MPO.variance_LP': (mpo.MPO._variance_LP_contraction, 'chi^2 d^2 w^3 + chi^3 d^1 w^2'),
    'MPOEnvironment.LP': (mpo.MPOEnvironment.LP_contraction, 'chi^2 d^2 w^2 + chi^3 d^1 w^1'),
    'MPOEnvironment.RP': (mpo.MPOEnvironment.RP_contraction, 'chi^2 d^2 w^2 + chi^3 d^1 w^1'),
    'mps.LP2 @ TM': (mps.mps_contraction_diagram_operations['LP2 @ TM'], 'chi^3 d^1'),
    'mps.LP2 @ bra-W-ket2': (mps.mps_contraction_diagram_operations['LP2 @ bra-W-ket2'], 'chi^2 d^2 + chi^3 d^1'),
    'mps.LP3 @ bra-W-ket3': (
        mps.mps_contraction_diagram_operations['LP3 @ bra-W-ket3'],
        'chi^2 d^2 w^2 + chi^3 d^1 w^1',
    ),
    'mps.LP2 @ bra-W-ket3': (
        mps.mps_contraction_diagram_operations['LP2 @ bra-W-ket3'],
        'chi^2 d^2 w^1 + chi^3 d^1 w^1',
    ),
    'mps.LP3 @ bra-W-ket2': (
        mps.mps_contraction_diagram_operations['LP3 @ bra-W-ket2'],
        'chi^2 d^2 w^1 + chi^3 d^1 w^1',
    ),
    'mps.LP2 @ RP2': (mps.mps_contraction_diagram_operations['LP2 @ RP2'], 'chi^2'),
    'mps.LP3 @ RP3': (mps.mps_contraction_diagram_operations['LP3 @ RP3'], 'chi^2 w^1'),
    'mps.TM @ RP2': (mps.mps_contraction_diagram_operations['TM @ RP2'], 'chi^3 d^1'),
    'mps.LP2c @ TM': (mps.mps_contraction_diagram_operations['LP2c @ TM'], 'c^1 chi^3 d^1'),
    'mps.TM @ RP2c': (mps.mps_contraction_diagram_operations['TM @ RP2c'], 'c^1 chi^3 d^1'),
    'mps.bra-W-ket2 @ RP2': (mps.mps_contraction_diagram_operations['bra-W-ket2 @ RP2'], 'chi^2 d^2 + chi^3 d^1'),
    'mps.bra-W-ket3 @ RP3': (
        mps.mps_contraction_diagram_operations['bra-W-ket3 @ RP3'],
        'chi^2 d^2 w^2 + chi^3 d^1 w^1',
    ),
    'mps.bra-W-ket3 @ RP2': (
        mps.mps_contraction_diagram_operations['bra-W-ket3 @ RP2'],
        'chi^2 d^2 w^1 + chi^3 d^1 w^1',
    ),
}

# (codomain, domain) of the tensors as they are stored by tenpy, as opposed to all legs in the codomain
STORED_SPLIT = {
    'Lp': (['vR*'], ['vR', 'wR']),
    'LP': (['vR*'], ['vR', 'wR']),
    'Rp': (['vL', 'wL', 'vL*'], []),
    'RP': (['vL', 'wL', 'vL*'], []),
    'W0': (['wL', 'p'], ['p*', 'wR']),
    'W1': (['wL', 'p'], ['p*', 'wR']),
    'W': (['wL', 'p'], ['p*', 'wR']),
    'Bk': (['vL', 'p'], ['vR']),
    'Bb': (['vR*'], ['vL*', 'p*']),
}


def random_tensors(diagram: lasy.PlanarDiagram, conserve: str | None) -> dict[str, lasy.SymmetricTensor]:
    """Random tensors for the placeholders of `diagram`, all legs in the codomain.

    A contracted pair of legs gets the spaces ``S`` and ``S.dual``. Legs with the dimension symbol
    ``d`` get the physical leg of the site given by `conserve`, all others a space with every sector
    of the physical leg, such that all blocks of the tensors exist.
    """
    if conserve in [None, 'Sz']:
        site = sites.SpinSite(0.5, conserve=conserve)
    elif conserve == 'SU2':
        site = sites.SpinSite(1, conserve='SU2')
    elif conserve in ['parity', 'N']:
        site = sites.SpinlessFermionSite(conserve=conserve)
    elif conserve == 'Fibonacci':
        site = sites.FibonacciAnyonSite()
    sectors = [np.array(sector) for sector in site.leg.sector_decomposition]
    virtual = lasy.ElementarySpace.from_defining_sectors(site.symmetry, sectors, [2] * len(sectors))
    space_of_symbol = dict(chi=virtual, w=virtual, c=virtual, x=virtual, d=site.leg)

    spaces = {}
    for name1, label1, name2, label2 in diagram.definition:
        symbol = str(diagram.tensors[name1].dims[diagram.tensors[name1].labels.index(label1)]).split('^')[0]
        spaces[name1, label1] = space_of_symbol[symbol]
        if name2 is not None:
            spaces[name2, label2] = space_of_symbol[symbol].dual
    return {
        name: lasy.SymmetricTensor.from_random_normal(
            [spaces[name, label] for label in placeholder.labels],
            [],
            labels=list(placeholder.labels),
            dtype=lasy.Dtype.complex128,
        )
        for name, placeholder in diagram.tensors.items()
    }


@pytest.mark.parametrize('name', DIAGRAMS)
def test_contraction_cost(name):
    diagram, expected_cost = DIAGRAMS[name]
    assert str(diagram.contraction_cost) == expected_cost


@pytest.mark.parametrize('conserve', [None, 'Sz', 'SU2', 'parity', 'N', 'Fibonacci'])
@pytest.mark.parametrize('name', DIAGRAMS)
def test_order_matches_definition(name, conserve):
    diagram, _ = DIAGRAMS[name]
    tensors = random_tensors(diagram, conserve)
    reference = lasy.PlanarDiagram(tensors=diagram.tensors, definition=diagram.definition, order='definition')
    result = diagram.evaluate(tensors)
    expect = reference.evaluate(tensors)
    if diagram.open_legs:
        result = lasy.planar_permute_legs(result, codomain=expect.codomain_labels, domain=expect.domain_labels)
        assert lasy.almost_equal(result, expect)
    else:  # fully contracted: the result is a scalar
        assert result == pytest.approx(expect)


def permute_to_stored_split(tensors: dict[str, lasy.SymmetricTensor], names: list[str]) -> None:
    """Planar-permute the tensors `names` in place to the (codomain, domain) split tenpy stores them in."""
    for name in names:
        if name == 'theta':
            # theta has only its right leg in the domain
            domain = ['vR']
            codomain = [label for label in tensors[name].labels if label != 'vR']
        else:
            codomain, domain = STORED_SPLIT[name]
        tensors[name] = lasy.planar_permute_legs(tensors[name], codomain=codomain, domain=domain)


# The splits of the input tensors that tenpy feeds to the effective Hamiltonians: which of the tensors
# are in the stored split (the others have all legs in the codomain).
# natural: as stored in the MPS and environments (e.g. `get_theta`); dmrg: theta with all legs in the
# codomain, as in `combine_theta` / `prepare_update_local`; from_LWR: also the environments with all
# legs in the codomain, as in `from_LP_W0_RP`.
EFFECTIVE_H_INPUT_SPLITS = {
    'natural': ['W0', 'W1', 'Lp', 'Rp', 'theta'],
    'dmrg': ['W0', 'W1', 'Lp', 'Rp'],
    'from_LWR': ['W0', 'W1'],
    'all_codomain': [],
}


@pytest.mark.parametrize('conserve', [None, 'Sz', 'SU2', 'parity', 'N', 'Fibonacci'])
@pytest.mark.parametrize('split', EFFECTIVE_H_INPUT_SPLITS)
@pytest.mark.parametrize('EffectiveH', [mps_common.ZeroSiteH, mps_common.OneSiteH, mps_common.TwoSiteH])
def test_effective_H_layout(EffectiveH, split, conserve):
    """The result of the matvec has ``acts_on`` as codomain, so the permute in ``EffectiveH.matvec`` is trivial."""
    diagram = EffectiveH.matvec_diagram
    tensors = random_tensors(diagram, conserve)
    permute_to_stored_split(tensors, [name for name in tensors if name in EFFECTIVE_H_INPUT_SPLITS[split]])
    result = diagram.evaluate(tensors)
    assert result.codomain_labels == EffectiveH.acts_on
    assert result.domain_labels == []


@pytest.mark.parametrize('conserve', [None, 'Sz', 'SU2', 'parity', 'N', 'Fibonacci'])
@pytest.mark.parametrize('bb_stored', [True, False], ids=['Bb_stored', 'Bb_codomain'])
@pytest.mark.parametrize('w_stored', [True, False], ids=['W_stored', 'W_codomain'])
@pytest.mark.parametrize('bk_stored', [True, False], ids=['Bk_stored', 'Bk_codomain'])
@pytest.mark.parametrize('rp_stored', [True, False], ids=['RP_stored', 'RP_codomain'])
def test_RP_contraction_layout(rp_stored, bk_stored, w_stored, bb_stored, conserve):
    """The result has the layout of a stored ``RP``, whatever the splits of the input tensors."""
    diagram = mpo.MPOEnvironment.RP_contraction
    tensors = random_tensors(diagram, conserve)
    stored = {'RP': rp_stored, 'Bk': bk_stored, 'W': w_stored, 'Bb': bb_stored}
    permute_to_stored_split(tensors, [name for name, is_stored in stored.items() if is_stored])
    result = diagram.evaluate(tensors)
    assert result.codomain_labels == ['vL', 'wL', 'vL*']
    assert result.domain_labels == []
