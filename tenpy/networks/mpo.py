r"""Matrix product operator (MPO).

An MPO is the generalization of an :class:`~tenpy.networks.mps.MPS` to operators. Graphically::

    |         │            │            │
    |     ┏━━━┷━━━┓    ┏━━━┷━━━┓    ┏━━━┷━━━┓
    |   ──┨ W[0]  ┠────┨ W[1]  ┠────┨ W[2]  ┠── ...
    |     ┗━━━┯━━━┛    ┗━━━┯━━━┛    ┗━━━┯━━━┛
    |         │            │            │

So each 'matrix' has two physical legs ``p, p*`` instead of just one,
i.e. the entries of the 'matrices' are local operators.
Valid boundary conditions of an MPO are the same as for an MPS
(i.e. ``'finite' | 'segment' | 'infinite'``).
(In general, you can view the MPO as an MPS with larger physical space and bring it into
canonical form. However, unlike for an MPS, this doesn't simplify calculations.
Thus, an MPO has no `form`.)

We use the following label convention for the `W`::

    |           p*
    |           │
    |       ┏━━━┷━━━┓
    |   wL ─┨   W   ┠─ wR
    |       ┗━━━┯━━━┛
    |           │
    |           p


If an MPO is constructed using :mod:`tenpy`\ s ecosystem, i.e. via :class:`~tenpy.mpo.MPOGraph`,
some virtual bond states correspond to 'only identities to the left/right'.
These are marked by the summand labels ``'IdL'`` and ``'IdR'`` on the (direct sum) virtual legs
``wL``/``wR`` of the :attr:`_W` tensors, i.e. they are the labelled rows/columns of the grid of
operators that makes up each `W` (if there are such states); see :func:`partition_W`.

Similar as for the MPS, a bond index ``i`` is *left* of site `i`,
i.e. between sites ``i-1`` and ``i``.
"""
# Copyright (C) TeNPy Developers, Apache license

import copy
import logging
import warnings
from abc import ABCMeta, abstractmethod
from collections.abc import Hashable, Iterable, Sequence
from numbers import Complex
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import lasyten as lasy
import numpy as np
from lasyten import Coupling
from scipy.special import comb as sp_comb

from ..tools import (
    TruncationError,
    asConfig,
    inverse_permutation,
    lcm,
    svd_theta,
    to_iterable,
    vert_join,
)
from .mps import MPS, BaseEnvironment, MPSGeometry, TransferMatrix

# from .site import group_sites
from .terms import CouplingTerms, MultiCouplingTerms, OnsiteTerms, TermList, Terms

if TYPE_CHECKING:
    from ..models import CouplingModel

logger = logging.getLogger(__name__)

__all__ = [
    'MPO',
    'MPOGraph',
    'MPOEnvironment',
    'MPOEnvironmentBuilder',
    'MPOTransferMatrix',
    'grid_insert_ops',
]


class MPO(MPSGeometry):
    """Matrix product operator, finite (MPO) or infinite (iMPO).

    Parameters
    ----------
    sites : list of :class:`lasyten.Site`
        Defines the local Hilbert space for each site.
    Ws : list of :class:`~lasyten.Tensor`
        The 'matrices' of the MPO. Labels are ``wL, p, wR, p*`` (up to cyclic permutation).
    bc : {'finite' | 'segment' | 'infinite'}
        Boundary conditions as described in :mod:`~tenpy.networks.mps`.
        ``'finite'`` requires ``Ws[0].get_leg('wL').is_trivial`` and ``Ws[-1].get_leg('wR').is_trivial``.
    max_range : int | np.inf | None
        Maximum range of hopping/interactions (in unit of sites) of the MPO. ``None`` for unknown.
    explicit_plus_hc : bool
        If True, this flag indicates that the hermitian conjugate of the MPO should be
        computed and added at runtime, i.e., `self` is not (necessarily) hermitian.
    unit_cell_width : int
        See :attr:`~tenpy.models.lattice.Lattice.mps_unit_cell_width`.

    Attributes
    ----------
    dtype : :class:`lasyten.Dtype`
        The data type of the :attr:`_W`.
    bc : {'finite' | 'segment' | 'infinite'}
        Boundary conditions as described in :mod:`~tenpy.networks.mps`.
        ``'finite'`` requires ``Ws[0].get_leg('wL').is_trivial`` and ``Ws[-1].get_leg('wR').is_trivial``.
    max_range : int | np.inf | None
        Maximum range of hopping/interactions (in unit of sites) of the MPO. ``None`` for unknown.
    grouped : int
        Number of sites grouped together, see :meth:`group_sites`.
    explicit_plus_hc : bool
        If True, this flag indicates that the hermitian conjugate of the MPO should be
        computed and added at runtime, i.e., `self` is not (necessarily) hermitian.
    _W : list of :class:`~lasyten.Tensor`
        The matrices of the MPO. Labels are ``wL, p, wR, p*`` (up to cyclic permutation).
        For an MPO built via :class:`~tenpy.mpo.MPOGraph`, the virtual legs are direct sums whose
        summands are labelled; the ``'IdL'`` / ``'IdR'`` summands mark the states with only
        identities to the left / right. The usual upper block triangular structure can be extracted
        with :func:`partition_W`, and :meth:`MPOEnvironment.init_LP` / :meth:`MPOEnvironment.init_RP`
        project onto these summands to build the trivial boundary environments.
        See :meth:`show_W_grid` for inspecting the block structure of these tensors.
    _valid_bc : tuple of str
        Class attribute. Valid boundary conditions; the same as for an MPS.
    _graph : None | list of {dict of {(int,int): :class:`~tenpy.linalg.np_conserved.Array`}}
        Represents the graph structure of `self`.
        `_graph[j_site][(i,j)] = op` where `op=self._W[j_site][i,j]` iff `npc.norm(op)>0`
        Defaults to `None` if the graph is invalid or has not yet been built
    _outer_permutation : None | False | list of int
        Relevant only for iMPOs and segment MPOs with contractible outer virtual legs:
        `self._W[0].get_leg("wL")`, `self._W[-1].get_leg("wR")`
        Ordering of the outer virtual legs such that `self` is upper triangular w.r.t. the whole unit cell.
        Follows the constraint that the first entry is the ``'IdL'`` and the last entry the ``'IdR'``
        summand of the outer virtual legs.
        Defaults to `None` if the ordering has not yet been checked of False if ordering the MPO is not possible
        **Note:** This ordering is valid only with respect to the **whole unit cell**, not for
        internal `'wL'/'wR'` legs.
    _cycles : None | dict {int: list of int}
        Contains one entry `_cycles[i0] = [i0, i1, ..., iL = i0]` for each index `i0` of the outer
        virtual leg that connects to itself.
        The cycle is `_W[0][i0, i1] * _W[1][i1, i2] * ... * _W[L-1][iL-1, iL]`
        Defaults to None if :attr:`_outer_permutation` does not exist.

    """

    def __init__(
        self,
        sites: list[lasy.Site],
        Ws: list[lasy.Tensor],
        bc: Literal['finite', 'segment', 'infinite'] = 'finite',
        max_range: int | float | None = None,  # float only if float('inf')
        explicit_plus_hc: bool = False,
        mps_unit_cell_width: int | None = None,
    ):
        super().__init__(sites, bc, unit_cell_width=mps_unit_cell_width)
        self.dtype = dtype = lasy.Dtype.common(*[W.dtype for W in Ws])
        self._W = [W.as_dtype(dtype) for W in Ws]
        self.grouped = 1
        self.max_range = max_range
        self.explicit_plus_hc = explicit_plus_hc

        self._graph = None
        # for iterative environment initialization
        self._outer_permutation = None
        self._cycles = None

        self.test_sanity()

    @property
    def IdL(self):
        raise ValueError(
            'MPO.IdL has been deprecated. This information now lives in the labelled grid inside the _W tensors'
        )

    @property
    def IdR(self):
        raise ValueError(
            'MPO.IdR has been deprecated. This information now lives in the labelled grid inside the _W tensors'
        )

    def _reset_graph(self):
        # set proper defaults and avoid carrying graph if not valid
        self._graph = None
        self._outer_permutation = None
        self._cycles = None

    def _make_graph(self, norm_tol=1e-12):
        """Construct :attr:`_graph`

        This function builds the MPOGraph represented by `self` in a sligthly different format.

        Parameters
        ----------
        norm_tol : float
            Entries in :attr:`_W` are considered zero if their norm is smaller than `norm_tol`.

        """
        raise NotImplementedError('TODO: MPO._graph')
        if self._graph is not None:
            return
        # build graph, no checks for loops etc.
        self._graph = [{} for _ in range(len(self.sites))]
        for i in range(self.L):
            W = self.get_W(i)
            W.itranspose(['wL', 'wR', 'p', 'p*'])
            chiL, chiR, _, _ = W.shape
            for jL in range(chiL):
                for jR in range(chiR):
                    op = W[jL, jR]
                    if npc.norm(op) > norm_tol:
                        self._graph[i][(jL, jR)] = op

    def _make_graph_from_couplings(self, couplings_with_start, norm_tol=1e-12):
        """Construct a MPO graph from lasyten Couplings using hash-based indexing.

        Each coupling hash uniquely identifies a class of interaction. Global virtual bond
        indices (jL, jR) are allocated once per unique coupling hash and reused for every
        placement of that coupling on the chain.

        Parameters
        ----------
        couplings_with_start : list of (Coupling, int)
            Each entry is ``(coupling, start_site)`` where ``start_site`` is the index
            of the first site the coupling acts on.
        norm_tol : float
            Graph entries with operator norm below this threshold are omitted.

        """
        raise NotImplementedError('TODO: MPO._graph')
        if self._graph is not None:
            return

        self._graph = [{} for _ in range(self.L)]

        # Map hash → base virtual-bond offset allocated for that coupling type.
        hash_to_jL_base = {}
        next_bond_idx = 0  # next free global virtual bond index

        for coupling, start_site in couplings_with_start:
            if not isinstance(coupling, Coupling):
                raise TypeError(f'Expected Coupling, got {type(coupling)}')

            coupling_hash = coupling  # Coupling is directly hashable
            factorization = coupling.factorization
            num_tensors = len(factorization)
            num_sites = len(coupling.sites)

            if num_tensors != num_sites:
                raise ValueError(f'Coupling factorization has {num_tensors} tensors for {num_sites} sites')

            # Allocate global bond offsets for each internal virtual leg once per hash.
            # A coupling with num_tensors tensors has (num_tensors - 1) internal bonds.
            if coupling_hash not in hash_to_jL_base:
                # Each internal bond needs as many global indices as its dimension.
                offsets = [next_bond_idx]  # offsets[k] = global base for internal bond k
                for k in range(num_tensors - 1):
                    # bond dim between tensor k and tensor k+1 = wR dim of tensor k
                    wR_dim = factorization[k].get_leg_co_domain('wR').dim
                    next_bond_idx += wR_dim
                    offsets.append(next_bond_idx)
                hash_to_jL_base[coupling_hash] = offsets

            offsets = hash_to_jL_base[coupling_hash]

            for local_idx, tensor in enumerate(factorization):
                site_idx = (start_site + local_idx) % self.L

                # Rearrange to (wL, wR, p, p*)
                # Transpose so  op[jL,jR,:,:] is in (p, p*) order.
                tensor_rearranged = lasy.planar_permute_legs(tensor, codomain=['wL', 'wR'], domain=['p', 'p*'])
                # Read-only dense view under Eigen (do not mutate in place).
                arr = tensor_rearranged.to_numpy(understood_braiding=True)

                arr = arr.transpose(0, 1, 3, 2)  # → (chiL, chiR, d, d) axes (wL, wR, p, p*)

                chiL, chiR = arr.shape[0], arr.shape[1]
                jL_base = offsets[local_idx]
                jR_base = offsets[local_idx + 1] if local_idx + 1 < len(offsets) else offsets[-1]

                for jL in range(chiL):
                    for jR in range(chiR):
                        op = arr[jL, jR]  # (d, d) — axes (p, p*)
                        if np.linalg.norm(op) > norm_tol:
                            global_jL = jL_base + jL
                            global_jR = jR_base + jR
                            self._graph[site_idx][(global_jL, global_jR)] = op

    def _order_graph(self):
        """Find an ordering for :attr:`_graph` if possible

        Checks whether `self` can be brought into upper triangular form
        and updates :attr:`_outer_permutation` and :attr:`_cycles` accordingly.

        .. note ::

            - Attempting to do this makes only sense if the MPO is periodic.
              The upper triangular form applies to **the whole unit cell**.
              In particular, the MPO matrices :attr:`_W` are **not** ordered.
            - Ordering the graph can fail for multiple reasons. This is generally not
              critical and :attr:`_outer_permutation` should be set to `False`.
              If an error occurs, we raise a `ValueError`, catch it at the end and
              prompt a distinct warning. Functions that require the upper triangular form
              should check the status via :attr:`_outer_permutation`.

        """
        raise NotImplementedError('TODO: MPO._graph')
        # check whether ordering the graph makes sense
        if self._outer_permutation is not None and not self._outer_permutation:
            warnings.warn(
                'Ordering the MPO was already tried and failed. '
                'If intentional, make sure that the MPO satisfies the requirements.'
            )
            return
        if self.bc == 'finite':
            warnings.warn("_order_graph() called for 'finite' MPO. This does not make sense.")
            self._outer_permutation = False
            return
        if self._graph is None:
            self._make_graph()
        if self.finite:  # segment
            try:
                self._W[0].get_leg('wL').test_contractible(self._W[-1].get_leg('wR'))
            except ValueError:
                warnings.warn(
                    "_order_graph() called for 'segment' MPO with different "
                    'left and right outer virtual leg. If intentional, '
                    'ensure that outer virtual legs are contractible.'
                )
                self._outer_permutation = False
                return
        # attempting to order the graph makes sense
        try:
            cycle_params = self._graph_connections()
            j_IdL, j_IdR, j_other_cycles, j_upper, j_lower = self._sort_connections(cycle_params)
            outer_connections, _, cycles = cycle_params
            perm = [-1 for _ in range(self.chi[0])]
            offsets = [len(j_upper), -1]
            # IdL, IdR
            if j_IdL is not None:
                perm[0] = j_IdL
                offsets[0] += 1
            if j_IdR is not None:
                perm[-1] = j_IdR
                offsets[1] = -2
            # cycles
            for j, j_cycle in enumerate(j_other_cycles):
                perm[offsets[0] + j] = j_cycle

            # order j_upper / j_lower by iteratively removing all indices that do not couple to the block
            def sort_block(block):
                ordering = []
                while block:  # still indices left
                    js_step = [j for j in block if not outer_connections[j] & block]
                    if len(js_step) == 0:  # Illegal cycle
                        raise ValueError(
                            'Index ordering failed: '
                            'Illegal cycle A1 -> A2 -> ... -> A1 over multiple '
                            'unit cells found. '
                            'Increasing the unit cell might fix this problem.'
                        )
                    # reverse: order indices with same depth in ascending order
                    for j in reversed(js_step):
                        ordering.append(j)
                        block.remove(j)
                return ordering

            # upper indices
            j_upper_ordered = sort_block(j_upper)
            for index, j in enumerate(j_upper_ordered):
                perm[offsets[0] - 1 - index] = j
            # lower indices
            j_lower_ordered = sort_block(j_lower)
            for index, j in enumerate(j_lower_ordered):
                perm[offsets[1] - index] = j
            # ordering was successful
            self._cycles = {cycle[0]: cycle for cycle in cycles}
            self._outer_permutation = perm
        except ValueError as e:
            # graph cannot be ordered
            warnings.warn('Ordering the MPO failed: ' + str(e))
            self._outer_permutation = False

    def _graph_connections(self):
        """Helper function for :meth:`_order_graph`.

        Determine all connections of the outer virtual leg
            outer_leg[i] -> {outer_leg[j] | i,j connected by MPO graph}

        Returns
        -------
        outer_connections : list of {set of int}
            One entry for each index of the outer leg,
            containing a set of all indices it connects to.
        j_cycles : set of int
            Indices of the outer virtual leg that connect to themselves
        cycles : list of {list of int}
            The corresponding cycles as in :attr:`_cycles`.

        """
        raise NotImplementedError('TODO: MPO._graph')
        j_cycles = []
        cycles = []
        outer_connections = []
        for j_outer in range(self.chi[0]):
            grid = [[-1 for _ in range(_chi)] for _chi in self.chi]
            grid[0][j_outer] = j_outer
            # forward
            for j_site, layer in enumerate(self._graph):
                js_connected = set(j for i, j in layer if i in grid[j_site])
                for j_edge in js_connected:
                    grid[j_site + 1][j_edge] = j_edge
            # connected indices
            outer_connections.append([j for j in grid[-1] if j != -1])
            # loop present
            if grid[-1][j_outer] == j_outer:
                j_cycles.append(j_outer)
                loop = [j_outer]
                j_current = j_outer
                # backward propagation
                for j_right in range(self.L - 1, -1, -1):
                    js_backward = [i for i, j in self._graph[j_right] if j == j_current and i in grid[j_right]]
                    if len(js_backward) != 1:
                        # only simple paths supported
                        # NOTE: Paths with multiple branches that reconnect can work in principle,
                        #       but are not supported by MPOEnvironmentBuilder
                        raise ValueError(f'Loop missing or multiple loops found for outer index {j_outer}')
                    j_current = js_backward[0]
                    loop.append(j_current)
                cycles.append(list(reversed(loop)))
        return [set(x) for x in outer_connections], set(j_cycles), cycles

    def _sort_connections(self, graph_connections):
        """Sort the outer virtual leg into blocks

        Helper function for `self._order_graph()`

        Categorize the indices of the outer virtual leg into:
            1) `IdL`
            2) `IdR`
            3) other cycles -> indices with cycles distinct from `IdL` and `IdR`
            4) upper indices -> indices without connections FROM other cycles
            5) lower indices -> indices that other cycles connects to

        Returns
        -------
        j_IdL : int | None
            `IdL`
        j_IdR : int | None
            `IdR`
        other_cycles : set of int
            other cycles
        j_upper : set of int
            upper indices
        j_lower : set of int
            lower indices

        """
        raise NotImplementedError('TODO: MPO._graph')
        outer_connections, j_cycles, _ = graph_connections
        # check IdL, IdR valid
        j_IdL, j_IdR = self.IdL[0], self.IdR[-1]
        if (j_IdL is not None) and (j_IdL < 0):
            j_IdL = self.chi[0] + j_IdL
        if (j_IdR is not None) and (j_IdR < 0):
            j_IdR = self.chi[-1] + j_IdR
        if (j_IdL is not None) and (j_IdL not in j_cycles):
            raise ValueError('Connection IdL -> IdL missing')
        if (j_IdR is not None) and (j_IdR not in j_cycles):
            raise ValueError('Connection IdR -> IdR missing')
        for j, connection in enumerate(outer_connections):
            if j != j_IdL and j_IdL in connection:
                raise ValueError(f'Outer index {j} -> IdL connection found ?!')
        if (j_IdR is not None) and (len(outer_connections[j_IdR]) != 1):
            raise ValueError('IdR connects to different index ?!')
        # check loops and indices
        other_cycles = set(j for j in j_cycles if j != j_IdL and j != j_IdR)
        if not other_cycles:  # only loops are IdL, IdR
            return j_IdL, j_IdR, set(), set(j for j in range(self.chi[0]) if j not in j_cycles), set()
        j_upper = set()
        j_lower = set()
        other_cycle_connections = set().union(*(outer_connections[j_loop] for j_loop in other_cycles))
        for j, connection in enumerate(outer_connections):
            if j not in j_cycles:
                if j in other_cycle_connections:  # existing connection some_loop -> label_j
                    j_lower.add(j)
                    if connection & other_cycles:  # existing connection label_j -> some loop
                        raise ValueError(f'Connection I -> loop1 and loop2 -> I found for Index I={j}')

                else:  # Default: add to j_upper if not a lower index
                    j_upper.add(j)
        return j_IdL, j_IdR, other_cycles, j_upper, j_lower

    def copy(self):
        """Make a shallow copy of `self`."""
        return copy.copy(self)

    def save_hdf5(self, hdf5_saver, h5gr, subpath):
        """Export `self` into a HDF5 file.

        This method saves all the data it needs to reconstruct `self` with :meth:`from_hdf5`.

        Specifically, it saves
        :attr:`sites`,
        :attr:`max_range`,
        :attr:`unit_cell_width` (under these names),
        :attr:`_W` as ``"tensors"``, and
        :attr:`bc` as ``"boundary_condition"``.
        Moreover, it saves :attr:`L`, :attr:`explicit_plus_hc` and :attr:`grouped` as HDF5 attributes,
        as well as the maximum of :attr:`chi` under the name ``max_bond_dimension``.
        The :attr:`symmetry` and :attr:`dtype` are not saved separately, but recovered from the
        sites and tensors when loading.

        Parameters
        ----------
        hdf5_saver : :class:`~tenpy.tools.hdf5_io.Hdf5Saver`
            Instance of the saving engine.
        h5gr : :class`Group`
            HDF5 group which is supposed to represent `self`.
        subpath : str
            The `name` of `h5gr` with a ``'/'`` in the end.

        """
        hdf5_saver.save(self.sites, subpath + 'sites')
        hdf5_saver.save(self._W, subpath + 'tensors')
        h5gr.attrs['grouped'] = self.grouped
        hdf5_saver.save(self.bc, subpath + 'boundary_condition')
        hdf5_saver.save(self.max_range, subpath + 'max_range')
        hdf5_saver.save(self.unit_cell_width, subpath + 'unit_cell_width')
        h5gr.attrs['explicit_plus_hc'] = self.explicit_plus_hc
        h5gr.attrs['L'] = self.L  # not needed for loading, but still useful metadata
        h5gr.attrs['max_bond_dimension'] = np.max(self.chi)  # same
        # building the graph / ordering it takes <1s for reasonable MPOs, so not worth saving it

    @classmethod
    def from_hdf5(cls, hdf5_loader, h5gr, subpath):
        """Load instance from a HDF5 file.

        This method reconstructs a class instance from the data saved with :meth:`save_hdf5`.

        Parameters
        ----------
        hdf5_loader : :class:`~tenpy.tools.hdf5_io.Hdf5Loader`
            Instance of the loading engine.
        h5gr : :class:`Group`
            HDF5 group which is represent the object to be constructed.
        subpath : str
            The `name` of `h5gr` with a ``'/'`` in the end.

        Returns
        -------
        obj : cls
            Newly generated class instance containing the required data.

        """
        # TODO option to load from tenpy v1?
        obj = cls.__new__(cls)  # create class instance, no __init__() call
        hdf5_loader.memorize_load(h5gr, obj)

        obj.sites = hdf5_loader.load(subpath + 'sites')
        obj.symmetry = obj.sites[0].symmetry
        obj._W = hdf5_loader.load(subpath + 'tensors')
        obj.dtype = lasy.Dtype.common(*[W.dtype for W in obj._W])
        obj.grouped = hdf5_loader.get_attr(h5gr, 'grouped')
        obj.bc = hdf5_loader.load(subpath + 'boundary_condition')
        obj.max_range = hdf5_loader.load(subpath + 'max_range')
        obj.unit_cell_width = int(hdf5_loader.load(subpath + 'unit_cell_width'))
        obj.explicit_plus_hc = h5gr.attrs.get('explicit_plus_hc', False)
        obj._graph = None
        obj._outer_permutation = None
        obj._cycles = None
        obj.test_sanity()
        return obj

    @classmethod
    def from_grids(
        cls,
        sites,
        grids,
        bc='finite',
        IdL=None,
        IdR=None,
        Ws_qtotal=None,
        legs=None,
        max_range=None,
        explicit_plus_hc=False,
        mps_unit_cell_width=None,
    ):
        """Initialize an MPO from `grids`.

        Parameters
        ----------
        sites : list of :class:`~tenpy.models.lattice.Site`
            Defines the local Hilbert space for each site.
        grids : list of list of list of entries
            For each site (outer-most list) a matrix-grid (corresponding to ``wL, wR``)
            with entries being or representing (see :func:`grid_insert_ops`) onsite-operators.
        bc : {'finite' | 'segment' | 'infinite'}
            Boundary conditions as described in :mod:`~tenpy.networks.mps`.
        IdL : (iterable of) {int | None}
            Indices on the bonds, which correspond to 'only identities to the left'.
            A single entry holds for all bonds.
        IdR : (iterable of) {int | None}
            Indices on the bonds, which correspond to 'only identities to the right'.
        Ws_qtotal : (list of) total charge
            The `qtotal` to be used for each grid. Defaults to zero charges.
        legs : list of :class:`~tenpy.linalg.charge.LegCharge`
            List of charges for 'wL' legs left of each `W`, L + 1 entries.
            The last entry should be the conjugate of the 'wR' leg,
            i.e. identical to ``legs[0]`` for 'infinite' `bc`.
            By default, determine the charges automatically. This is limited to cases where
            there are no "dangling open ends" in the MPO graph. (The :class:`MPOGraph` can handle
            those cases, though.)
        max_range : int | np.inf | None
            Maximum range of hopping/interactions (in unit of sites) of the MPO.
            ``None`` for unknown.
        explicit_plus_hc : bool
            If True, the Hermitian conjugate of the MPO is computed at runtime,
            rather than saved in the MPO.
        unit_cell_width : int
            See :attr:`~tenpy.models.lattice.Lattice.mps_unit_cell_width`.

        See Also
        --------
        grid_insert_ops : used to plug in `entries` of the grid.
        tenpy.linalg.np_conserved.grid_outer : used for final conversion.

        """
        raise NotImplementedError('TODO: MPO.from_grids')
        chinfo = sites[0].leg.chinfo
        L = len(sites)
        assert len(grids) == L  # wrong arguments?
        grids = [grid_insert_ops(site, grid) for site, grid in zip(sites, grids)]
        if Ws_qtotal is None:
            Ws_qtotal = [chinfo.make_valid()] * L
        else:
            Ws_qtotal = chinfo.make_valid(Ws_qtotal)
            if Ws_qtotal.ndim == 1:
                Ws_qtotal = [Ws_qtotal] * L
        IdL = cls._get_Id(IdL, L)  # TODO: removed, now labels in cells of _W
        IdR = cls._get_Id(IdR, L)  # TODO: removed, now labels in cells of _W
        if legs is None:
            if bc != 'infinite':
                # ensure that we have only a single entry in the first and last leg
                # i.e. project grids[0][:, :] -> grids[0][IdL[0], :]
                # and         grids[-1][:, :] -> grids[-1][:,IdR[-1], :]
                first_grid = grids[0]
                last_grid = grids[-1]
                if len(first_grid) > 1:
                    grids[0] = [first_grid[IdL[0]]]
                    IdL[0] = 0
                    IdR[0] = None
                if len(last_grid[0]) > 1:
                    grids[-1] = [[row[IdR[-1]]] for row in last_grid]
                    IdR[-1] = 0
                    IdL[-1] = None
                legs = _calc_grid_legs_finite(chinfo, grids, Ws_qtotal, None)
            else:
                legs = _calc_grid_legs_infinite(chinfo, grids, Ws_qtotal, None, IdL[0])
        # now build the `W` from the grid
        assert len(legs) == L + 1
        Ws = []
        for i in range(L):
            W = npc.grid_outer(grids[i], [legs[i], legs[i + 1].conj()], Ws_qtotal[i], ['wL', 'wR'])
            Ws.append(W)
        # no graph
        return cls(sites, Ws, bc, IdL, IdR, max_range, explicit_plus_hc, mps_unit_cell_width)

    @classmethod
    def from_wavepacket(cls, sites, coeff, op, eps=1.0e-15, unit_cell_width=None):
        r"""Create a (finite) MPO wave packet representing ``sum_i coeff[i] op_i``.

        Note that we define it only for finite systems; a generalization to infinite systems
        is not straight forward due to normalization issues: the individual terms vanish in
        the thermodynamic limit!

        Parameters
        ----------
        sites : list of :class:`~tenpy.models.lattice.Site`
            Defines the local Hilbert space for each site.
        coeff : list of float/complex
            Wave packet coefficients.
        op : str
            Name of the operator to be applied.
        eps : float
            Discard terms where ``abs(coeff[i]) < eps``.

        Examples
        --------
        Say you have fermions, so ``op='Cd'``, and want to create
        a gaussian wave packet :math:`\sum_x \alpha_x c^\dagger_x` with
        :math:`\alpha_x \propto e^{-0.5(x-x_0)^2/\sigma^2} e^{i k_0 x}`.
        Then you would use

        .. testsetup :: from_wavepacket

            from lasyten.sites import SpinlessFermionSite
            from tenpy.networks.mpo import MPO
            from tenpy.networks.mps import MPS
            import numpy as np

        .. doctest :: from_wavepacket

            >>> (
            ...     L,
            ...     k0,
            ...     x0,
            ...     sigma,
            ... ) = 50, np.pi / 8.0, 10.0, 5.0
            >>> x = np.arange(L)
            >>> coeff = np.exp(-1.0j * k0 * x) * np.exp(-0.5 * (x - x0) ** 2 / sigma**2)
            >>> coeff /= np.linalg.norm(coeff)
            >>> site = SpinlessFermionSite(conserve='N')
            >>> wp = MPO.from_wavepacket([site] * L, coeff, 'Cd')
            >>> wp.chi == [1] + [2] * (L - 1) + [1]
            True

        Indeed, we can apply this to a (vacuum) MPS and get the correct state:

        .. doctest :: from_wavepacket

            >>> psi = MPS.from_product_state([site] * L, ['empty'] * L, unit_cell_width=L)
            >>> wp.apply(psi, dict(compression_method='SVD'))
            TruncationError()
            >>> C = psi.correlation_function('Cd', 'C')
            >>> C_expected = np.conj(coeff)[:, np.newaxis] * coeff[np.newaxis, :]
            >>> bool(np.max(np.abs(C - C_expected)) < 1.0e-10)
            True

        """
        raise NotImplementedError('Not adapted. Also check docstring!')
        coeff = np.asarray(coeff)
        assert coeff.shape == (len(sites),)
        L = len(sites)
        assert L >= 2
        first_nonzero = np.nonzero(coeff)[0][0]
        needs_JW = sites[first_nonzero].op_needs_JW(op)
        upper_left = 'JW' if needs_JW else 'Id'

        grids = []
        for i in range(L):
            local = None if abs(coeff[i]) < eps else [(op, coeff[i])]
            grid = [[upper_left, local], [None, 'Id']]
            if i == 0:
                grid = grid[:1]  # first row only
            if i == L - 1:  # last column only
                grid = [grid[0][1:], grid[1][1:]]
            grids.append(grid)
        IdL = [0] + [None] * L
        # note: for finite bc, the JW string ends at site 0, so we don't need to worry about
        # extending it to the left; but for infinite MPS, the first environment for applying the
        # MPO to an MPS would need a non-trivial modification that is not captured when setting
        # IdL=0!
        IdR = [None] * L + [0]
        # no graph
        return cls.from_grids(sites, grids, 'finite', IdL, IdR, mps_unit_cell_width=unit_cell_width)

    def test_sanity(self):
        """Sanity check, raises ValueErrors, if something is wrong."""
        super().test_sanity()
        for i in range(self.L):
            S = self.sites[i]
            W = self.get_W(i)
            if S.leg != W.get_leg_co_domain('p') or S.leg != W.get_leg_co_domain('p*'):
                raise ValueError(f'incompatible physical leg on site {i:d}')
            if self.bc == 'infinite' or i + 1 < self.L:
                W2 = self.get_W(i + 1)
                if W.get_leg_co_domain('wR') != W2.get_leg_co_domain('wL'):
                    raise ValueError(f'incompatible virtual leg between sites {i:d} and {i + 1:d}')
            if self.bc == 'finite':
                left_trivial = self.get_W(0).get_leg('wL').is_trivial
                right_trivial = self.get_W(self.L - 1).get_leg('wR').is_trivial
                if not (left_trivial and right_trivial):
                    raise ValueError('For finite bc, the wL/wR legs at the boundary must be trivial')

    @property
    def chi(self):
        """Dimensions of the virtual bonds."""
        return [W.get_leg('wL').dim for W in self._W] + [self._W[-1].get_leg('wR').dim]

    def get_W(self, i: int, copy=False) -> lasy.Tensor:
        """Return `W` at site `i`."""
        i_in_unit_cell, num_unit_cells = self._to_valid_site_index(i, return_num_unit_cells=True)
        W = self._W[i_in_unit_cell]
        if copy:
            W = W.copy()
        return self.shift_Tensor_unit_cells(W, num_unit_cells=num_unit_cells, inplace=copy)

    def set_W(self, i: int, W: lasy.Tensor):
        """Set `W` at site `i`. Note that ``W`` may be modified in-place."""
        assert W.labels.are('wL', 'p', 'wR', 'p*', planar=True)
        i_in_unit_cell, num_unit_cells = self._to_valid_site_index(i, return_num_unit_cells=True)
        self._W[i_in_unit_cell] = self.shift_Tensor_unit_cells(W, -num_unit_cells)
        self._reset_graph()

    def show_W_grid(self, i: int) -> str:
        """Visual representation of the block-structure of the W tensor on site `i`.

        For a summarized display, the following cases are distinguished as cells::

            - ``'  '`` i.e. an empty cell, if the cell is zero
            - ``'Id'`` if the cell is an onsite-identity crossing a virtual wire
            - ``'~I'`` if the cell is proportional to, but not equal to, the identity
            - ``'**'`` for any other cell

        """
        return _show_W_grid(self.get_W(i))

    def enlarge_mps_unit_cell(self, factor=2):
        """Repeat the unit cell for infinite MPS boundary conditions; in place.

        Parameters
        ----------
        factor : int
            The new number of sites in the unit cell will be increased from `L` to ``factor*L``.

        """
        if int(factor) != factor:
            raise ValueError('`factor` should be integer!')
        if factor <= 1:
            raise ValueError("can't shrink!")
        if self.finite:
            raise ValueError("can't enlarge finite MPO")
        factor = int(factor)
        L = self.L
        self._W = [self.get_W(j) for j in range(0, factor * L)]
        self.sites = [self.get_site(j) for j in range(0, factor * self.L)]
        self.IdL = factor * self.IdL[:-1] + [self.IdL[-1]]
        self.IdR = factor * self.IdR[:-1] + [self.IdR[-1]]
        self.unit_cell_width *= factor
        if self._graph is not None:
            self._graph = factor * self._graph
        # can keep self._ordering_checked, outer_permutations
        if self._outer_permutation:
            self._cycles = {i0: factor * cycle[:-1] + [cycle[-1]] for i0, cycle in self._cycles.items()}
        self.test_sanity()

    def group_sites(self, n=2, grouped_sites=None):
        """Modify `self` inplace to group sites.

        Group each `n` sites together using the :class:`~tenpy.networks.site.GroupedSite`.
        This might allow to do TEBD with a Trotter decomposition,
        or help the convergence of DMRG (in case of too long range interactions).

        Parameters
        ----------
        n : int
            Number of sites to be grouped together.
        grouped_sites : None | list of :class:`~tenpy.networks.site.GroupedSite`
            The sites grouped together.

        """
        raise NotImplementedError('TODO: group_sites')
        if grouped_sites is None:
            grouped_sites = npc.group_sites(self.sites, n, charges='same')
        else:
            assert grouped_sites[0].n_sites == n
        if self.max_range is not None and self.max_range != np.inf:
            min_n = max(min([gs.n_sites for gs in grouped_sites]), 1)
            self.max_range = int(np.ceil(self.max_range / min_n))
        Ws = []
        IdL = []
        IdR = [self.IdR[0]]
        i = 0
        for gs in grouped_sites:
            new_W = self.get_W(i).itranspose(['wL', 'p', 'p*', 'wR'])
            for j in range(1, gs.n_sites):
                W = self.get_W(i + j).itranspose(['wL', 'p', 'p*', 'wR'])
                new_W = npc.tensordot(new_W, W, axes=[-1, 0])
            comb = [list(range(1, 1 + 2 * gs.n_sites, 2)), list(range(2, 2 + 2 * gs.n_sites, 2))]
            new_W = new_W.combine_legs(comb, pipes=[gs.leg, gs.leg.conj()])
            Ws.append(new_W.iset_leg_labels(['wL', 'p', 'p*', 'wR']))
            IdL.append(self.get_IdL(i))
            i += gs.n_sites
            IdR.append(self.get_IdR(i - 1))
        IdL.append(self.IdL[-1])
        self.IdL = IdL
        self.IdR = IdR
        self._W = Ws
        self.sites = grouped_sites
        self.grouped = self.grouped * n
        self._reset_graph()

    def extract_segment(self, first, last):
        """Extract a segment from the MPO.

        Parameters
        ----------
        first, last : int
            The first and last site to *include* into the segment.

        Returns
        -------
        cp : :class:`MPO`
            A `copy` of self with "segment" boundary conditions.

        See Also
        --------
        tenpy.networks.mps.MPS.extract_segment : similar method for MPS.

        """
        sites_per_ring = self.L // self.unit_cell_width
        unit_cell_width, remainder = divmod(last + 1 - first, sites_per_ring)
        if remainder != 0:
            msg = f'Number of sites must be an integer multiple of unit_cell_width={unit_cell_width}.'
            raise ValueError(msg)
        L = self.L
        sites = [self.sites[i % L] for i in range(first, last + 1)]
        W = [self.get_W(i) for i in range(first, last + 1)]
        cp = self.__class__(sites, W, 'segment', self.max_range, self.explicit_plus_hc, unit_cell_width)  # no graph
        cp.grouped = self.grouped
        return cp

    def make_U(self, dt: float | complex, approximation: Literal['I', 'II'] = 'II') -> MPO:
        r"""Creates the U_I or U_II propagator from the given Hamiltonian `self`.

        Approximations of MPO exponentials following :cite:`zaletel2015`.

        Parameters
        ----------
        dt : float | complex
            The time step per application of the propagator.
            Should be imaginary for real time evolution!
        approximation : ``'I' | 'II'``
            Selects the approximation, :meth:`make_U_I` (``'I'``) or :meth:`make_U_II` (``'II'``).

        Returns
        -------
        U : :class:`~tenpy.networks.mpo.MPO`
            The propagator, i.e. approximation :math:`U ~= exp(H*dt)`

        """
        if approximation == 'II':
            return self.make_U_II(dt)
        elif approximation == 'I':
            return self.make_U_I(dt)
        raise ValueError(repr(approximation) + ' not implemented')

    def make_U_I(self, dt: float | complex) -> MPO:
        r"""Creates the :math:`U_I` propagator with `W_I` tensors.

        Parameters
        ----------
        dt : float|complex
            The time step per application of the propagator.
            Should be imaginary for real time evolution!

        Returns
        -------
        UI : :class:`~tenpy.networks.mpo.MPO`
            The propagator, i.e. approximation :math:`U_I ~= exp(H*dt)`

        Raises
        ------
        ValueError
            If the MPO does not have the ``'IdL'`` / ``'IdR'`` labels, see :meth:`has_IdL_IdR_labels`,
            or not the structure described in :func:`partition_W` (e.g. rescaled tensors or entries
            below the diagonal blocks).

        """
        if self.explicit_plus_hc:
            raise NotImplementedError(
                "MPO.make_U_I() assumes hermitian H, you can't use "
                'the `explicit_plus_hc=True` flag!\n'
                'See also https://github.com/tenpy/tenpy/issues/265'
            )
        if not self.has_IdL_IdR_labels():
            raise ValueError(
                "MPO.make_U_I() needs an MPO in the standard form with the summand labels 'IdL' and 'IdR' "
                'on its virtual legs, see MPO.has_IdL_IdR_labels().'
            )
        U_list = []

        for i, W in enumerate(self._W):
            left = self.finite and i == 0
            right = self.finite and i == self.L - 1
            A, B, C, D, Id = partition_W(W, left_boundary=left, right_boundary=right)
            Id = lasy.tensor_from_grid([[Id]], ['wL', 'wR'], stack_labels=(['Id'], ['Id']))
            if left and right:
                raise RuntimeError
            elif left:
                grid = [[Id + dt * D, C]]
            elif right:
                grid = [[Id + dt * D], [dt * B]]
            else:
                grid = [[Id + dt * D, C], [dt * B, A]]
            U = lasy.tensor_from_grid(grid, ['wL', 'wR'])
            assert 'Id' in U.get_leg('wL').summand_labels
            assert 'Id' in U.get_leg('wR').summand_labels
            U_list.append(U)

        return MPO(self.sites, U_list, self.bc, np.inf, mps_unit_cell_width=self.unit_cell_width)

    def make_U_II(self, dt):
        r"""Creates the :math:`U_{II}` propagator.

        Parameters
        ----------
        dt : float|complex
            The time step per application of the propagator. Should be imaginary for real time evolution!

        Returns
        -------
        U_II : :class:`~tenpy.networks.mpo.MPO`
            The propagator, i.e. approximation :math:`UII ~= exp(H*dt)`

        """
        if self.explicit_plus_hc:
            raise NotImplementedError(
                "MPO.make_U_II() assumes hermitian H, you can't use "
                'the `explicit_plus_hc=True` flag!\n'
                'See also https://github.com/tenpy/tenpy/issues/265'
            )
        backend = self._W[0].backend  # TODO should probably be an MPO attr in the long term
        device = self._W[0].device

        # create leg, operators on auxiliary hard-core boson spaces
        boson_leg = lasy.ElementarySpace.from_trivial_sector(2, symmetry=self.symmetry)
        Id_b = lasy.SymmetricTensor.from_eye([boson_leg], backend, labels=['b', 'b*'], device=device)
        b = lasy.SymmetricTensor.from_dense_block(
            [[0, 0], [1, 0]], [boson_leg], [boson_leg], backend, labels=['b', 'b*'], device=device
        )

        U_list = []
        for i, W in enumerate(self._W):
            left = self.finite and i == 0
            right = self.finite and i == self.L - 1
            A, B, C, D, Id = partition_W(W, left_boundary=left, right_boundary=right)
            # TODO we will want a N-arg outer I assume
            # TODO  v1 implementation deals with single entries of [wL, wR] i.e. with remaining dims
            #       [b, b*, p, p*] and exponentiates those. what does that mean here?
            #       is it enough to demand that all cells are single sectors?
            #       what happens to the wL/wR legs under exponentiation? ...?

        print((Id_b, b, A))  # just for linter...
        raise NotImplementedError('U_II is not ported yet. Use U_I in the meantime')
        return MPO(self.sites, U_list, self.bc, max_range=self.max_range, mps_unit_cell_width=self.unit_cell_width)

    def expectation_value(
        self, psi: MPS, tol: float = 1.0e-10, max_range: int = 100, init_env_data={}
    ) -> float | complex:
        """Calculate ``<psi|self|psi>/<psi|psi>`` (or density for infinite).

        For infinite MPS, it **assumes** that `self` is extensive, e.g. a Hamiltonian
        but not a unitary, and returns the expectation value *density*.
        For finite MPS, it just returns the total value.

        This function is just a small wrapper around :meth:`expectation_value_finite`,
        :meth:`expectation_value_power` or :meth:`expectation_value_TM`.

        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The state in which to calculate the expectation value.
        tol, max_range :
            See :meth:`expectation_value_power`.
        init_env_data : dict
            Optional environment data, if known.

        Returns
        -------
        exp_val : float/complex
            The expectation value of `self` with respect to the state `psi`.
            For an infinite MPS: the (energy) density per site.

        """
        if self.finite:
            return self.expectation_value_finite(psi, **init_env_data)
        elif self.max_range is None or self.max_range > 10 * self.L:
            return self.expectation_value_TM(psi, tol=tol, **init_env_data)
        else:
            return self.expectation_value_power(psi, tol=tol, max_range=max_range, **init_env_data)

    def expectation_value_finite(self, psi: MPS, init_env_data={}) -> float | complex:
        """Calculate ``<psi|self|psi>/<psi|psi>`` for finite MPS.

        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The state in which to calculate the expectation value.
        init_env_data : dict
            Optional environment data (for segment MPS).

        Returns
        -------
        exp_val : float/complex
            The expectation value of `self` with respect to the state `psi`
            (extensive, not the density).

        """
        if psi.bc == 'segment':
            if len(init_env_data) == 0:
                init_env_data['start_env_sites'] = 0
                warnings.warn(
                    'MPO.expectation_value(psi) with segment psi needs environments! '
                    'Can only estimate value completely ignoring contributions '
                    'across segment boundaries!'
                )
        env = MPOEnvironment(psi, self, psi, **init_env_data)
        val = env.full_contraction(0)  # handles explicit_plus_hc
        return np.real_if_close(val)

    def expectation_value_TM(self, psi: MPS, tol: float = 1.0e-10, init_env_data={}) -> float | complex:
        """Calculate ``<psi|self|psi>/<psi|psi> / L`` from the MPOTransferMatrix.

        Only for infinite MPS, and **assumes** that the Hamiltonian is an extensive sum of
        (quasi)local terms, and that the MPO has all :attr:`IdL` and :attr:`IdR` defined.

        Diagonalizing the :class:`MPOTransferMatrix` allows to find energy densities for infinite
        systems even for hamiltonians with infinite (exponentially decaying) range.


        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The state in which to calculate the expectation value.
        tol : float
            Precision for finding the eigenvectors of the transfer matrix.
        init_env_data : dict
            Optional guess for the environment data.

        Returns
        -------
        exp_val : float/complex
            The expectation value density of `self` with respect to the state `psi`.

        """
        if psi.finite:
            raise ValueError('not infinite MPS')
        if np.linalg.norm(psi.norm_test()) > tol:
            psi = psi.copy()
            psi.canonical_form()
        guess = init_env_data.get('init_RP', None)
        TM = MPOTransferMatrix(self, psi, transpose=False, guess=guess)
        val, vec = TM.dominant_eigenvector(tol=tol)
        if abs(1.0 - val) > tol * 10.0:
            logger.warning('MPOTransferMatrix eigenvalue not 1: got 1. - %.3e', 1.0 - val)
        E = TM.energy(vec)  #  handles explicit_plus_hc
        return np.real_if_close(E)

    def expectation_value_power(self, psi: MPS, tol: float = 1.0e-10, max_range: int = 100) -> float | complex:
        """Calculate ``<psi|self|psi>/<psi|psi>`` with a power-method.

        Only for infinite MPS, and **assumes** that the Hamiltonian is an extensive sum of
        (quasi)local terms, and that the MPO has all :attr:`IdL` and :attr:`IdR` defined.
        Only for infinite MPS.

        Instead of diagonalizing the MPOTransferMatrix like :meth:`expectation_value_TM`, this
        method uses just considers terms of the MPO starting in the first unit cell and then
        continues to contract tensors until convergence. For infinite-range MPOs, this converges
        like a power-method (i.e. slower than :meth:`expectation_value_TM`), but for finite-range
        MPOs it's likely faster, and conceptually cleaner.

        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The state in which to calculate the expectation value.
        tol : float
            For infinite MPO containing exponentially decaying long-range terms, stop evaluating
            further terms if the terms in `LP` have norm < `tol`.
        max_range : int
            Ignored for finite `psi`.
            Contract at most ``self.L * max_range`` sites, even if `tol` is not reached.
            In that case, issue a warning.

        Returns
        -------
        exp_val : float/complex
            The expectation value of `self` with respect to the state `psi`.
            For an infinite MPS: the density per site.

        """
        if psi.finite:
            raise ValueError('not infinite MPS')
        env = MPOEnvironment(psi, self, psi, start_env_sites=0)
        L = lcm(self.L, psi.L)
        LP0 = env.init_LP(0)
        theta = psi.get_B(0, 'Th')
        LP = env.LP_contraction.evaluate(dict(LP=LP0, Bk=theta, W=self.get_W(0), Bb=theta.hc))
        for i in range(1, max(max_range, 1) * L):
            W = self.get_W(i)
            if i >= L:
                # have one full unit cell: don't use further terms starting with IdL
                keep = [i for i, l in enumerate(W.get_leg('wL').summand_labels) if l != 'IdL']
                proj = W.get_leg('wL').projection_onto_summands(
                    keep, backend=W.backend, labels=['wL', 'wR'], device=W.device
                )
                W = lasy.planar_contract_mask(W, proj, 'wL', 'wR')
                LP = lasy.planar_contract_mask(LP, proj.hc, 'wR', 'wR*', relabel2={'wL*': 'wR'})
            B = psi.get_B(i, 'B')
            LP = env.LP_contraction.evaluate(dict(LP=LP, Bk=B, W=W, Bb=B.hc))

            if i >= L - 1:
                RP = env.init_RP(i)
                current_value = lasy.planar_contraction(LP, RP, ['vR*', 'wR', 'vR'], ['vL*', 'wL', 'vL'])

                # remove following identities
                keep = [i for i, l in enumerate(LP.get_leg('wR').summand_labels) if l not in ['IdL', 'IdR']]
                if len(keep) == 0:
                    # no more terms left, and we need to break early, cant construct proj below
                    break
                proj = LP.get_leg('wR').projection_onto_summands(
                    keep, backend=LP.backend, labels=['wR', 'wL'], device=LP.device
                )
                LP_converged = lasy.planar_contract_mask(LP, proj, 'wR', 'wL')
                if lasy.norm(LP_converged) < tol:
                    break  # no more terms left
        else:  # no break
            msg = f'Tolerance {tol:.2e} not reached within {max_range:d} sites'
            warnings.warn(msg, stacklevel=2)
        current_value = current_value.to_numpy()
        if self.explicit_plus_hc:
            current_value = current_value + np.conj(current_value)
        return np.real_if_close(current_value / L)

    def _expectation_value_environment(self, psi, *args):
        # TODO: Might be worth implementing?
        raise NotImplementedError('Could be implemented using MPOEnvironmentBuilder')

    # Order chosen on purpose; optimal for chi >> w, d.
    _variance_LP_contraction = lasy.PlanarDiagram(
        tensors='LP[vR*, wR2, wR1, vR], Bk[vL, p, vR], W1[wL, p, wR, p*], W2[wL, p, wR, p*], Bb[vR*, p*, vL*]',
        definition=(
            'LP:vR* @ Bb:vL*, LP:wR2 @ W2:wL, LP:wR1 @ W1:wL, LP:vR @ Bk:vL, '
            'Bk:p @ W1:p*, Bk:vR -> vR, '
            'W1:p @ W2:p*, W1:wR -> wR1, '
            'W2:p @ Bb:p*, W2:wR -> wR2, '
            'Bb:vR* -> vR*'
        ),
        dims=dict(chi=['vR', 'vR*', 'vL', 'vL*'], w=['wL', 'wR', 'wR1', 'wR2'], d=['p', 'p*']),
        order='LP @ Bb, LP @ W2, LP @ W1, LP @ Bk',
    )

    def variance(self, psi: MPS, exp_val: float | complex | None = None) -> float | complex:
        """Calculate ``<psi|self^2|psi> - <psi|self|psi>^2``.

        Works only for finite systems (``NotImplementedError`` otherwise). Ignores the
        :attr:`~tenpy.networks.mps.MPS.norm` of `psi`. Not implemented for :attr:`explicit_plus_hc`.
        ``<psi|self^2|psi>`` is obtained by contracting the network of `psi`, two copies of the
        MPO (sharing the physical legs) and `psi.hc` from left to right with
        :class:`lasyten.PlanarDiagram`, starting and ending in the ``'IdL'`` and ``'IdR'`` summands
        of the MPO legs, respectively.

        .. todo ::
            This is a naive, expensive implementation contracting the full network.
            Try to follow :arXiv:`1711.01104` for a better estimate; would that even work in
            the infinite limit?

        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            State for which the variance should be taken.
        exp_val : float/complex | None
            The result of ``<psi|self|psi> = self.expectation_value(psi)`` if known;
            otherwise obtained from :meth:`expectation_value`.
            (Set this to 0 to obtain only the part ``<psi|self^2|psi>``.)

        Returns
        -------
        variance : float | complex
            The variance (extensive, not the density).

        """
        if self.bc != 'finite' or psi.bc != 'finite':
            raise NotImplementedError('MPO.variance works only for finite systems')
        if self.L != psi.L:
            raise ValueError('expect same L')
        if self.explicit_plus_hc:
            raise NotImplementedError('not implemented for explicit_plus_hc flag')
        assert self.L >= 1
        if exp_val is None:
            exp_val = self.expectation_value(psi)

        env = MPOEnvironment(psi, self, psi)
        # start with LP[vR*, wR1, vR] projected on IdL and add a second MPO leg, also projected on IdL
        LP = env.init_LP(0)
        LP.labels.update({'wR': 'wR1'})
        W = self.get_W(0)
        wL = W.get_leg('wL')
        LP = lasy.add_trivial_leg(LP, 1, label='wR2', is_dual=not wL.is_dual)
        mask = wL.projection_onto_summand('IdL', backend=LP.backend, labels=['wL', 'wR'], device=LP.device)
        LP = lasy.tdot(LP, mask, 'wR2', 'wL')
        LP.labels.update({'wR': 'wR2'})
        LP = lasy.permute_legs(LP, codomain=['wR2', 'wR1', 'vR', 'vR*'])
        for i in range(self.L):
            B = psi.get_B(i, form='Th' if i == 0 else 'B')
            LP = self._variance_LP_contraction.evaluate(dict(LP=LP, Bk=B, W1=self.get_W(i), W2=self.get_W(i), Bb=B.hc))
        # project both MPO legs on IdR (leaving trivial legs) and contract the virtual legs
        for label in ['wR1', 'wR2']:
            mask = (
                self.get_W(self.L - 1)
                .get_leg('wR')
                .projection_onto_summand('IdR', backend=LP.backend, labels=['new', 'wL'], device=LP.device)
            )
            LP = lasy.tdot(LP, mask, label, 'wL')
            LP.labels.update({'new': label})
        LP = lasy.squeeze_legs(LP, ['wR1', 'wR2'])
        H2 = lasy.trace(lasy.permute_legs(LP, codomain=['vR*'], domain=['vR']))
        return np.real_if_close(H2 - exp_val**2)

    def prefactor(self, i: int, ops) -> float | complex:
        """Get prefactor for a given string of operators in self.

        Parameters
        ----------
        i : int
            First site with non-identity operator.
        ops : list of str
            String of operators for which the prefactor is to be determined;
            the first entry is the name for the operator acting on site `i`,
            second entry on site `i` + 1, etc.

        Returns
        -------
        prefactor : float | complex
            The prefactor obtained from ``trace(dagger(ops), H) / norm``,
            where ``norm = trace(dagger(ops), ops)``

        """
        raise NotImplementedError('TODO: MPO')
        ops = to_iterable(ops)
        IdL = self.get_IdL(i)
        IdR_final = self.get_IdR(i + len(ops) - 1)
        if IdL is None or IdR_final is None:
            return 0.0
        contr = None
        for k, opname in enumerate(ops):
            j = i + k
            W = self.get_W(j)
            if contr is None:
                contr = W.take_slice(IdL, 'wL')
            else:
                proj = np.ones(contr.shape[0])
                IdL = self.get_IdL(j)
                IdR = self.get_IdR(j - 1)
                if IdL is not None:
                    proj[IdL] = 0.0
                if IdR is not None:
                    proj[IdR] = 0.0
                contr.iscale_axis(proj, 0)
                contr = npc.tensordot(contr, W, axes=['wR', 'wL'])
            site = self.sites[j % len(self.sites)]
            op = site.get_op(opname)
            op_norm = npc.tensordot(op.conj(), op, axes=[['p', 'p*'], ['p*', 'p']])
            contr = npc.tensordot(op.conj(), contr, axes=[['p', 'p*'], ['p*', 'p']]) / op_norm
        contr = contr[IdR_final]
        return contr

    def to_TermList(self, op_basis, start=None, max_range=None, cutoff=1.0e-12, ignore=['Id', 'JW']):
        """Obtain a `TermList` represented by self.

        This function is meant for debugging MPOs to make sure they have the terms one expects.
        Be aware of pitfalls with operator orthonormality, e.g. for fermions
        ``N = 0.5 * (Id + JW)`` might not appear as you expect due to `ignore`.


        Parameters
        ----------
        op_basis : (list of) list of str
            Local basis of operators in which to represent all terms of `self`,
            e.g. ``['Id', 'Sx', 'Sy', 'Sz']`` for spin-1/2 or ``['Id', 'JW', 'C', 'Cd']`` for
            fermions. Should be orthogonal with respect to the operator product
            ``<A|B> = tr(A^dagger B)``.
        start : (list of) int
            Extract terms starting on that/these sites, going to the right, i.e. the left-most
            index within each term is in `start`.
            If ``None``, take all terms starting in ``range(L)``, i.e. one MPS unit cell for
            infinite systems.
        cutoff : float
            Drop terms with prefactors (roughly) smaller than that.
            Strictly speaking, it might also drop larger terms if the term has larger weight on
            the right (in the MPO) than on the left.
        ignore : list of str
            Filter terms to not contain these operator names when they're not the left/rightmost
            operators in a term.

        Returns
        -------
        term_list : :class:`~tenpy.networks.terms.TermList`
            The terms in `self` with left-most index in `start`.

        """
        raise NotImplementedError('TODO: MPO')
        if start is not None:
            start = to_iterable(start)
        else:
            start = range(self.L)
        L = self.L
        if max_range is None:
            max_range = 5 * L
            if self.max_range is not None:
                max_range = min(max_range, self.max_range)
        if isinstance(op_basis[0], str):
            op_basis = [op_basis]
        all_terms = []
        all_prefs = []
        for i in start:
            partial_L = [None] * self.get_W(i).get_leg('wL').ind_len
            if self.get_IdL(i) is None:
                continue
            partial_L[self.get_IdL(i)] = [([], 1.0)]
            if self.finite:
                max_range = min(max_range, L - i - 1)
            for k in range(max_range + 1):
                j = i + k
                IdL = self.get_IdL(j)
                IdR = self.get_IdR(j)
                if IdR is None:
                    IdR = -1  # not equal to positive index
                site_j = self.sites[j % L]
                W = self.get_W(j)
                W = W.transpose(['wL', 'wR', 'p', 'p*'])
                op_basis_j = op_basis[j % len(op_basis)]
                partial_R = [None] * W.get_leg('wR').ind_len
                if k > 0 and IdL is not None:
                    partial_L[IdL] = None  # drop terms not starting at `start`
                for opname in op_basis_j:
                    op = site_j.get_op(opname)
                    op_dagger = op.conj().transpose()
                    op_norm = npc.tensordot(op, op_dagger, axes=[['p', 'p*'], ['p*', 'p']])
                    op_W = npc.tensordot(W, op_dagger, axes=[['p', 'p*'], ['p*', 'p']])
                    op_W = op_W.to_ndarray() / op_norm
                    op_W[np.abs(op_W) < cutoff] = 0.0
                    for x, y in zip(*np.nonzero(op_W)):
                        if partial_L[x] is None:
                            continue
                        pref_j = op_W[x, y]
                        if y == IdR:
                            # finish terms
                            for term, pref in partial_L[x]:
                                if abs(pref * pref_j) < cutoff:
                                    continue
                                all_terms.append(term + [(opname, j)])
                                all_prefs.append(pref * pref_j)
                        else:
                            if partial_R[y] is None:
                                partial_R[y] = []
                            new_partial = partial_R[y]
                            if k > 0 and opname in ignore:
                                for term, pref in partial_L[x]:
                                    new_partial.append((term, pref * pref_j))
                            else:
                                for term, pref in partial_L[x]:
                                    new_partial.append((term + [(opname, j)], pref * pref_j))
                partial_L = partial_R
                if all(t is None for t in partial_L):
                    break
        return TermList(all_terms, all_prefs)

    def dagger(self):
        """Return the hermitian conjugate of `self` as a new MPO, for any `bc`.

        The hermitian conjugate is taken on each ``W`` separately (cost linear in :attr:`L`): the physical
        legs are transposed and the entries are complex conjugated. The virtual legs keep their labels
        ``'wL'`` and ``'wR'``, their order and their ``'IdL'`` / ``'IdR'`` summand labels, such that the
        block upper triangular structure of the `W` (see :func:`partition_W`) is preserved.
        Taking the conjugate dualizes the virtual legs; they are flipped back with a gauge transformation,
        such that the virtual legs of the result have the same duality (``is_dual``) as those of `self`.
        The virtual basis of the result is therefore gauge transformed relative to `self`, the operator
        is not. The sectors of the physical legs are conjugated, e.g. a term ``S+ S-`` becomes ``S- S+``.
        The result can be added to `self`, e.g. ``H + H.dagger()`` is twice the hermitian part of `H`.
        For ``explicit_plus_hc=True`` a copy is returned.
        """
        if self.explicit_plus_hc:
            new = self.copy()
            new._W = list(self._W)  # `copy` is shallow; do not share the list with `self`
            return new
        # The conjugate of each W is bent back to the standard leg order and its (dualized) virtual
        # legs are flipped back: the bonds between sites as a gauge transformation, and the two outer
        # legs (contracted with each other for an infinite MPO, dummy legs for a finite MPO) on
        # their own, see `lasyten.models.dagger_factorization`.
        Ws = lasy.models.dagger_factorization(list(self._W), flip_boundary_legs=True)
        return MPO(self.sites, Ws, self.bc, self.max_range, mps_unit_cell_width=self.unit_cell_width)

    def is_hermitian(self, eps: float = 1.0e-10, max_range: int | None = None):
        """Check if `self` is a hermitian MPO.

        Shorthand for ``self.is_equal(self.dagger(), eps, max_range)``.
        """
        if self.explicit_plus_hc:
            return True
        return self.is_equal(self.dagger(), eps, max_range)

    def is_equal(self, other: MPO, eps: float = 1.0e-10, max_range: int | None = None) -> bool:
        """Check if `self` and `other` represent the same MPO to precision `eps`.

        To compare them efficiently we view `self` and `other` as MPS and compare the overlaps
        ``abs(<self|self> + <other|other> - 2 Re(<self|other>)) < eps*(<self|self>+<other|other>)``

        Parameters
        ----------
        other : :class:`MPO`
            The MPO to compare to.
        eps : float
            Precision threshold what counts as zero.
        max_range : None | int
            Ignored for finite MPS; for finite MPS we consider only the terms contained in the
            sites with indices ``range(self.L + 2 * max_range)``.
            None defaults to :attr:`max_range` (or :attr:`L` in case this is infinite or None).

        Returns
        -------
        equal : bool
            Whether `self` equals `other` to the desired precision.

        """
        if self.finite:
            num_sites = self.L
        elif max_range is not None and max_range < np.inf:
            num_sites = self.L + 2 * max_range
        elif self.max_range is not None and self.max_range < np.inf:
            num_sites = self.L + 2 * self.max_range
        else:
            num_sites = self.L + 2 * self.L
        ov = self.overlap(other, understood_infinite=True, num_sites=num_sites)
        s_norm = self.overlap(self, understood_infinite=True, num_sites=num_sites)
        o_norm = other.overlap(other, understood_infinite=True, num_sites=num_sites)
        dist = abs(s_norm - 2 * ov.real() + o_norm)
        return bool(dist < eps * abs(s_norm + o_norm))

    def apply(self, psi: MPS, options) -> MPO:
        """Apply `self` to an MPS `psi` and compress, updating `psi` with the result in-place.

        For infinite MPS, the assumed form of `self` is a product (e.g. a time evolution operator
        :math:`U= e^{-iH dt}`, not an (extensive) sum as a Hamiltonian would have.
        See :ref:`iMPSWarning` for more details.

        Options
        -------
        .. cfg:config :: ApplyMPO
            :include: VariationalApplyMPO, ZipUpApplyMPO

            compression_method : ``'SVD' | 'variational' | 'zip_up'``
                Mandatory.
                Selects the method to be used for compression.
                For the `SVD` compression, `trunc_params` is the only other option used.
            trunc_params : dict
                Truncation parameters as described in :cfg:config:`truncation`.


        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The state to which `self` should be applied, in place.
        options : dict
            See above.

        """
        options = asConfig(options, 'ApplyMPO')
        method = options['compression_method']
        trunc_params = options.subconfig('trunc_params')
        if method == 'SVD':
            self.apply_naively(psi)
            return psi.compress_svd(trunc_params)
        elif method == 'variational':
            from ..algorithms.mps_common import VariationalApplyMPO

            return VariationalApplyMPO(psi, self, options).run()
        elif method == 'zip_up':
            trunc_err = self.apply_zipup(psi, options)
            return trunc_err + psi.compress_svd(trunc_params)
        elif method == 'variationalQR':
            from ..algorithms.mps_common import QRBasedVariationalApplyMPO

            return QRBasedVariationalApplyMPO(psi, self, options).run()

        # TODO: zipup method infinite?
        raise ValueError('Unknown compression method: ' + repr(method))

    def apply_naively(self, psi):
        """Applies an MPO to an MPS (in place) naively, without compression.

        This function simply contracts the `W` tensors of the MPO to the `B` tensors of the
        MPS, resulting in an MPS with bond dimension `self.chi * psi.chi`.

        .. warning ::
            This function sets only a wild *guess* for the new singular values.
            You should either compress the MPS or at least call
            :meth:`~tenpy.networks.mps.MPS.canonical_form`.
            If you use :meth:`apply` instead, this will be done automatically.

        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The MPS to which `self` should be applied. Modified in place!

        """
        raise NotImplementedError

        bc = psi.bc
        if bc != self.bc:
            raise ValueError('Boundary conditions of MPS and MPO are not the same')
        if psi.L != self.L:
            raise ValueError('Length of MPS and MPO not the same')
        if self.explicit_plus_hc:
            raise NotImplementedError("Can't use explicit_plus_hc with apply_naively")
        for i in range(psi.L):
            B = npc.tensordot(psi.get_B(i, 'B'), self.get_W(i), axes=('p', 'p*'))
            if i == 0 and bc == 'finite':
                B = B.take_slice(self.get_IdL(i), 'wL')
                B = B.combine_legs(['wR', 'vR'], qconj=[-1])
                B.ireplace_labels(['(wR.vR)'], ['vR'])
                B.legs[B.get_leg_index('vR')] = B.get_leg('vR').to_LegCharge()
            elif i == psi.L - 1 and bc == 'finite':
                B = B.take_slice(self.get_IdR(i), 'wR')
                B = B.combine_legs(['wL', 'vL'], qconj=[1])
                B.ireplace_labels(['(wL.vL)'], ['vL'])
                B.legs[B.get_leg_index('vL')] = B.get_leg('vL').to_LegCharge()
            else:
                B = B.combine_legs([['wL', 'vL'], ['wR', 'vR']], qconj=[+1, -1])
                B.ireplace_labels(['(wL.vL)', '(wR.vR)'], ['vL', 'vR'])
                B.legs[B.get_leg_index('vL')] = B.get_leg('vL').to_LegCharge()
                B.legs[B.get_leg_index('vR')] = B.get_leg('vR').to_LegCharge()
            psi.set_B(i, B, 'B')

        # fix right leg of last tensor (reason: combine_legs sorts charges)
        if not psi.finite:
            left_leg = psi.get_B(psi.L).get_leg('vL')
            right_leg = psi.get_B(psi.L - 1).get_leg('vR')
            perm, _ = left_leg.sort()
            inv_perm = inverse_permutation(perm)
            inv_perm_flat = right_leg.perm_flat_from_perm_qind(inv_perm)
            # TODO: Do it without using `permute`. We do not need to touch the
            # blocks anyway, so we can just re-order B._qdata and the leg charges.
            B = psi.get_B(psi.L - 1).permute(inv_perm_flat, axis='vR')
            psi.set_B(psi.L - 1, B, 'B')

        if bc == 'infinite':
            # calculate (rather arbitrary) guess for S[0] (no we don't like it either)
            weight = np.ones(self.get_W(0).shape[self.get_W(0).get_leg_index('wL')]) * 0.05
            weight[self.get_IdL(0)] = 1
            weight = weight / np.linalg.norm(weight)
            S0 = np.kron(weight, psi.get_SL(0))  # order dictated by '(wL,vL)'
        else:
            S0 = np.ones(psi.get_B(0, None).get_leg('vL').ind_len)
        psi.set_SL(0, S0)
        for i in range(psi.L):
            psi.set_SR(i, np.ones(psi.get_B(i, None).get_leg('vR').ind_len))

    def apply_zipup(self, psi: MPS, options) -> TruncationError:
        """Applies an MPO to an MPS (in place) with the zip-up method.

        Described in Ref. :cite:`stoudenmire2010`.

        The 'W' tensors are contracted to the 'B' tensors with intermediate SVD
        compressions, truncated to bond dimensions `chi_max * m_temp`.

        .. warning ::
            The MPS afterwards is only approximately in canonical form
            (under the assumption that self is close to unity).
            You should either compress the MPS or at least call
            :meth:`~tenpy.networks.mps.MPS.canonical_form`.
            If you use :meth:`apply` instead, this will be done automatically.

        Parameters
        ----------
        psi : :class:`~tenpy.networks.mps.MPS`
            The MPS to which `self` should be applied. Modified in place!
        trunc_params : dict
            Truncation parameters as described in :cfg:config:`truncation`.


        Options
        -------
        .. cfg:config :: ZipUpApplyMPO

            trunc_params : dict
                Truncation parameters as described in :cfg:config:`truncation`.
            m_temp: int
                bond dimension will be truncated to `m_temp * chi_max`
            trunc_weight: float
                reduces cut for Schmidt values to `trunc_weight * svd_min`

        """
        raise NotImplementedError('TODO: MPO')
        options = asConfig(options, 'zip_up')
        m_temp = options.get('m_temp', 2, int)
        trunc_weight = options.get('trunc_weight', 1.0, 'real')
        trunc_params = options.subconfig('trunc_params')
        relax_trunc = trunc_params.copy()  # relaxed truncation criteria
        relax_trunc['chi_max'] *= m_temp
        if 'svd_min' in relax_trunc.keys():
            relax_trunc['svd_min'] *= trunc_weight
        trunc_err = TruncationError()
        bc = psi.bc
        if bc != self.bc:
            raise ValueError('Boundary conditions of MPS and MPO are not the same')
        if psi.L != self.L:
            raise ValueError('Length of MPS and MPO not the same')
        if bc != 'finite':
            raise ValueError('Only finite boundary conditions implemented')
        if self.explicit_plus_hc:
            raise NotImplementedError("Can't use explicit_plus_hc with apply_zipup")
        for i in range(psi.L):
            B = npc.tensordot(psi.get_B(i, 'B'), self.get_W(i), axes=('p', 'p*'))
            if i == 0 and bc == 'finite':
                B = B.take_slice(self.get_IdL(i), 'wL')
                B = B.combine_legs([['vL', 'p'], ['wR', 'vR']], qconj=[+1, -1])
                U, S, VH, err, norm_new = svd_theta(B, relax_trunc)
                trunc_err += err
                psi.norm *= norm_new
                U = U.split_legs()
                VH = VH.split_legs()
                VH.iscale_axis(S, 'vL')
                psi.set_SR(i, S)
                psi.set_B(i, U, 'A')
            elif i == psi.L - 1 and bc == 'finite':
                B = npc.tensordot(VH, B, axes=(['wR', 'vR'], ['wL', 'vL']))
                B = B.take_slice(self.get_IdR(i), 'wR')
                B = B.combine_legs(['vL', 'p'], qconj=[-1])
                U, S, VH, err, norm_new = svd_theta(B, relax_trunc, [B.qtotal, None])
                trunc_err += err
                psi.norm *= norm_new
                U = U.split_legs()
                psi.set_SR(i, S)
                psi.set_B(i, U, 'A')
            else:
                B = npc.tensordot(VH, B, axes=(['wR', 'vR'], ['wL', 'vL']))
                B = B.combine_legs([['vL', 'p'], ['wR', 'vR']], qconj=[1, -1])
                U, S, VH, err, norm_new = svd_theta(B, relax_trunc)
                trunc_err += err
                psi.norm *= norm_new
                U = U.split_legs()
                VH = VH.split_legs()
                VH.iscale_axis(S, 'vL')
                psi.set_SR(i, S)
                psi.set_B(i, U, 'A')

        return trunc_err

    def plus_identity(self, alpha, beta, sites=[0]):
        r"""Compute a new MPO :math:`alpha * 1 + beta * \mathtt{self}`.

        This can e.g. be used to make a simple (non-unitary) first-order approximation to
        the time evolution unitary :math:`e^{-i t H} \approx 1 - i t H`.

        This function only works for finite MPOs for now.

        Parameters
        ----------
        alpha : float|complex
            Coefficient for identity
        beta : float|complex
            Coefficient for existing MPO
        sites : list
            List of MPO indices of which tensors to modify

        Returns
        -------
        mpo : :class:`~tenpy.networks.mpo.MPO`
            MPO representing the operator :math:`\alpha * 1 + \beta O`

        Notes
        -----
        There is significant freedom in how we incorporate the linear
        combination into the MPO structure. One naive choice is to only modify the first tensor.

        The first tensor (ignoring the second wL entry since it's unnecessary)::

            [1 C D] -> [beta*1 beta*C alpha*1+beta*D]

        Another choice is to modify `N` tensors specified by the input argument `sites`.

        """
        raise NotImplementedError('TODO: MPO')

        if self.bc != 'finite':
            raise NotImplementedError('MPO.add_identity only works for finite MPO.')
        if self.explicit_plus_hc:
            raise NotImplementedError

        N = len(sites)
        assert N <= self.L
        if not set(sites).issubset(set(list(range(self.L)))):
            raise ValueError(f'The sites {sites} are not strictly contained in {{1, ..., {self.L - 1}}}.')
        if sorted(sites) != [*range(min(sites), max(sites) + 1)]:
            # test fails for non-contiguous sites. not sure why
            raise NotImplementedError

        t_beta = beta ** (1 / N)
        t_alpha = alpha / N

        IdL = self.IdL
        IdR = self.IdR

        chinfo = self.chinfo
        trivial = chinfo.make_valid()
        U = []
        counter = 0
        for k in range(0, self.L):
            labels = ['wL', 'wR', 'p', 'p*']
            W = self.get_W(k).itranspose(labels)
            assert np.all(W.qtotal == trivial)
            DL, DR, d, d = W.shape

            # TODO Note: parition_W has changed!
            A_npc, B_npc, C_npc, D_npc = partition_W(W, IdL[k], IdR[k], IdL[k + 1], IdR[k + 1])
            Id_npc = npc.eye_like(D_npc, labels=['p', 'p*'])
            dW = np.empty((DL, DR), dtype=object)

            # Get coefficients depending on if site k in sites and if so
            # what number site in sites it is.
            if k in sites:
                b = t_beta
                a = t_alpha
                g = 1 if counter != 0 else beta
                d = 1 if counter != N - 1 else beta
                counter = counter + 1
            else:
                b = g = d = 1.0
                a = 0.0

            # First Row - only this is modified
            dW[0, 0] = d * Id_npc
            for i in range(0, DR - 2):
                dW[0, i + 1] = b ** (counter) * C_npc[0, i]
            dW[0, -1] = (b**N) * D_npc + a * Id_npc
            # Middle Rows
            for i in range(0, DL - 2):
                for j in range(0, DR - 2):
                    dW[i + 1, j + 1] = b * A_npc[i, j]
                dW[i + 1, -1] = b ** (N - counter + 1) * B_npc[i, 0]
            # Bottom Rows
            dW[-1, -1] = g * Id_npc
            U.append(dW)

        assert counter == N
        # Sajant: We have enforced that the MPO look upper block triangular without any permutations
        IdL = [0] * (self.L + 1)
        IdR = [-1] * (self.L + 1)
        return MPO.from_grids(
            self.sites,
            U,
            self.bc,
            IdL,
            IdR,
            max_range=self.max_range,
            explicit_plus_hc=self.explicit_plus_hc,
            mps_unit_cell_width=self.unit_cell_width,
        )

    def overlap(self, other, understood_infinite: bool = False, num_sites: int = None) -> float | complex:
        """Overlap between two MPOs.

        For finite MPOs, this is the Frobenius inner product::

            <self|other> = Tr[hconj(self) @ other]

        For infinite MPOs, the TD limit of that overlap is always either 0, 1 or infinite,
        i.e. it is not helpful. Instead we choose a finite section of the infinite overlap diagram
        and project onto ``IdL`` on the left and ``IdR`` on the right. This means we effectively
        compute the overlap between those contributions to the MPOs that act trivially outside
        the finite section. The main motivation is a distance measure in :meth:`is_equal`.

        Parameters
        ----------
        other : MPO
            The other operator. Must have the same :attr:`finite`, and if finite the same :attr:`L`.
        understood_infinite : bool
            For infinite MPOs, the overlap has an unusual definition, see above.
            Set this flag to confirm you understand this and suppress the warning.
        num_sites : int
            Ignored for finite MPOs. For infinite MPOs, the number of sites that we contract.
            We project onto IdL on site ``0``, contract tensors from ``range(num_sites)``, and
            then project onto IdR. By default, we use ``L + 2 * max_range`` of whichever MPO has the
            larger value, where we substitute ``L`` for an unknown or infinite ``max_range``.

        """
        if self.finite and other.finite:
            assert self.L == other.L
            num_sites = self.L
        elif not self.finite and not other.finite:
            if num_sites is None:
                self_max_range = self.max_range
                if self_max_range is None or self_max_range == np.inf:
                    self_max_range = self.L
                other_max_range = other.max_range
                if other_max_range is None or other_max_range == np.inf:
                    other_max_range = other.L
                num_sites = max(self.L + 2 * self_max_range, other.L + 2 * other.max_range)
            assert num_sites >= self.L
            if not understood_infinite:
                msg = (
                    'The overlap between infinite MPOs has an unusual definition. Make sure '
                    'you understand it, then set `understood_infinite=True` to suppress '
                    'this warning.'
                )
                warnings.warn(msg, stacklevel=2)
        else:
            raise ValueError('cant take overlap between finite and infinite MPO')

        if self.explicit_plus_hc and other.explicit_plus_hc:
            # <A|B> = Tr[hc(A) B] = conj(Tr[hc(B) A]) = conj(Tr[A hc(B)]) = conj(<hc(A)|hc(B)>)
            # <A + hc(A) | B + hc(B)> = <A|B> + <hc(A)|B> + <A|hc(B)> + <hc(A)|hc(B)>
            #                         = <A|B> + <hc(A)|B> + conj(<hc(A)|B>) + conj(<A|B>)
            #                         = 2 Re[ <A|B> + <hc(A)|B> ]
            A_B = self._overlap_no_hc(other, num_sites=num_sites)
            hcA_B = self._overlap_no_hc(other, num_sites=num_sites, hconj_self=True)
            ov = 2 * (A_B + hcA_B).real()

        elif self.explicit_plus_hc:
            A_B = self._overlap_no_hc(other, num_sites=num_sites)
            hcA_B = self._overlap_no_hc(other, num_sites=num_sites, hconj_self=True)
            ov = A_B + hcA_B

        elif other.explicit_plus_hc:
            # <A|B + hc(B)> = <A|B> + <A|hc(B)> = <A|B> + conj(<hc(A)|B>)
            A_B = self._overlap_no_hc(other, num_sites=num_sites)
            hcA_B = self._overlap_no_hc(other, num_sites=num_sites, hconj_self=True)
            ov = A_B + hcA_B.conj()

        else:
            ov = self._overlap_no_hc(other, num_sites=num_sites)

        return ov

    def _overlap_no_hc(self, other: MPO, num_sites: int, hconj_self: bool = False) -> float | complex:
        """Internal version of :meth:`overlap` that ignores :attr:`explicit_plus_hc`.

        This computes the overlap for the MPO given by the tensors, ignoring any explicit hc.
        If ``hconj_self``, we use the hc of self instead, i.e. compute
        ``<hc(self)|other> = Tr[self @ other]``.
        """
        wA = lasy.grid_project(self.get_W(0), ['wL'], ['IdL'], squeeze=True)
        wB = lasy.grid_project(other.get_W(0), ['wL'], ['IdL'], squeeze=True)

        if hconj_self:
            res = lasy.planar_contraction(
                wA, wB, ['p', 'p*'], ['p*', 'p'], relabel1={'wR': 'wRa'}, relabel2={'wR': 'wRb'}
            )
            for i in range(1, num_sites):
                res = lasy.planar_contraction(res, self.get_W(i), 'wRa', 'wL', relabel2={'wR': 'wRa'})
                res = lasy.planar_contraction(
                    res, other.get_W(i), ['wRb', 'p*', 'p'], ['wL', 'p', 'p*'], relabel2={'wR': 'wRb'}
                )
        else:
            res = lasy.planar_contraction(
                wA.hc, wB, ['p', 'p*'], ['p*', 'p'], relabel1={'wR*': 'wRa'}, relabel2={'wR': 'wRb'}
            )
            for i in range(1, num_sites):
                res = lasy.planar_contraction(res, self.get_W(i).hc, 'wRa', 'wL*', relabel2={'wR*': 'wRa'})
                res = lasy.planar_contraction(
                    res, other.get_W(i), ['wRb', 'p*', 'p'], ['wL', 'p', 'p*'], relabel2={'wR': 'wRb'}
                )
        res = lasy.grid_project(res, ['wRa', 'wRb'], ['IdR', 'IdR'])
        return lasy.item(res)

    def distance(self, other: MPO, understood_infinite: bool = False, num_sites: int = None) -> float:
        """The Frobenius distance induced by the inner product :meth:`overlap`."""
        ov = self.overlap(other, understood_infinite=understood_infinite, num_sites=num_sites)
        s_norm = self.overlap(self, understood_infinite=understood_infinite, num_sites=num_sites)
        o_norm = other.overlap(other, understood_infinite=understood_infinite, num_sites=num_sites)
        dist = s_norm - 2 * ov.real() + o_norm
        if dist < -1e-14 * (s_norm + o_norm):
            raise RuntimeError('Negative distance encountered.')
        return abs(dist)

    def _to_valid_index(self, i, bond=False):
        """Make sure `i` is a valid index of a site.

        .. deprecated :: 1.2.0
            Use :meth:`~tenpy.networks.mps.MPSGeometry._to_valid_site_index`
            or :meth:`~tenpy.networks.mps.MPSGeometry._to_valid_bond_index` instead.
            Note that they have an additional return value.

        For finite systems, we just check if ``i`` is within bounds.
        For infinite systems, we return the index *within* the MPS unit cell that is equivalent to
        ``i``, by adding a suitable multiple of ``self.L``.
        """
        msg = '_to_valid_index methods have been deprecated. Use _to_valid_site_index or _to_valid_bond_index instead.'
        warnings.warn(msg, category=FutureWarning, stacklevel=2)
        if not self.finite:
            return i % self.L
        if i < 0:
            msg = (
                'Negative site indices for open boundary conditions are deprecated and will '
                'raise a ValueError in the future'
            )
            warnings.warn(msg, category=FutureWarning, stacklevel=3)
            i += self.L
        if i >= self.L + int(bond) or i < 0:
            raise KeyError(f'i = {i:d} out of bounds for finite MPO')
        return i

    def has_IdL_IdR_labels(self) -> bool:
        """Whether the virtual legs of `self` carry the summand labels ``'IdL'`` and ``'IdR'``.

        This is the standard upper-block-triangular sum form (see :func:`partition_W`), as generated
        e.g. by :class:`MPOGraph` / the models, which is required by various algorithms.
        Every virtual bond needs to have both ``'IdL'`` and ``'IdR'`` as summand labels.
        At the boundaries of a finite MPO (``bc == 'finite'``) only the respective existing one,
        i.e. the left leg of the first tensor has the single summand ``'IdL'`` and the right leg of
        the last tensor has the single summand ``'IdR'``. For other boundary conditions, all
        virtual legs need both labels.

        Returns
        -------
        bool
            ``True`` if all virtual legs have these labels, ``False`` otherwise, e.g. for MPOs with
            vanishing ``IdL`` or ``IdR`` columns or if the virtual legs have no summand labels.

        """
        for i, W in enumerate(self._W):
            for leg_name, boundary_label in [
                ('wL', 'IdL' if i == 0 else None),
                ('wR', 'IdR' if i == self.L - 1 else None),
            ]:
                labels = getattr(W.get_leg(leg_name), 'summand_labels', None)
                if labels is None:
                    return False
                if self.bc == 'finite' and boundary_label is not None:
                    if labels != [boundary_label]:
                        return False
                elif 'IdL' not in labels or 'IdR' not in labels:
                    return False
        return True

    def __add__(self, other):
        """Return an MPO representing `self + other`.

        This is a naive, block-wise addition without any compression!

        If both `self` and `other` are in the standard upper-block-triangular sum form, i.e. if
        :meth:`has_IdL_IdR_labels` is ``True`` and they actually have that structure (the
        ``IdL-IdL`` and ``IdR-IdR`` cells are the identity, and there are no entries below the
        diagonal blocks, see :func:`partition_W`), the ``IdL`` / ``IdR`` entries are shared:
        The virtual bond dimension of the result is the sum of those of `self` and `other`, minus
        the shared entries, and the result is again in this form and has the ``'IdL'`` and
        ``'IdR'`` labels, such that it can be added again, used in :class:`MPOEnvironment`,
        :meth:`make_U_I` etc. The labels of the other summands of the operands are *not* kept
        (they become ``''``, i.e. unlabelled), since they could clash between the operands.
        This also holds if one or both of them have no terms besides on-site terms on some bonds.
        Note that e.g. a rescaled first tensor ``2 * W[0]`` breaks the structure.

        Otherwise, we use the generic block-diagonal structure, i.e. the virtual bond dimension of
        the result is the sum of those of `self` and `other`.
        For finite bc, the outer virtual legs are trivial and the first / last tensor are
        stacked horizontally / vertically instead::

            |   W_left  =  [[W_self  W_other]]
            |
            |   W       =  [[W_self     0   ]
            |               [  0     W_other]]
            |
            |   W_right =  [[W_self ]
            |               [W_other]]

        The result of this fallback for finite bc keeps only the outer ``'IdL'`` (left leg of the
        first tensor) and ``'IdR'`` (right leg of the last tensor) summand labels, such that it can
        be used e.g. in :class:`MPOEnvironment` and for :meth:`expectation_value`.
        However, it is *not* in the standard form, i.e. :meth:`has_IdL_IdR_labels` is ``False`` and
        e.g. :meth:`make_U_I` is not available for it (it needs the labels *and* the structure
        described in :func:`partition_W`, and raises a ``ValueError`` otherwise).
        For ``'infinite'`` bc, the result of the fallback has no summand labels at all.

        Limitations (see also https://github.com/tenpy/tenpy/issues/676):

        - Finite MPOs need ``L > 1`` (same restriction as :meth:`make_U_I`).
        - ``'segment'`` boundary conditions are not supported.

        Parameters
        ----------
        other : :class:`MPO`
            MPO to be added to `self`. Needs the same boundary conditions, length and
            ``unit_cell_width``, as well as the same ``explicit_plus_hc`` flag as `self`.

        Returns
        -------
        sum_mpo : :class:`MPO`
            The sum `self + other`.

        Raises
        ------
        ValueError
            If the MPOs have different ``explicit_plus_hc``, ``bc``, ``L`` or ``unit_cell_width``,
            if the ``is_dual`` flags of their virtual legs ``wL`` or ``wR`` do not match, or if
            `self` is a finite MPO with ``L == 1``.
        NotImplementedError
            For ``'segment'`` bc.

        """
        if not isinstance(other, MPO):
            return NotImplemented
        if self.explicit_plus_hc != other.explicit_plus_hc:
            raise ValueError('Can not add MPOs with different explicit_plus_hc flags')
        if self.bc != other.bc:
            raise ValueError(f'Can not add MPOs with different bc: {self.bc!r} and {other.bc!r}')
        if self.bc == 'segment':
            raise NotImplementedError("Adding MPOs with 'segment' bc is not supported.")
        if other.L != self.L:
            raise ValueError(f'Can not add MPOs with different length L: {self.L} and {other.L}')
        if self.unit_cell_width != other.unit_cell_width:
            raise ValueError(
                f'Can not add MPOs with different unit_cell_width: {self.unit_cell_width} and {other.unit_cell_width}'
            )
        L = self.L
        if self.finite and L < 2:
            raise ValueError('Adding finite MPOs is only implemented for L > 1.')
        for i, (W1, W2) in enumerate(zip(self._W, other._W)):
            for leg_name in ['wL', 'wR']:
                if W1.get_leg(leg_name).is_dual != W2.get_leg(leg_name).is_dual:
                    raise ValueError(
                        f'Can not add MPOs with mismatching duality of the virtual leg {leg_name!r} '
                        f'of the tensor W[{i}]: is_dual={W1.get_leg(leg_name).is_dual} and '
                        f'is_dual={W2.get_leg(leg_name).is_dual}.'
                    )
        if all(mpo.has_IdL_IdR_labels() and mpo._has_upper_triangular_structure() for mpo in [self, other]):
            Ws = self._add_Ws_with_IdL_IdR(other)
        else:
            Ws = self._add_Ws_block_diagonal(other)

        if self.max_range is None or other.max_range is None:
            max_range = None
        else:
            max_range = max(self.max_range, other.max_range)
        return MPO(
            self.sites,
            Ws,
            self.bc,
            max_range=max_range,
            explicit_plus_hc=self.explicit_plus_hc,
            mps_unit_cell_width=self.unit_cell_width,
        )

    def _has_upper_triangular_structure(self) -> bool:
        """Whether all tensors have the upper-block-triangular structure described in :func:`partition_W`.

        Unlike :func:`partition_W`, this does not raise (and does not rely on ``assert``, which can
        be disabled), but returns ``False`` if :meth:`has_IdL_IdR_labels` is ``False`` or if the
        identity cells or the zero blocks are violated, e.g. for rescaled tensors.
        """
        if not self.has_IdL_IdR_labels():
            return False
        for i, W in enumerate(self._W):
            left = self.bc == 'finite' and i == 0
            right = self.bc == 'finite' and i == self.L - 1
            if not _W_has_upper_triangular_structure(W, left_boundary=left, right_boundary=right):
                return False
        return True

    def _add_Ws_with_IdL_IdR(self, other: MPO) -> list[lasy.Tensor]:
        """Tensors for ``self + other``, assuming that both are in the standard form, see :meth:`__add__`.

        The grid is built from cells with unlabelled legs (see :func:`_grid_cells`), such that equal
        summand labels of `self` and `other` can not collide; only ``'IdL'`` and ``'IdR'`` are set
        as labels of the rows / columns of the result.
        """
        Ws = []
        for W1, W2 in zip(self._W, other._W):
            Id = _identity_cell(W1)
            ops = []  # per operand: cells and the indices of the IdL, IdR and other summands
            for W in (W1, W2):
                lab_L, lab_R = W.get_leg('wL').summand_labels, W.get_leg('wR').summand_labels
                ops.append(
                    dict(
                        cells=_grid_cells(W),
                        L=[
                            lab_L.index('IdL') if 'IdL' in lab_L else None,
                            lab_L.index('IdR') if 'IdR' in lab_L else None,
                        ],
                        R=[
                            lab_R.index('IdL') if 'IdL' in lab_R else None,
                            lab_R.index('IdR') if 'IdR' in lab_R else None,
                        ],
                        others_L=[i for i, l in enumerate(lab_L) if l not in ['IdL', 'IdR']],
                        others_R=[i for i, l in enumerate(lab_R) if l not in ['IdL', 'IdR']],
                    )
                )
            # rows / columns: ('IdL',), then ('o', operand, index) for the others, then ('IdR',)
            rows = [('IdL',)] + [('o', k, i) for k, op in enumerate(ops) for i in op['others_L']] + [('IdR',)]
            cols = [('IdL',)] + [('o', k, i) for k, op in enumerate(ops) for i in op['others_R']] + [('IdR',)]

            def cell(row, col):
                if row[0] == 'o' and col[0] == 'o':
                    if row[1] != col[1]:
                        return None
                    return ops[row[1]]['cells'][row[2]][col[2]]
                if row[0] == 'o':  # other row, Id column: only IdR is nonzero
                    return ops[row[1]]['cells'][row[2]][ops[row[1]]['R'][1]] if col[0] == 'IdR' else None
                if col[0] == 'o':  # Id row, other column
                    if row[0] != 'IdL':
                        return None
                    return ops[col[1]]['cells'][ops[col[1]]['L'][0]][col[2]]
                if row[0] == col[0]:
                    present = all(
                        op['L'][row[0] == 'IdR'] is not None and op['R'][row[0] == 'IdR'] is not None for op in ops
                    )
                    return Id if present else None
                if row[0] == 'IdL':  # IdL row, IdR column
                    summands = [
                        op['cells'][op['L'][0]][op['R'][1]]
                        for op in ops
                        if op['L'][0] is not None and op['R'][1] is not None
                    ]
                    return sum(summands[1:], summands[0]) if summands else None
                return None  # IdR row, IdL column

            full_grid = [[cell(r, c) for c in cols] for r in rows]
            # Rows / columns without any entry (no summands besides IdL, IdR or at a boundary) are dropped.
            keep_rows = [r for r, row in enumerate(full_grid) if any(c is not None for c in row)]
            keep_cols = [c for c in range(len(cols)) if any(row[c] is not None for row in full_grid)]
            grid = [[full_grid[r][c] for c in keep_cols] for r in keep_rows]
            row_labels = [rows[r][0] if rows[r][0] != 'o' else '' for r in keep_rows]  # '' = no label
            col_labels = [cols[c][0] if cols[c][0] != 'o' else '' for c in keep_cols]
            Ws.append(lasy.tensor_from_grid(grid, ['wL', 'wR'], stack_labels=(row_labels, col_labels)))
        return Ws

    def _add_Ws_block_diagonal(self, other: MPO) -> list[lasy.Tensor]:
        """Tensors for ``self + other`` with the generic block-diagonal structure, see :meth:`__add__`."""
        L = self.L
        Ws = []
        for i in range(L):
            cells1, cells2 = _grid_cells(self._W[i]), _grid_cells(other._W[i])
            if self.finite and i == 0:
                grid = [cells1[0] + cells2[0]]
                W = lasy.tensor_from_grid(grid, ['wL', 'wR'], stack_labels=(['IdL'], None))
            elif self.finite and i == L - 1:
                grid = [[row[0]] for row in cells1] + [[row[0]] for row in cells2]
                W = lasy.tensor_from_grid(grid, ['wL', 'wR'], stack_labels=(None, ['IdR']))
            else:
                grid = [row + [None] * len(cells2[0]) for row in cells1]
                grid += [[None] * len(cells1[0]) + row for row in cells2]
                W = lasy.tensor_from_grid(grid, ['wL', 'wR'])
            Ws.append(W)
        return Ws


def _grid_cells(W: lasy.Tensor) -> list[list[lasy.Tensor]]:
    """Split `W` along the virtual legs ``wL, wR`` into a grid of cells with unlabelled legs.

    Without the summand labels (which can be duplicate between different MPOs), the cells of
    different `W` can be stacked together again with :func:`lasyten.tensor_from_grid`.
    A leg without summand labels (not a direct sum) is considered a single summand.
    """
    num_rows = len(getattr(W.get_leg('wL'), 'summand_labels', [None]))
    num_cols = len(getattr(W.get_leg('wR'), 'summand_labels', [None]))
    if num_rows == 1 and num_cols == 1 and not hasattr(W.get_leg('wL'), 'summand_labels'):
        return [[W]]
    return [[lasy.tensor_grid_cell(W, r, c, 'wL', 'wR') for c in range(num_cols)] for r in range(num_rows)]


class MPOBuilder(MPSGeometry, metaclass=ABCMeta):  # Enforce same structure accross all MPOBuilders
    """Abstract class for generic MPO builders.

    Derived classes take a sequence of terms or couplings and return an MPO. For the implementation details see
    docstrings of `MPOGraph`, `MPOCompact` and `MPOCompactInfinite`.
    """

    @abstractmethod
    def __init__(
        self,
        sites: list[lasy.Site],
        bc: Literal['finite', 'infinite'] = 'finite',
        max_range: int | float | None = None,
        unit_cell_width: int | None = None,
    ):
        super().__init__(sites, bc, unit_cell_width=unit_cell_width)

    @classmethod
    @abstractmethod
    def from_terms(
        cls,
        terms: Sequence[Terms],
        model: CouplingModel,
        bc: Literal['finite', 'infinite'],
        unit_cell_width: int | None = None,
    ): ...  # loop term.add_to_constructor(self, model)

    @classmethod
    @abstractmethod
    def from_term_list(
        cls,
        term_list: TermList,
        sites: list[lasy.Site],
        bc: Literal['finite', 'infinite'],
        unit_cell_width: int | None = None,
    ): ...

    @abstractmethod
    def build_MPO(self, explicit_plus_hc: bool = False, **options) -> MPO: ...


class MPOGraph(MPOBuilder):  # NOTE: Changed inheritance
    """Representation of an MPO by a graph, based on a 'finite state machine'.

    This representation is used for building H_MPO from the interactions.
    The idea is to view the MPO as a kind of 'finite state machine'.
    The **states** or **keys** of this finite state machine live on the MPO bonds *between* the
    `Ws`. They correspond to single sectors in the :attr:`~lasyten.ElementarySpace.sector_decomposition`
    of the MPO virtual legs. The keys can be anything hash-able like a ``str``, ``int`` or a tuple of them.

    The **edges** of the graph are the elementary cells in the grid of the ``W`` tensors, i.e.
    they are 4-leg tensors where the virtual legs are single-sector.
    The cell ``lasyten.tensor_grid_cell(W, keyL, keyR, 'wL', 'wR')`` connects the state
    ``keyL`` on bond ``(i-1, i)`` with the state ``keyR`` on bond ``(i, i+1)``.
    TODO: the above is currently not correct; the keyL, keyR need to be mapped by ``str`` currently...

    The keys ``'IdR'`` (for 'identity left') and ``'IdR'`` (for 'identity right') are reserved to
    represent only ``'Id'`` (=identity) operators to the left and right of the bond, respectively.
    The graph is initialized to have an ``'IdL'`` state on all sites except a finite right boundary,
    and ``'IdR'`` state on all sites except a finite left boundary.

    This means the initial graph for finite systems has the structure::

        |           0               1             ...            L
        |
        |   IdL  ---Id-->  IdL  ---Id-->  IdL  ---Id-->  IdL
        |
        |                  IdR  ---Id-->  IdR  ---Id-->  IdR  ---Id-->  IdR

    And for infinite::

        |           0               1             ...            L
        |
        |   IdL  ---Id-->  IdL  ---Id-->  IdL  ---Id-->  IdL  ---Id-->  IdL
        |
        |   IdR  ---Id-->  IdR  ---Id-->  IdR  ---Id-->  IdR  ---Id-->  IdR

    Parameters
    ----------
    sites : list of :class:`~tenpy.models.lattice.Site`
        Local sites of the Hilbert space.
    bc : {'finite', 'infinite'}
        MPO boundary conditions.
    max_range : int | np.inf | None
        Maximum range of hopping/interactions (in unit of sites) of the MPO. ``None`` for unknown.
    unit_cell_width : int
        See :attr:`~tenpy.models.lattice.Lattice.num_unit_cell_width`.

    Attributes
    ----------
    max_range : int | np.inf | None
        Maximum range of hopping/interactions (in unit of sites) of the MPO. ``None`` for unknown.
        if built using :class:`from_terms`, this is updated with the range of these terms.
    states : list of dict of :class:`~lasyten.ElementarySpace`
        ``states[i]`` lives on the bond between sites ``(i-1, i)`` of the MPO.
        It is a dict with arbitrary hashable labels as keys, and the single-sector virtual leg
        as entries.
    graph : list of dict of dict of tuple
        For each site `i` a dictionary ``{keyL: {keyR: [(W_block, strength)]}}`` with
        ``keyL in states[i]`` and ``keyR in states[i+1]``.
        Here, ``W_block`` is a 4-leg tensor with legs ``wL, p, wR, p*`` normalized to
        ``lasy.norm(W_block) == 1``.

    """

    _valid_bc = ['finite', 'infinite']  # TODO:need to adapt
    _norm_tol = 1e-14

    def __init__(
        self,
        sites: list[lasy.Site],
        bc: Literal['finite', 'infinite'] = 'finite',
        max_range: int | float | None = None,
        unit_cell_width: int | None = None,
    ):
        super().__init__(sites=sites, bc=bc, unit_cell_width=unit_cell_width)
        self.max_range = max_range
        # build IdL / IdR states as needed
        w_triv = lasy.ElementarySpace.from_trivial_sector(symmetry=self.symmetry)
        states_bulk = dict(IdL=w_triv, IdR=w_triv)
        if self.finite:
            states_0 = dict(IdL=w_triv)
            states_L = dict(IdR=w_triv)
        else:
            states_0 = states_bulk.copy()
            states_L = states_bulk.copy()
        self.states: list[dict[Any, lasy.ElementarySpace]] = [
            states_0,
            *(states_bulk.copy() for _ in range(1, self.L)),
            states_L,
        ]
        self.graph: list[dict[str, dict[str, tuple[lasy.Tensor, float | complex]]]] = [{} for _ in range(self.L)]
        for i in range(self.L):
            # Note: over/under does not matter for trivial w leg
            if not self.finite or i < self.L - 1:
                self.add_identity(i, 'IdL', 'IdL', overbraid=True)
            if not self.finite or i > 0:
                self.add_identity(i, 'IdR', 'IdR', overbraid=True)
        self.test_sanity()

    @classmethod
    def from_terms(
        cls,
        terms: Sequence[Terms],
        model: CouplingModel,
        bc: Literal['finite', 'infinite'],
        unit_cell_width: int | None = None,
    ):
        """Initialize an :class:`MPOGraph` from OnsiteTerms and CouplingTerms.

        Parameters
        ----------
        terms : iterable of :class:`~tenpy.networks.terms.Terms`
            All the entries get added to the new :class:`MPOGraph`.
        model : :class:`~tenpy.models.model.CouplingModel`
            The model, used to e.g. translate coupling names in the `terms` to concrete tensors.
        bc : ``'finite' | 'infinite'``
            MPO boundary conditions.
        unit_cell_width : int
            See :attr:`~tenpy.models.lattice.Lattice.mps_unit_cell_width`.

        Returns
        -------
        graph : :class:`MPOGraph`
            Initialized with the given terms.

        See Also
        --------
        from_term_list :
            equivalent for representation by :class:`~tenpy.networks.terms.TermList`.

        """
        sites = model.lattice.mps_sites()
        graph = cls(sites, bc, 0, unit_cell_width=unit_cell_width)
        for term in terms:
            term.add_to_graph(graph, model)  # add_to_graph increases `max_range` as necessary
        if not any(graph.graph):
            # ensure an empty graph has at least one IdL -> IdR connection
            graph.add_identity(0, 'IdL', 'IdR', overbraid=True, strength=0)
        return graph

    @classmethod
    def from_term_list(
        cls,
        term_list: TermList,
        sites: list[lasy.Site],
        bc: Literal['finite', 'infinite'],
        unit_cell_width: int | None = None,
    ):
        """Initialize from a list of operator terms and prefactors.

        Parameters
        ----------
        term_list : :class:`~tenpy.networks.mps.TermList`
            Terms to be added to the MPOGraph.
        sites : list of :class:`lasyten.Site`
            Local sites of the Hilbert space.
        bc : ``'finite' | 'infinite'``
            MPO boundary conditions.
        unit_cell_width : int
            See :attr:`~tenpy.models.lattice.Lattice.mps_unit_cell_width`.

        Returns
        -------
        graph : :class:`MPOGraph`
            Initialized with the given terms.

        See Also
        --------
        from_terms : equivalent for other representation of terms.

        """
        ot_ct = term_list.to_OnsiteTerms_CouplingTerms(sites)
        return cls.from_terms(ot_ct, sites=sites, bc=bc, unit_cell_width=unit_cell_width)

    def test_sanity(self):
        """Sanity check, raises ValueErrors, if something is wrong.

        Checks
        - appropriate lengths
        - IdL and IdR states exist and have trivial sector
        - states have non-dual, single-sector legs with the correct symmetry
        - edges are compatible, i.e. the keys exist in states, the labels and legs are as expected
        - tensors are normalized
        - IdL->IdL and IdR->IdR edges exist and have the expected identity tensor
        - No other X->IdL or IdR->Y edges exist
        """
        super().test_sanity()
        assert len(self.graph) == self.L
        assert len(self.states) == self.L + 1
        infinite = not self.finite

        # check states
        for i, st in enumerate(self.states):
            if infinite or i < self.L - 1:
                assert st['IdL'].is_trivial
            if infinite or i > 0:
                assert st['IdR'].is_trivial
            for w in st.values():
                assert not w.is_dual
                assert w.total_multiplicity == 1
                assert w.symmetry == self.symmetry

        # check edges
        for i, site in enumerate(self.sites):
            stL, stR = self.states[i : i + 2]
            # check graph
            assert self.has_edge(i, 'IdL', 'IdL') or (self.finite and i == self.L - 1)
            assert self.has_edge(i, 'IdR', 'IdR') or (self.finite and i == 0)
            gr = self.graph[i]
            for keyL, gr_L in gr.items():
                assert keyL in stL
                for keyR, (op, strength) in gr_L.items():
                    assert keyR in stR

                    op.test_sanity()
                    assert op.codomain_labels == ['wL', 'p']
                    assert op.domain_labels == ['p*', 'wR']
                    assert op.get_leg_co_domain('p') == site.leg
                    assert op.get_leg_co_domain('p*') == site.leg
                    assert op.get_leg_co_domain('wL') == stL[keyL]
                    assert op.get_leg_co_domain('wR') == stR[keyR]
                    norm = lasy.norm(op) / lasy.sqrt(site.dim)
                    assert abs(1 - norm) < self._norm_tol

                    assert np.ndim(strength) == 0

                    if keyL == keyR == 'IdL' or keyL == keyR == 'IdR':
                        # over/under does not matter since virt leg is trivial
                        assert lasy.almost_equal(strength * op, site.identity_tensor(stL[keyL], overbraid=True))
                    if keyL != keyR == 'IdL':
                        raise ValueError('Only IdL may connect to IdL from the left')
                    if 'IdR' == keyL != keyR:
                        raise ValueError('IdR may only connect to IdR to the right')
        return

    def get_unused_key(self, prefix: str, sep: str = '_', n_min: int = 0, n_max: int = 1000):
        """Generate a key from a prefix and running counter that is not used in any :attr:`states`."""
        for n in range(n_min, n_max):
            key = prefix + sep + str(n)
            if all(key not in s for s in self.states):
                return key
        raise ValueError('All keys already taken')

    def add(
        self,
        i: int,
        keyL: Hashable,
        keyR: Hashable,
        op: lasy.Tensor,
        strength: float | complex = 1,
        exist_ok: bool = False,
    ):
        """Insert an edge into the graph, or add to an existing edge.

        Parameters
        ----------
        i : int
            Site index at which the edge of the graph is to be inserted.
        keyL : hashable
            The state at bond (i-1, i) to connect from. If it does not exist yet, it is added.
        keyR : hashable
            The state at bond (i, i+1) to connect to. If it does not exist yet, it is added.
        op : Tensor
            The 4-leg tensor for the edge, with labels ``wL, p; wR, p*``.
            Virtual legs must be single-sector.
        strength : float | complex
            Prefactor of the operator to be inserted.
        normalize: bool
            If `op` should be explicitly normalized, absorbing the factor into `strength`.
            If not, it is assumed to be normalized without checking.
        exist_ok: bool
            If ``False`` (default), an exisiting edge at that position causes a ``ValueError``.
            If ``True``, an existing edge is modified inplace, by adding the new opertor.

        """
        assert isinstance(op, lasy.Tensor)
        assert op.codomain_labels == ['wL', 'p']
        assert op.domain_labels == ['p*', 'wR']

        if self.finite and not (-self.L <= i < self.L):
            raise ValueError('Index out of range for finite system')
        i = i % self.L
        G = self.graph[i]

        # check if edge already exists ->
        G_L = G.setdefault(keyL, {})
        G_L_R = G_L.get(keyR, None)
        if G_L_R is not None:
            if not exist_ok:
                raise ValueError(f'Edge already exists: {keyL} -> {keyR} on site {i}')
            op_existing, strength_existing = G_L_R
            op = strength * op + strength_existing * op_existing
            strength = 1

        # normalize
        N = lasy.norm(op) / lasy.sqrt(op.get_leg('p').dim)
        op = op / N
        strength = strength * N

        # for the keys: add if new state, check compatible if old
        if keyL in self.states[i]:
            assert self.states[i][keyL] == op.get_leg_co_domain('wL')
        else:
            self.states[i][keyL] = op.get_leg_co_domain('wL')
        if keyR in self.states[i + 1]:
            assert self.states[i + 1][keyR] == op.get_leg_co_domain('wR')
        else:
            self.states[i + 1][keyR] = op.get_leg_co_domain('wR')

        G_L[keyR] = (op, strength)
        return

    def add_onsite(
        self,
        i: int,
        keyL: Hashable,
        keyR: Hashable,
        opname: str,
        strength: float | complex,
        overbraid: bool,
        exist_ok: bool = False,
    ):
        """Insert an edge with an onsite operator into the graph.

        Wrapper around :meth:`add` using the :meth:`lasyten.Site.get_onsite_W_block`.
        Requires that at least one of the states `keyL` or `keyR` already exists, to infer
        the virtual leg.

        The virtual leg passes over the onsite tensor if ``overbraid``.
        """
        i = i % self.L
        if not self.finite and i == 0 and keyL in self.states[self.L]:
            w = self.states[self.L][keyL]
            if keyL in self.states[i] and self.states[i][keyL] != w:
                raise ValueError('Incompatible virtual legs across the MPO unit-cell boundary')
            self.states[i][keyL] = w
        if not self.finite and i == self.L - 1 and keyR in self.states[0]:
            w = self.states[0][keyR]
            if keyR in self.states[self.L] and self.states[self.L][keyR] != w:
                raise ValueError('Incompatible virtual legs across the MPO unit-cell boundary')
            self.states[self.L][keyR] = w
        if keyL in self.states[i] and keyR in self.states[i + 1]:
            w = self.states[i][keyL]
            if not w == self.states[i + 1][keyR]:
                raise ValueError('Incompatible virtual legs')
        elif keyL in self.states[i]:
            w = self.states[i][keyL]
            self.states[i + 1][keyR] = w
        elif keyR in self.states[i + 1]:
            w = self.states[i + 1][keyR]
            self.states[i][keyL] = w
        else:
            raise ValueError('At least one of the states must exist, otherwise can not infer the virtual leg.')
        op = self.sites[i].get_onsite_W_block(opname, w, overbraid=overbraid)
        self.add(i, keyL, keyR, op, strength, exist_ok=exist_ok)

    def add_identity(self, i: int, keyL: Hashable, keyR: Hashable, overbraid: bool, exist_ok: bool = False, strength=1):
        """Insert an edge with the identity onsite operator crossing over/under the virtual leg."""
        self.add_onsite(i, keyL, keyR, opname='Id', strength=strength, overbraid=overbraid, exist_ok=exist_ok)

    def add_elementary_two_site_coupling(self, i: int, j: int, coupling: lasy.Coupling, strength, label: str):
        """Add an elementary two-site coupling on ordered sites ``i < j``.

        These properties are not checked!
        """
        if self.symmetry.has_symmetric_braid:
            overbraid = True  # it doesnt matter
        else:
            raise NotImplementedError  # TODO how do we specify??

        WL, WR = coupling.factorization
        self.add(i, 'IdL', label, WL)
        key = label
        for k in range(i + 1, j):
            if not self.finite and k % self.L == 0:
                next_key = f'{label}#{k // self.L}'
            else:
                next_key = key
            self.add_identity(k, key, next_key, overbraid=overbraid)
            key = next_key
        self.add(j, key, 'IdR', WR, strength)

    def add_elementary_multi_coupling(self, ijkl: Sequence[int], coupling: lasy.Coupling, strength, label: str):
        """Add an elementary multi-site coupling on ordered sites (``ijkl`` strictly ascending).

        These properties are not checked!
        """
        if self.symmetry.has_symmetric_braid:
            overbraid = True  # it doesnt matter
        else:
            raise NotImplementedError  # TODO how do we specify??

        # arbitrarily choose where to put the strength
        M = len(ijkl)
        factors = [1] * M
        factors[(M + 1) // 2] = strength

        self.add(ijkl[0], 'IdL', label, coupling.factorization[0], strength=factors[0])
        key = label
        for i, last_i, W, f in zip(ijkl[1:], ijkl, coupling.factorization[1:], factors[1:]):
            # identities
            for k in range(last_i + 1, i):
                if not self.finite and k % self.L == 0:
                    next_key = f'{label}#{k // self.L}'
                else:
                    next_key = key
                self.add_identity(k, key, next_key, overbraid=overbraid)
                key = next_key

            # factor
            if i == ijkl[-1]:
                next_key = 'IdR'
            elif not self.finite and i % self.L == 0:
                next_key = f'{label}#{i // self.L}'
            else:
                next_key = key
            self.add(i, key, next_key, W, strength=f)
            key = next_key

    def has_edge(self, i, keyL, keyR):
        """True if there is an edge from `keyL` on bond (i-1, i) to `keyR` on bond (i, i+1)."""
        return keyR in self.graph[i].get(keyL, [])

    def build_MPO(self, explicit_plus_hc: bool = False):
        """Build the MPO represented by the graph (`self`).

        Parameters
        ----------
        explicit_plus_hc : bool
            If ``True``, the resulting MPO will represent the operator given by this graph
            plus the hc of that via :attr:`MPO.explicit_plus_hc`.
            In either case the bare MPO tensors will represent the same operator as this graph,
            this parameter only controls the flag of the resulting MPO.

        Returns
        -------
        mpo : :class:`MPO`
            the MPO which self represents.

        """
        self.test_sanity()
        Ws = []
        ordered_keys = [sorted(st, key=_mpo_graph_state_order) for st in self.states]
        for i in range(self.L):
            G = self.graph[i]
            statesL, statesR = self.states[i : i + 2]
            labelsL, labelsR = ordered_keys[i : i + 2]
            grid = []
            for keyL in labelsL:
                G_L = G.get(keyL, {})
                row = []
                for keyR in labelsR:
                    op_str = G_L.get(keyR, None)
                    row.append(None if op_str is None else op_str[0] * op_str[1])
                grid.append(row)
            W = lasy.tensor_from_grid(
                grid,
                ['wL', 'wR'],
                stack_labels=([str(l) for l in labelsL], [str(l) for l in labelsR]),
                stack_summands=([statesL[k] for k in labelsL], [statesR[k] for k in labelsR]),
            )
            Ws.append(W)

        return MPO(
            self.sites,
            Ws,
            bc=self.bc,
            max_range=self.max_range,
            explicit_plus_hc=explicit_plus_hc,
            mps_unit_cell_width=self.unit_cell_width,
        )

    def __repr__(self):
        return f'<MPOGraph L={self.L:d}>'

    def __str__(self):
        """String showing the graph for debug output."""
        res = []
        for i in range(self.L):
            G = self.graph[i]
            strs = []
            for keyL in self.states[i]:
                s = [repr(keyL)]
                s.append('-' * len(s[-1]))
                D = G.get(keyL, {})
                for keyR in D:
                    s.append(repr(keyR) + ':')
                    op, strength = D[keyR]
                    s.append('  ' + f'{complex(strength):.2f}')
                strs.append('\n'.join(s))
            res.append(vert_join(strs, delim='|'))
            res.append('')
        # & states on last MPO bond
        res.append(vert_join([repr(keyR) for keyR in self.states[-1]], delim=' |'))
        return '\n'.join(res)


class PauliString(tuple):
    r"""Helper class for manipulating Pauli strings used in MPOCompact.

    NOTE: Expect changes
    """

    ID = 'Id'  # "Neutral" element of PauliString, i.e. p | (site, 'Id') == p
    __slots__ = ()

    # Helper Struct
    class Letter(NamedTuple):
        site: int
        opname: str

    def __new__(cls, letters=(), /):
        if type(letters) is cls:
            return letters
        letters = sorted((cls.Letter(*l) for l in letters if l[1] != cls.ID), key=lambda l: l.site)
        sites = [l.site for l in letters]
        if any(a == b for a, b in zip(sites, sites[1:])):
            raise ValueError(f'two letters act on the same site: {sites}')
        return super().__new__(cls, letters)

    def __getitem__(self, i):
        r = super().__getitem__(i)
        return type(self)(r) if isinstance(i, slice) else r

    def __or__(self, other: PauliString | tuple[int, str]) -> PauliString:
        if isinstance(other, PauliString):
            right = other
        elif isinstance(other, tuple):
            right = PauliString([other])
        else:
            raise ValueError(type(other))
        return type(self)(tuple(self) + tuple(right))

    def __eq__(self, other: PauliString) -> bool:
        return tuple.__eq__(self, other)

    __hash__ = tuple.__hash__  # defining __eq__ sets __hash__ to None unless it is restated

    @property
    def sites(self):
        return tuple(l.site for l in self)

    def irrep(self, trivial):
        return self[-1].b if self else trivial

    def to_str(self, L, cut=0, start=None, stop=None, width=1, spacing=1, filler='.', blank_outside=False):
        fill = {'.': '.', '1': '𝟙', 'cdot': '·'}.get(filler, filler)
        ops = {letter.site: letter.opname for letter in self}
        if start is None:
            start = min([0, cut] + [letter.site for letter in self])
        if stop is None:
            stop = max([L, cut] + [letter.site + 1 for letter in self])
        if self and (self[0].site < start or self[-1].site >= stop):
            raise ValueError(f'letters on sites {self.sites} lie outside range({start}, {stop})')
        cells = []
        for i in range(start, stop + 1):
            if i == cut:
                cells.append('┆')
            elif i in (0, L):
                cells.append('│')
            else:
                cells.append(' ')  # keeps the columns aligned where there is no marker
            if i < stop:
                outside = blank_outside and not 0 <= i < L  # finite chain: these sites don't exist
                cells.append(('' if outside else ops.get(i, fill)).center(width))
        return (' ' * spacing).join(cells)

    def __str__(self) -> str:
        return self.to_str(L=0)

    def __rshift__(self, k: int) -> PauliString:
        return type(self)((letter.site + k, letter.opname) for letter in self)

    def __lshift__(self, k: int) -> PauliString:
        return self >> -k

    def __mod__(self, L: int | None) -> PauliString:
        if L is None or not self:
            return self
        return self << (self[0].site // L) * L
        # Shift entire Pauli string, not each individual one. (0 % 2, 2 % 2) for example
        # shall not equal (0, 0), since (0, 2) are different sites!!

    def range(self):
        return self[-1].site - self[0].site


class PauliStringExpansion:
    def __init__(self, L: int, terms: dict[PauliString, Complex] = None):
        self.L = L
        self._data: dict[PauliString, complex] = {}  # Never use {} as default argument
        for s, strength in (terms or {}).items():
            self.add_term(s, strength)
        self._bipartitions: tuple[set[PauliString], set[PauliString]] = None

    def __iter__(self):
        return iter(self._data)

    def add_term(self, s: PauliString | Iterable[tuple[int, str]], strength: Complex) -> None:
        if strength == 0:
            raise ValueError('Avoid assigning zero values.')
        key = self._key(s)
        strength += self._data.get(key, 0)  # Adds on-top if term already exists
        self._data[key] = strength
        self._bipartitions = None  # Old bipartitions are incomplete, so reset!

    def strength(self, s: PauliString | Iterable[tuple[int, str]], default: Complex | None = None) -> Complex:
        return self._data.get(self._key(s), default)

    def __contains__(self, s: PauliString | Iterable[tuple[int, str]]):
        return self._key(s) in self._data

    def _calc_bipartitions(self):
        """Generates the left and right bipartition per cut.

        Assumes that in the finite case all Pauli strings are contained within the system size.

        Returns
        -------
        PL, PR : :class:`list[list[PauliString]]`, :class:`list[list[PauliString]]`
            Left and right Pauli string sets.

        """
        PL = [set() for _ in range(self.L + 1)]
        PR = [set() for _ in range(self.L + 1)]
        for s in self._data:
            for r in range(1, len(s)):  # cut between letter r-1 and letter r
                for n in range(s[r - 1].site + 1, s[r].site + 1):  # every bond inside that gap
                    b = n % self.L
                    PL[b].add(s[:r] << (n - b))
                    PR[b].add(s[r:] << (n - b))
        return [sorted(S) for S in PL], [sorted(S) for S in PR]

    def _key(self, s: PauliString | Iterable[tuple[int, str]]) -> PauliString:
        if not isinstance(s, PauliString):
            s = PauliString(s)
        return s % self.L

    def get_cut(self, bond: int, side: Literal['left', 'right']) -> list[PauliString]:
        """Left/right strings at cut n (any integer), placed at that cut."""
        if self._bipartitions is None:
            self._bipartitions = self._calc_bipartitions()
        per_bond = self._bipartitions[0] if side == 'left' else self._bipartitions[1]
        b = bond % self.L
        shift = bond - b
        return per_bond[b] if shift == 0 else [s >> shift for s in per_bond[b]]

    def __str__(self) -> str:
        return '{' + ',\n'.join(x.__str__() for x in self._data) + '}'

    def items(self):
        return self._data.items()


class MPOCompact(MPOBuilder):
    _valid_bc = ['finite', 'infinite']

    def __init__(
        self,
        sites: list[lasy.Site],
        bc: Literal['finite', 'infinite'] = 'finite',
        max_range: int | float = 0,
        unit_cell_width: int | None = None,
    ):
        if bc not in self._valid_bc:
            raise NotImplementedError(bc)

        super().__init__(sites=sites, bc=bc, unit_cell_width=unit_cell_width)
        self.max_range: int = max_range
        self._pauli_expansion: PauliStringExpansion = PauliStringExpansion(L=self.L)
        self._op_basis: dict[str, lasy.Tensor] = {}  # keys() contain the local operator basis

    @classmethod
    def from_terms(
        cls,
        terms: Sequence[Terms],
        model: CouplingModel,
        bc: Literal['finite', 'infinite'],
        unit_cell_width: int | None = None,
    ):
        sites = model.lattice.mps_sites()
        res = cls(sites, bc, 0, unit_cell_width=unit_cell_width)
        for term in terms:
            if term.is_empty:
                continue
            if isinstance(term, OnsiteTerms):
                for strength, (i,), opname in term:
                    res.add_onsite(opname, i, strength)
            elif isinstance(term, (CouplingTerms, MultiCouplingTerms)):
                for strength, sites, name in term:
                    res.add_multi_coupling(model.couplings[name], list(sites), strength)
            else:
                raise NotImplementedError(type(term))
        return res

    @classmethod
    def from_term_list(
        cls,
        term_list: TermList,
        sites: list[lasy.Site],
        bc: Literal['finite', 'infinite'],
        unit_cell_width: int | None = None,
    ):
        # TODO
        raise NotImplementedError()

    def add_onsite(
        self,
        opname: str,
        position: int,
        strength: int | float,
    ) -> None:
        pauli_string = PauliString([(position, opname)])
        self._pauli_expansion.add_term(pauli_string, strength)
        self._op_basis[opname] = self.sites[position].get_op(opname)
        self.max_range = max(0, self.max_range)

    def add_coupling(
        self,
        coupling: lasy.Coupling,
        positions: Sequence[int],
        strength: float | complex = 1.0,
    ) -> None:
        op_left, op_right = coupling.factorization
        pos_left, pos_right = positions
        assert pos_right > pos_left
        opname_left = coupling.name + 'L'
        opname_right = coupling.name + 'R'
        self._op_basis[opname_left] = op_left  # Overwrites old entry!
        self._op_basis[opname_right] = op_right
        pauli_string = PauliString([(pos_left, opname_left), (pos_right, opname_right)])
        self._pauli_expansion.add_term(pauli_string, strength)
        self.max_range = max(pos_right - pos_left, self.max_range)

    def add_multi_coupling(
        self,
        coupling: lasy.Coupling,
        positions: Sequence[int],
        strength: float | complex = 1.0,
    ) -> None:
        pauli_string = PauliString()
        # coupling_degree = int(len(coupling.factorization))
        for i, (pos, op) in enumerate(zip(positions, coupling.factorization)):
            opname = coupling.name + str(i)  # Might be overkill: + '/' + str(coupling_degree)
            self._op_basis[opname] = op
            pauli_string = pauli_string | (pos, opname)
        self._pauli_expansion.add_term(pauli_string, strength)
        self.max_range = max(pauli_string[-1].site - pauli_string[0].site, self.max_range)

    def build_MPO(self, explicit_plus_hc: bool = False, svd_min: float = 1e-12, understood_range_cutoff=False) -> MPO:
        Ws = [
            self._sparse_MPO(n, self._pauli_expansion.get_cut(n, 'left'), self._pauli_expansion.get_cut(n + 1, 'left'))
            for n in range(self.L)
        ]

        T = [None] * self.L
        T_inv = [None] * self.L
        SVs = [None] * self.L
        for b in range(self.L):  # finite: bond 0 is empty and skipped
            H = self._calc_H(self._pauli_expansion.get_cut(b, 'left'), self._pauli_expansion.get_cut(b, 'right'))
            if H is None:
                continue
            U, S, V, err, _ = lasy.truncated_svd(H, new_labels=['wR', 'wL'], svd_min=svd_min)
            self.check_cutoff(H, S, understood_range_cutoff)
            SVs[b] = S
            T[b] = lasy.compose(U, S)
            T_inv[b] = lasy.compose(1 / S, U.hc, relabel2={'wL*': 'wR'})

        W_canonical = []
        for n, W in enumerate(Ws):
            if T_inv[n] is not None:
                W = lasy.planar_contraction(self._embed(W.get_leg_co_domain('wL'), T_inv[n]), W, 'wR', 'wL')
            right = (n + 1) % self.L  # finite: last site -> bond 0 -> nothing to do
            if T[right] is not None:
                W = lasy.planar_contraction(W, self._embed(W.get_leg_co_domain('wR'), T[right]), 'wR', 'wL')
            W_canonical.append(W)

        # max_range = max((s[-1].site - s[0].site for s in self._pauli_expansion), default=0)
        return MPO(
            sites=self.sites,
            Ws=W_canonical,
            bc=self.bc,
            max_range=self.max_range,
            explicit_plus_hc=explicit_plus_hc,
            mps_unit_cell_width=self.unit_cell_width,
        )

    def check_cutoff(self, H, S, understood_range_cutoff=False):
        r"""Warn if the SVD at a bond truncated nothing.

        Ensures the user understands how MPOCompact "learns" the tail of the interaction.

        TODO: Can perhaps be done in a more reliable way, i.e. have the function
        distinguish between nearest neighbour, next-nearest, etc. models.
        """
        if understood_range_cutoff:
            return
        chi = S.leg.dim
        if chi > 1 and chi == min(leg.dim for leg in H.legs):
            warnings.warn(
                'Avoid sharp cutoffs in long-ranged interactions. For MPOCompact '
                'to properly extrapolate the form of the interaction, the tail of '
                'the interaction must be sufficiently long. In general, keep the '
                'tail of the interaction below the SVD cutoff, i.e. '
                "'V(max_range) < svd_cutoff', unless the interaction is short-ranged. "
                "In this case, set 'understood_range_cutoff = True'. For a "
                'detailed explanation check out the jupyter notebook file [...].'
            )
        return

    def _sparse_MPO(self, n, PLl, PLr):

        A = self._calc_A(n, PLl, PLr)
        b = self._calc_b(n, PLl)
        c = self._calc_c(n, PLr)
        d = self._calc_d(n)

        triv = lasy.ElementarySpace.from_trivial_sector(symmetry=self.symmetry)
        IdL = self.sites[n].get_onsite_W_block('Id', triv.direct_sum(summand_labels=['IdL']), overbraid=True)
        IdR = self.sites[n].get_onsite_W_block('Id', triv.direct_sum(summand_labels=['IdR']), overbraid=True)

        grid = [[IdL, c, d], [None, A, b], [None, None, IdR]]

        row_summands = [IdL.get_leg_co_domain('wL'), self._strings_to_SumSpace(PLl), IdR.get_leg_co_domain('wL')]
        col_summands = [IdL.get_leg_co_domain('wR'), self._strings_to_SumSpace(PLr), IdR.get_leg_co_domain('wR')]

        rows = [0] if self.bc == 'finite' and n == 0 else [0, 1, 2]
        cols = [2] if self.bc == 'finite' and n == self.L - 1 else [0, 1, 2]

        if not any(isinstance(x, lasy.Tensor) for y in grid for x in y):
            return None

        return lasy.tensor_from_grid(
            grid=[[grid[r][k] for k in cols] for r in rows],
            labels=['wL', 'p', 'wR', 'p*'],
            row_summands=[row_summands[r] for r in rows],
            col_summands=[col_summands[k] for k in cols],
        )

    def _calc_A(self, n, PLl, PLr):
        p_dim, q_dim = len(PLl), len(PLr)
        row_spaces = list(self._strings_to_SumSpace(PLl).spaces) if PLl else []
        col_spaces = list(self._strings_to_SumSpace(PLr).spaces) if PLr else []
        A = [[None] * q_dim for _ in range(p_dim)]
        for i, p in enumerate(PLl):
            for j, q in enumerate(PLr):
                if p == q:  # string continues through site n: identity
                    A[i][j] = self.sites[n].get_onsite_W_block('Id', row_spaces[i], overbraid=True)
                else:
                    for mu, op in self._op_basis.items():
                        if p | (n, mu) == q:
                            A[i][j] = op
        if not any(isinstance(x, lasy.Tensor) for y in A for x in y):
            return None
        return lasy.tensor_from_grid(
            grid=A,
            labels=['wL', 'p', 'wR', 'p*'],
            row_summands=row_spaces,
            col_summands=col_spaces,
        )

    def _calc_b(self, n, PLl):
        p_dim = len(PLl)
        b = [None] * p_dim
        for i, p in enumerate(PLl):
            for mu, op in self._op_basis.items():
                V = self._pauli_expansion.strength(p | (n, mu), None)
                if V is not None:
                    b[i] = self._pauli_expansion.strength(p | (n, mu)) * op
        if not any(isinstance(x, lasy.Tensor) for x in b):
            return None

        row_spaces = list(self._strings_to_SumSpace(PLl).spaces)
        col_space = next(x for x in b if x is not None).get_leg_co_domain('wR')

        return lasy.tensor_from_grid(
            grid=[[x] for x in b],
            labels=['wL', 'p', 'wR', 'p*'],
            row_summands=row_spaces,
            col_summands=[col_space],
        )

    def _calc_c(self, n, PLr):
        q_dim = len(PLr)
        c = [None] * q_dim
        for i, q in enumerate(PLr):
            for mu, op in self._op_basis.items():
                if q == PauliString([(n, mu)]):
                    c[i] = op
        if not any(isinstance(x, lasy.Tensor) for x in c):
            return None

        row_space = next(x for x in c if x is not None).get_leg_co_domain('wL')
        col_spaces = list(self._strings_to_SumSpace(PLr).spaces)  # one summand per column

        return lasy.tensor_from_grid(
            grid=[c],
            labels=['wL', 'p', 'wR', 'p*'],
            row_summands=[row_space],
            col_summands=col_spaces,
        )

    def _calc_d(self, n):
        triv = lasy.ElementarySpace.from_trivial_sector(symmetry=self.symmetry)
        w = triv.direct_sum(summand_labels=['IdL'])
        d = None
        for mu in self._op_basis.keys():
            V = self._pauli_expansion.strength(PauliString([(n, mu)]))
            if V is None:
                continue
            op = V * self.sites[n].get_onsite_W_block(mu, w, overbraid=True)
            d = op if d is None else d + op
        return d

    def _calc_H(self, PL, PR):
        p_dim, q_dim = len(PL), len(PR)
        row_spaces = list(self._strings_to_SumSpace(PL).spaces) if PL else []
        col_spaces = list(self._strings_to_SumSpace(PR, 'wL').spaces) if PR else []
        H = [[None] * q_dim for _ in range(p_dim)]
        for i, p in enumerate(PL):
            for j, q in enumerate(PR):
                V = self._pauli_expansion.strength(p | q)
                if V is not None:
                    H[i][j] = V * lasy.SymmetricTensor.from_eye([row_spaces[i]], labels=['wL', 'wR'])
                    # NOTE: Not just a scalar, since factorisation of S.S can have a 3-dimensional bond.
        if not any(x is not None for y in H for x in y):
            return None
        return lasy.tensor_from_grid(
            grid=H,
            labels=['wL', 'wR'],
            row_summands=row_spaces,
            col_summands=col_spaces,
        )

    def _strings_to_SumSpace(self, strings: Sequence[PauliString], leg: Literal['wL', 'wR'] = 'wR'):
        if not strings:
            return lasy.ElementarySpace.from_defining_sectors(
                self.symmetry, np.zeros((0, len(self.symmetry.trivial_sector)), dtype=int)
            )
        spaces = []
        for s in strings:  # one space per Pauli string
            if leg == 'wR':  # cut is right of the string: bond = wR of its last letter
                op = self._op_basis[s[-1].opname]
                spaces.append(op.get_leg_co_domain('wR').as_ElementarySpace())
            else:  # cut is left of the string: bond = wL of its first letter
                op = self._op_basis[s[0].opname]
                spaces.append(op.get_leg_co_domain('wL').as_ElementarySpace())
        return lasy.DirectSumSpace.from_spaces(spaces)

    def _embed(self, bond_leg, X):
        """Embeds a tensor X into

        >>> grid = [
        ...     [ IdL , None, None ],
        ...     [ None, X   , None ],
        ...     [ None, None, IdR  ]
        >>> ]

        """
        triv = lasy.ElementarySpace.from_trivial_sector(symmetry=self.symmetry)
        IdL_sp = triv.direct_sum(summand_labels=['IdL'])
        IdR_sp = triv.direct_sum(summand_labels=['IdR'])
        IdL = lasy.SymmetricTensor.from_eye([IdL_sp], labels=['wL', 'wR'], dtype=X.dtype)
        IdR = lasy.SymmetricTensor.from_eye([IdR_sp], labels=['wL', 'wR'], dtype=X.dtype)
        return lasy.tensor_from_grid(
            grid=[[IdL, None, None], [None, X, None], [None, None, IdR]],
            labels=['wL', 'wR'],
            row_summands=[IdL_sp, X.get_leg_co_domain('wL'), IdR_sp],
            col_summands=[IdL_sp, X.get_leg_co_domain('wR'), IdR_sp],
        )

    def print_pauli_strings(self):
        print(self._pauli_expansion.__str__())

    def print_bipartitions(self, filler='.'):
        def cells(s, start, stop, bound):
            ops = {letter.site: letter.opname for letter in s}
            out = '│' if start == bound else ''
            for i in range(start, stop):
                if i > start:
                    out += '│' if i == bound else ' '  # the marker takes the place of the space
                out += ops.get(i, filler)
            if stop == bound and stop > start:
                out += '│'
            return out

        for b in range(self.L):
            PL, PR = self._pauli_expansion.get_cut(b, 'left'), self._pauli_expansion.get_cut(b, 'right')
            cut = '│' if b in (0, self.L) else '┆'  # bound over cut
            if PL:
                lo = min(0, *(s[0].site for s in PL))
                rows = [cells(s, lo, b, bound=0 if b > 0 else None) for s in PL]
                w = max(len(r) for r in rows)
                print(f'PL[{b}:{b + 1}]')
                for r in rows:
                    print(f'{r:>{w}}{cut}')
            if PR:
                hi = max(self.L, *(s[-1].site + 1 for s in PR))
                print(f'PR[{b}:{b + 1}]')
                for s in PR:
                    print(cut + cells(s, b, hi, bound=self.L if b < self.L else None))


class MPOEnvironment(BaseEnvironment):
    """Stores partial contractions of :math:`<bra|H|ket>` for an MPO `H`.

    The network for a contraction :math:`<bra|H|ket>` of an MPO `H` between two MPS looks like::

        |   ┏━━━━━━━━┓    ┏━━━━━━━┓    ┏━━━━━━━┓    ┏━━━━━━━┓             ┏━━━━━━━━┓
        |   ┃        ┠────┨ M[0]  ┠────┨ M[1]  ┠────┨ M[2]  ┠──── ... ────┨        ┃
        |   ┃        ┃    ┗━━━┯━━━┛    ┗━━━┯━━━┛    ┗━━━┯━━━┛             ┃        ┃
        |   ┃        ┃        │            │            │                 ┃        ┃
        |   ┃        ┃    ┏━━━┷━━━┓    ┏━━━┷━━━┓    ┏━━━┷━━━┓             ┃        ┃
        |   ┃ LP[0]  ┠────┨ W[0]  ┠────┨ W[1]  ┠────┨ W[2]  ┠──── ... ────┨ RP[-1] ┃
        |   ┃        ┃    ┗━━━┯━━━┛    ┗━━━┯━━━┛    ┗━━━┯━━━┛             ┃        ┃
        |   ┃        ┃        │            │            │                 ┃        ┃
        |   ┃        ┃    ┏━━━┷━━━┓    ┏━━━┷━━━┓    ┏━━━┷━━━┓             ┃        ┃
        |   ┃        ┠────┨ N[0]* ┠────┨ N[1]* ┠────┨ N[2]* ┠──── ... ────┨        ┃
        |   ┗━━━━━━━━┛    ┗━━━━━━━┛    ┗━━━━━━━┛    ┗━━━━━━━┛             ┗━━━━━━━━┛

    We use the following label convention::

        |   ┏━━━━━━━━┓                  ┏━━━━━━━━┓
        |   ┃        ┠──── vR    vL ────┨        ┃
        |   ┃        ┃                  ┃        ┃
        |   ┃  LP    ┠──── wR    wL ────┨   RP   ┃
        |   ┃        ┃                  ┃        ┃
        |   ┃        ┠──── vR*  vL* ────┨        ┃
        |   ┗━━━━━━━━┛                  ┗━━━━━━━━┛

    See :class:`BaseEnvironment` for further details.

    Parameters
    ----------
    bra : :class:`~tenpy.networks.mps.MPS`
        The MPS to project on. Should be given in usual 'ket' form,
        we explicitly conjugate the MPS tensors using e.g. `bra.get_B(...).hc` in the diagrams.
    H : :class:`~tenpy.networks.mpo.MPO`
        The MPO sandwiched between `bra` and `ket`.
        Should have 'IdL' and 'IdR' set on the first and last bond.
    ket : :class:`~tenpy.networks.mpo.MPS`
        The MPS on which `H` acts. May be identical with `bra`.
    **init_env_data :
        Further keyword arguments with initialization data, as returned by
        :meth:`get_initialization_data`.
        See :meth:`init_first_LP_last_RP` for details on these parameters.

    Attributes
    ----------
    H : :class:`~tenpy.networks.mpo.MPO`
        The MPO sandwiched between `bra` and `ket`.

    """

    # Order chosen on purpose; optimal for chi >> w, d.
    LP_contraction = lasy.PlanarDiagram(
        tensors='LP[vR*, wR, vR], Bk[vL, p, vR], W[wL, p, wR, p*], Bb[vR*, p*, vL*]',
        definition=(
            'LP:vR* @ Bb:vL*, LP:wR @ W:wL, LP:vR @ Bk:vL, '
            'Bk:p @ W:p*, Bk:vR -> vR, '
            'W:p @ Bb:p*, W:wR -> wR, '
            'Bb:vR* -> vR*'
        ),
        dims=dict(chi=['vR', 'vR*', 'vL', 'vL*'], w=['wL', 'wR'], d=['p', 'p*']),
        order='LP @ Bb, LP @ W, LP @ Bk',
    )
    # Order chosen on purpose; optimal for chi >> w, d.
    RP_contraction = lasy.PlanarDiagram(
        tensors='RP[wL, vL*, vL], Bk[vL, p, vR], W[wL, p, wR, p*], Bb[vR*, p*, vL*]',
        definition=(
            'RP:wL @ W:wR, RP:vL* @ Bb:vR*, RP:vL @ Bk:vR, '
            'Bk:vL -> vL, Bk:p @ W:p*, '
            'W:wL -> wL, W:p @ Bb:p*, '
            'Bb:vL* -> vL*'
        ),
        dims=dict(chi=['vR', 'vR*', 'vL', 'vL*'], w=['wL', 'wR'], d=['p', 'p*']),
        order='RP @ Bk, RP @ W, RP @ Bb',
    )

    def __init__(self, bra: MPS, H: MPO, ket: MPS, cache=None, **init_env_data):
        self.H = H
        super().__init__(bra, ket, cache, **init_env_data)
        self.dtype = lasy.Dtype.common(bra.dtype, ket.dtype, H.dtype)

    def init_first_LP_last_RP(
        self,
        init_LP: lasy.Tensor | None = None,
        init_RP: lasy.Tensor | None = None,
        age_LP: int = 0,
        age_RP: int = 0,
        start_env_sites: int = None,
        force_init_method: Literal['iter', 'TM', None] = 'iter',
        gmres_options: dict[str, Any] | None = None,
    ):
        """(Re)initialize first LP and last RP from the given data.

        If `init_LP` and `init_RP` are not given, we try to find sensible initial values.
        Dummy environments can by built with :meth:`init_LP` and :meth:`init_RP`, especially
        for **finite** MPS.

        For **infinite** MPS, we try to converge the environments with one of three methods:

        - If `start_env_sites` is given as an integer, contract that many sites into the
          environment from the given `init_LP` and `init_RP` or new trivial environments built
          with :meth:`init_LP` / :meth:`init_RP`.
        - If `start_env_sites` is None, and :attr:`bra` is :attr:`ket`,
          get `init_LP` and `init_RP` using one of two methods:

            'iter': :meth:`MPOEnvironmentBuilder.init_LP_RP_iterative`
                - Recommended for general use
            'TM': :meth:`MPOTransferMatrix.find_init_LP_RP`
                - In case 'iter' cannot be applied
                - Faster for small bond dimension (chi < 150)

        Parameters
        ----------
        init_LP, init_RP: ``None`` | :class:`~tenpy.linalg.np_conserved.Array`
            Initial very left part ``LP`` and very right part ``RP``.
            If ``None``, try to build (and converge) them as described above.
        age_LP, age_RP : int
            The number of physical sites involved into the contraction of `init_LP` and `init_RP`.
        start_env_sites : int | None
            Number of sites over which to converge the environment for infinite systems.
            See above.
        force_init_method : {None, 'iter', 'TM'}
            Force method 'TM' or 'iter' as described above for **infinite** MPS.
        gmres_options : dict
            Further optional parameters for :class:`lasyten.tensors.krylov_based.GMRES`.
            Only relevant for **infinite** MPS if method 'iter' is used to get `init_LP`/`init_RP`.

        """
        do_iDMRG_style_init = (
            not self.finite
            and (init_LP is None or init_RP is None)
            and start_env_sites is None
            and self.bra is self.ket
        )

        if do_iDMRG_style_init:
            norm_err = np.linalg.norm(self.ket.norm_test())
            if norm_err > 1.0e-10:
                warnings.warn(
                    'call psi.canonical_form() to regenerate MPO environments from psi'
                    f' with current norm error {norm_err:.2e}'
                )
                self.ket.canonical_form()

            # select method for initialization
            if not self.symmetry.trivial_shift:
                if force_init_method is None:
                    force_init_method = 'TM'
                if force_init_method == 'iter':
                    msg = (
                        'force_init_method="iter" is not yet supported with shift symmetry. '
                        'use force_init_method="TM" in the meantime.'
                    )
                    warnings.warn(msg, stacklevel=4)
                    force_init_method = 'TM'
            if force_init_method is None:
                if (max(self.ket.chi) <= 150) or (not _mpo_check_for_iter_LP_RP_infinite(self.H)):
                    force_init_method = 'TM'
                else:
                    force_init_method = 'iter'

            # call that method
            if force_init_method == 'iter':
                _env_init = MPOEnvironmentBuilder(self.H, self.ket)
                env_data, _ = _env_init.init_LP_RP_iterative('both', gmres_options=gmres_options)
            elif force_init_method == 'TM':
                env_data = MPOTransferMatrix.find_init_LP_RP(self.H, self.ket, 0, self.L - 1)
            else:
                raise ValueError(f'Invalid {force_init_method=}')

            init_LP = env_data['init_LP']
            init_RP = env_data['init_RP']
            start_env_sites = 0
        if start_env_sites is None:
            start_env_sites = 0 if self.finite else self.L
        if self.finite and start_env_sites != 0:
            warnings.warn('setting `start_env_sites` to 0 for finite MPS')
            start_env_sites = 0
        init_LP, init_RP = self._check_compatible_legs(init_LP, init_RP, start_env_sites)
        if self.ket.bc == 'segment' and (init_LP is None or init_RP is None):
            raise ValueError('Environments with segment b.c. need explicit environments!')
        super().init_first_LP_last_RP(init_LP, init_RP, age_LP, age_RP, start_env_sites)

    def _check_compatible_legs(self, init_LP, init_RP, start_env_sites):
        if init_LP is not None:
            try:
                i = -start_env_sites
                assert init_LP.get_leg('wR') == self.H.get_W(i).get_leg('wL').dual
            except AssertionError:
                warnings.warn('dropping `init_LP` with incompatible MPO legs')
                init_LP = None
        if init_RP is not None:
            try:
                j = self.L - 1 + start_env_sites
                assert init_LP.get_leg('wL') == self.H.get_W(j).get_leg('wR').dual
            except AssertionError:
                warnings.warn('dropping `init_RP` with incompatible MPO legs')
                init_RP = None
        return super()._check_compatible_legs(init_LP, init_RP, start_env_sites)

    def test_sanity(self):
        """Sanity check, raises ValueErrors, if something is wrong."""
        super().test_sanity()
        assert self.bra.finite == self.ket.finite == self.H.finite == self.finite
        # check that the physical legs are contractable
        for b_s, H_s, k_s in zip(self.bra.sites, self.H.sites, self.ket.sites):
            if H_s.leg != k_s.leg:
                raise ValueError('Sites have incompatible physical legs')
            if b_s.leg != k_s.leg:
                raise ValueError('Sites have incompatible physical legs')
        assert any(key in self.cache for key in self._LP_keys)
        assert any(key in self.cache for key in self._RP_keys)

    def init_LP(self, i: int, start_env_sites: int = 0) -> lasy.Tensor:
        r"""Build an initial left part ``LP``.

        For `start_env_sites` > 0, assume that `bra` is the same as `ket`
        and in canonical form, and that H is a Hamiltonian with the following block-form
        (up to a permutation of MPO indices; this is the case for any model defined in TeNPy),

        .. math ::

            W = \begin{pmatrix} 1 & C & D  \\
                                0 & A & B  \\
                                0 & 0 & 1  \end{pmatrix}

        Given that, we can converge the environment even in the thermodynamic limit:
        ``LP[IdR, :, :]`` contains the extensive energy contribution for the left part of
        the Hamiltonian, which we can ignore (since we only look at relative energies)
        ``LP[IdL, :, :] = eye(:, :)`` is just the MPS environment.

        For the remaining part we need to converge $C + CA + CAA + CAAA + ... $ sandwiched
        between the MPS. If H has finite range, `A` is nil-potent, and it is sufficient
        to contract the environment a few times from the left.

        For infinite/long range interactions it just limits the number of iterations.
        In this case, the exact environment can still be obtained  by solving the
        geometric series.

        .. note ::

            For `start_env_sites` > 0, this function provides a fast approximation of
            the environment. In general, we recommend using
            :meth:`MPOEnvironmentBuilder.init_LP_RP_iterative` which solves the geometric
            series exactly.



        Parameters
        ----------
        i : int
            Build ``LP`` left of site `i`.
        start_env_sites : int
            How many sites to contract to converge the `init_LP`; the initial `age_LP`.

        Returns
        -------
        init_LP : :class:`~lasyten.Tensor`
            Environment left of site `i` with labels ``'vR*', 'wR', 'vR'``.

        """
        i0 = i - start_env_sites
        init_LP = super().init_LP(i0, 0)
        assert init_LP.labels == ['vR*', 'vR']
        mpo_wL = self.H.get_W(i0).get_leg('wL')
        assert isinstance(mpo_wL, lasy.DirectSumSpace)
        init_LP = lasy.add_trivial_leg(init_LP, 1, label='wR', is_dual=not mpo_wL.is_dual)
        mask = mpo_wL.projection_onto_summand(
            'IdL',
            backend=init_LP.backend,
            labels=['wL', 'wR'],
            device=init_LP.device,
        )
        init_LP = lasy.planar_contract_mask(init_LP, mask, 'wR', 'wL')
        # TODO do we care about the leg arrangement or not?
        for j in range(i0, i):
            init_LP = self._contract_LP(j, init_LP)
        return init_LP

    def init_RP(self, i, start_env_sites=0) -> lasy.Tensor:
        """Build initial right part ``RP`` for an MPS/MPOEnvironment.

        Parameters
        ----------
        i : int
            Build ``RP`` right of site `i`.
        start_env_sites : int
            How many sites to contract to converge the `init_RP`; the initial `age_RP`.

        Returns
        -------
        init_RP : :class:`~lasyten.Tensor`
            Environment right of site `i` with labels ``'wL', 'vL*', 'vL'``.

        """
        i0 = i + start_env_sites
        init_RP = super().init_RP(i0, 0)
        assert init_RP.labels == ['vL*', 'vL']
        mpo_wR = self.H.get_W(i0).get_leg('wR')
        assert isinstance(mpo_wR, lasy.DirectSumSpace)
        init_RP = lasy.add_trivial_leg(init_RP, 0, label='wL', is_dual=not mpo_wR.is_dual)
        mask = mpo_wR.projection_onto_summand(
            'IdR', backend=init_RP.backend, labels=['wR', 'wL'], device=init_RP.device
        )
        init_RP = lasy.planar_contract_mask(init_RP, mask, 'wL', 'wR')
        for j in range(i0, i, -1):
            init_RP = self._contract_RP(j, init_RP)
        return init_RP

    def get_LP(self, i: int, store: bool = True) -> lasy.Tensor:
        """Calculate LP at given site from nearest available one (including `i`).

        The returned ``LP_i`` corresponds to the following contraction,
        where the M's and the N's are in the 'A' form::

            |   ┏━━━━━━━━┓    ┏━━━━━━━┓             ┏━━━━━━━━━┓
            |   ┃        ┠────┨ M[0]  ┠──── ... ────┨ M[i-1]  ┠──── 'vR'
            |   ┃        ┃    ┗━━━┯━━━┛             ┗━━━━┯━━━━┛
            |   ┃        ┃        │                      │
            |   ┃        ┃    ┏━━━┷━━━┓             ┏━━━━┷━━━━┓
            |   ┃ LP[0]  ┠────┨ W[0]  ┠──── ... ────┨ W[i-1]  ┠──── 'wR'
            |   ┃        ┃    ┗━━━┯━━━┛             ┗━━━━┯━━━━┛
            |   ┃        ┃        │                      │
            |   ┃        ┃    ┏━━━┷━━━┓             ┏━━━━┷━━━━┓
            |   ┃        ┠────┨ N[0]* ┠──── ... ────┨ N[i-1]* ┠──── 'vR*'
            |   ┗━━━━━━━━┛    ┗━━━━━━━┛             ┗━━━━━━━━━┛


        Parameters
        ----------
        i : int
            The returned `LP` will contain the contraction *strictly* left of site `i`.
        store : bool
            Whether to store the calculated `LP` in `self` (``True``) or discard them (``False``).

        Returns
        -------
        LP_i : :class:`~lasyten.Tensor`
            Contraction of everything left of site `i`,
            with labels ``'vR*', 'wR', 'vR'`` for `bra`, `H`, `ket`.

        """
        # Implementation actually same as BaseEnvironment (since that uses _contract_LP for contraction)
        # this just exists to update the docstring
        return super().get_LP(i, store)

    def get_RP(self, i: int, store: bool = True) -> lasy.Tensor:
        """Calculate RP at given site from nearest available one (including `i`).

        The returned ``RP_i`` corresponds to the following contraction,
        where the M's and the N's are in the 'B' form::

            |             ┏━━━━━━━━━┓             ┏━━━━━━━━━┓    ┏━━━━━━━━┓
            |    'vL' ────┨ M[i+1]  ┠──── ... ────┨ M[L-1]  ┠────┨        ┃
            |             ┗━━━━┯━━━━┛             ┗━━━━┯━━━━┛    ┃        ┃
            |                  │                       │         ┃        ┃
            |             ┏━━━━┷━━━━┓             ┏━━━━┷━━━━┓    ┃        ┃
            |    'wL' ────┨ W[i+1]  ┠──── ... ────┨ W[L-1]  ┠────┨ RP[-1] ┃
            |             ┗━━━━┯━━━━┛             ┗━━━━┯━━━━┛    ┃        ┃
            |                  │                       │         ┃        ┃
            |             ┏━━━━┷━━━━┓             ┏━━━━┷━━━━┓    ┃        ┃
            |   'vL*' ────┨ N[i+1]* ┠──── ... ────┨ N[L-1]* ┠────┨        ┃
            |             ┗━━━━━━━━━┛             ┗━━━━━━━━━┛    ┗━━━━━━━━┛

        Parameters
        ----------
        i : int
            The returned `RP` will contain the contraction *strictly* right of site `i`.
        store : bool
            Whether to store the calculated `RP` in `self` (``True``) or discard them (``False``).

        Returns
        -------
        RP_i : :class:`~lasyten.Tensor`
            Contraction of everything right of site `i`,
            with labels ``'vL*', 'wL', 'vL'`` for `bra`, `H`, `ket`.

        """
        # Implementation actually same as BaseEnvironment (since that uses _contract_RP for contraction)
        # this just exists to update the docstring
        return super().get_RP(i, store)

    def full_contraction(self, i0: int) -> complex:
        """Calculate the energy by a full contraction of the network.

        The full contraction of the environments gives the value
        ``<bra|H|ket> `` ignoring the :attr:`~tenpy.networks.mps.MPS.norm` of the `bra` and `ket`,
        i.e. the total energy (even if bra and ket are not normalized).
        For this purpose, this function contracts ``get_LP(i0+1, store=False)`` and
        ``get_RP(i0, store=False)`` with appropriate singular values in between.

        Parameters
        ----------
        i0 : int
            Site index.

        """
        # same as MPSEnvironment.full_contraction, but also contract 'wL' with 'wR'
        LP, RP = self._full_contraction_LP_RP(i0)
        res = lasy.planar_contraction(LP, RP, ['vR*', 'wR', 'vR'], ['vL*', 'wL', 'vL']).to_numpy()
        if self.H.explicit_plus_hc:
            res = res + np.conj(res)
        return res

    def _contract_LP(self, i: int, LP: lasy.Tensor) -> lasy.Tensor:
        """Contract LP with the tensors on site `i` to form ``self._LP[i+1]``"""
        return self.LP_contraction.evaluate(
            dict(LP=LP, Bk=self.ket.get_B(i, form='A'), W=self.H.get_W(i), Bb=self.bra.get_B(i, form='A').hc)
        )

    def _contract_RP(self, i: int, RP: lasy.Tensor) -> lasy.Tensor:
        """Contract RP with the tensors on site `i` to form ``self._RP[i-1]``"""
        return self.RP_contraction.evaluate(
            dict(RP=RP, Bk=self.ket.get_B(i, form='B'), W=self.H.get_W(i), Bb=self.bra.get_B(i, form='B').hc)
        )

    def _contract_LHeff(self, i: int, label_p: str = 'p0') -> lasy.Tensor:
        """Helper for effective H with combine.

        Contract LP with a W and combine to legs ``(vR.p0*), (vR*.p0), wR``.
        """
        LP = self.get_LP(i)
        p, ps = label_p, label_p + '*'
        LHeff = lasy.planar_contraction(LP, self.H.get_W(i), 'wR', 'wL', relabel2={'p': p, 'p*': ps})
        assert LHeff.labels.are('vR', 'vR*', p, 'wR', ps, planar=True)
        return lasy.combine_legs(LHeff, ['vR*', p], ['vR', ps])

    def _contract_RHeff(self, i: int, label_p: str = 'p1') -> lasy.Tensor:
        """Helper for effective H with combine.

        Contract RP with a W and combine to legs ``(p1*.vL), wL, (p1.vL*)``.
        """
        RP = self.get_RP(i)
        p, ps = label_p, label_p + '*'
        RHeff = lasy.planar_contraction(self.H.get_W(i), RP, 'wR', 'wL', relabel1={'p': p, 'p*': ps})
        assert RHeff.labels.are('vL', ps, 'wL', p, 'vL*', planar=True)
        return lasy.combine_legs(RHeff, [ps, 'vL'], [p, 'vL*'])


class MPOEnvironmentBuilder:
    r"""Construct boundary environments for periodic MPOEnvironments.

    This class implement the construction scheme from :cite:`phien2012` to construct
    `LP[0]` and `RP[self.L-1]` for a periodic :class:`MPOEnvironment`::

        |           ┏━━━━━━━━┓    ┏━━━━━━━━━━┓
        |           ┃        ┠────┨          ┠──── 'vR*'
        |           ┃        ┃    ┃          ┃
        |   LP[0] = ┃  E[0]  ┠────┨  T_H**n  ┠──── 'wR' (index `j`)
        |           ┃        ┃    ┃          ┃
        |           ┃        ┠────┨          ┠──── 'vR'
        |           ┗━━━━━━━━┛    ┗━━━━━━━━━━┛

    where T_H has the structure of a corresponding :class:`MPOTransferMatrix`
    and the limit :math:`n → \infty` has to be taken.

    The above equation does generally not converge to a fixpoint due to the
    extensive energy contribution of the Hamiltonian.

    However, for an MPO `H` that is upper triangular up to permutations,
    `LP[0]` can be constructed iteratively in index `j`::

        E[n+1][:,j,:] = \sum_{i<=j} E[n][:,i,:]T_H[:,i,:][:,j,:]

    with::

        E[n][:,j=IdL,:]=Id

    The last environment E[n][:,j=IdR,:] requires solving the geometric series::

        E[n+1][:,j=D-1,:] = \sum_{k=0,...,n-1} T_H[:,j,:][:,j,:]**k (C)

    which is singular due to the identity and density matrix as eigenvector
    pair with eigenvalue 1. To avoid this,::

        E[n+1][:,j=D-1,:] = c0_j + epsilon * n * Id

    can be decomposed into a constant term and an extensive contribution. The
    latter captures the energy per site of the environment.

    Here, we also generalize the scheme to higher powers of MPOs, where
    the environment more generally is decomposed into terms proportional
    to different powers of `n`::

        LP[0] = e_0 * n**0 * LP[0][0] + e_1 * n**1 LP[0][1] + ...

    The largest needed `n` is given by the number of identities on the diagonal
    of the MPO.

    .. todo ::

        - Currently, we only allow simple loops. E.g. a double loop
            Outer[j] -> A1 -> Outer[j] AND Outer[j] -> A2 -> Outer[j] is not allowed.
            This can in principle be adjusted by grouping nodes of the graph.
        - Currently, we assume identities along the loops. In principle, we can allow
            arbitrary operators if we compute the dominant eigenvectors explicitly.
    """

    def __init__(self, H, psi):
        warnings.warn(
            'MPOEnvironmentBuilder is not yet supported. To run iDMRG for now, you can e.g. set '
            'resume_data={"init_env_data": dict(start_env_sites=0)} in the DMRG engine kwargs'
        )
        raise NotImplementedError('TODO: MPOEnvironmentBuilder')
        self.H = H
        self.ket = psi
        self.L = psi.L
        self.dtype = lasy.Dtype.common(self.ket.dtype, self.H.dtype)
        self._p_label = self.ket._p_label
        self.test_sanity()
        # MPS tensors as needed by transfer matrices during init_LP_RP
        self._Ms = None
        self._Ns = None

    def test_sanity(self):
        """Sanity check, raises ValueErrors, if something is wrong."""
        assert self.ket.bc == self.H.bc == 'infinite'
        # check that the physical legs are contractable
        assert self.L == self.ket.L == self.H.L
        for H_s, k_s in zip(self.H.sites, self.ket.sites):
            k_s.leg.test_equal(H_s.leg)

    def _contract_cL(self, cL, i, op):
        """Partial contraction cL=(A-op-A*)="""
        cL = npc.tensordot(self.ket.get_B(i, form='A'), cL, axes=('vL', 'vR'))
        cL = npc.tensordot(cL, op, axes=[self.ket._p_label, 'p*'])
        axes = (['p', 'vR*'], self.ket._get_p_label('*') + ['vL*'])
        cL = npc.tensordot(cL, self.ket.get_B(i, form='A').conj(), axes=axes)
        return cL

    def _contract_cR(self, cR, i, op):
        """Contract =(B-op-B*)=cR"""
        cR = npc.tensordot(self.ket.get_B(i, form='B'), cR, axes=('vR', 'vL'))
        cR = npc.tensordot(cR, op, axes=[self.ket._p_label, 'p*'])
        axes = (['p', 'vL*'], self.ket._get_p_label('*') + ['vR*'])
        cR = npc.tensordot(cR, self.ket.get_B(i, form='B').conj(), axes=axes)
        return cR

    def _determine_cycles(self, tol=1e-12):
        """Determine the cycles of `self.H` with norm 1

        .. note ::
            - Cycles are only allowed to contain identities with positive prefactor at the moment.
            - Can be generalized to allow arbitrary operators. Requires adjusting self._c0_rho
        """
        ones = []
        for j_outer, loop in self.H._cycles.items():
            norm = 1.0
            for j in range(self.H.L):
                op = self.H._graph[j][(loop[j], loop[j + 1])]  # (i,j)
                factor = npc.norm(op, ord=1) / op.shape[0]
                if norm * factor < tol:
                    norm = 0.0
                    break  # norm close to zero
                # op == factor*id with factor>0
                is_id = npc.norm(op - factor * npc.diag(1.0, op.get_leg('p')), ord=1) < tol
                if not is_id:
                    raise ValueError(f'W[{j}][{loop[j]},{loop[j + 1]}] != a*Id with a>0')
                norm *= factor
            if norm >= 1.0 + tol:
                raise ValueError(f'self.H contains cycle with norm larger than one at outer index {loop[0]}')
            if abs(norm - 1.0) < 1e-13:
                ones.append(j_outer)
        return ones

    def _left_grid(self, remove=[]):
        r"""Construct a grid representing partial contractions of `self` as graph.

        We can view contractions of an :class:`MPOEnvironment` as graph with the same
        structure as the underlying MPOGraph: For example,
        `LP[i+1]['wR'=k] = \sum_j LP[i]['wR'=j]*(B*[i]*W[j,k]*B[i])`
        corresponds to summing the links W[j,k] between layer (i,i+1)
        given by the MPS sites.

        Contracting the MPOEnvironment in this way is usually slower than the naive
        way, but is beneficial for :meth:`init_LP_RP_iterative`.

        We represent a grid as:
            list of {list of { [None | :class:`~tenpy.linalg.np_conserved.Array`, set of int] }}
            - `grid[j_site][j_virtual][0]` contains the partial contractions (including site j_site)
            - `grid[j_site][j_virtual][1]` contains the remaining ingoing indices not yet summed

        Parameters
        ----------
        remove : list of int
            Remove edges from left nodes `LP[0]['wR'=j]=0 for j in remove` that are zero.

        Returns
        -------
        grid : list of {list of { [None | :class:`~tenpy.linalg.np_conserved.Array`, set of int] }}
            As described above

        """
        grid = []
        for chi in self.H.chi[1:]:
            # cPartial, ingoing inds - cPartial initialized as None
            layer = [[None, set()] for _ in range(chi)]
            grid.append(layer)
        for j_site, layer in enumerate(self.H._graph):
            for i, j in layer:
                grid[j_site][j][1].add(i)
        # remove connections of left nodes that are 0
        if len(remove) > 0:
            zero_nodes = remove
            for j_site in range(self.L):
                empty_nodes = []
                for iL in zero_nodes:
                    conns = [j for i, j in self.H._graph[j_site] if i == iL]
                    for j in conns:
                        grid[j_site][j][1].remove(iL)
                        if not grid[j_site][j][1]:  # ingoing indices sum to zero
                            empty_nodes.append(j)
                zero_nodes = empty_nodes
        return grid

    def _right_grid(self, remove=[]):
        """Same as left grid, but starting from `RP[self.L-1]`.

        Note: Layers are always indexed from the left, meaning
            right_grid[j] <-> `RP[j-1]`
        """
        grid = []
        for chi in self.H.chi[:-1]:
            layer = [[None, set()] for _ in range(chi)]
            grid.append(layer)
        for j_site, layer in enumerate(self.H._graph):
            for i, j in layer:
                grid[j_site][i][1].add(j)
        if len(remove) > 0:
            zero_nodes = remove
            for j_site in range(self.L - 1, -1, -1):
                empty_nodes = []
                for jR in zero_nodes:
                    conns = [i for i, j in self.H._graph[j_site] if j == jR]
                    for i in conns:
                        grid[j_site][i][1].remove(jR)
                        if not grid[j_site][i][1]:  # all ingoing indices sum to zero
                            empty_nodes.append(i)
                zero_nodes = empty_nodes
        return grid

    def _contract_left_grid(self, grid, c0_outer, j_outer):
        """Helper function.

        Carry out all possible contractions starting from the initial node `c0_outer` at the outer
        virtual index `j_outer`
        """
        ready_nodes = [[c0_outer, j_outer]]
        for j_site in range(self.L):
            finished_nodes = []
            for cL, iL in ready_nodes:
                conns = [j for i, j in self.H._graph[j_site] if i == iL]
                for j in conns:
                    res = self._contract_cL(cL, j_site, self.H._graph[j_site][(iL, j)])
                    if grid[j_site][j][0] is None:
                        grid[j_site][j][0] = res
                    else:
                        grid[j_site][j][0] += res
                    grid[j_site][j][1].remove(iL)
                    if not grid[j_site][j][1]:  # all ingoing indices summed up
                        finished_nodes.append((grid[j_site][j][0], j))
                # delete cL, not needed anymore & saves storage
                if j_site != 0:
                    # double check that set with ingoing elements for ready node is empty
                    assert not grid[j_site - 1][iL][1]
                    del grid[j_site - 1][iL][0]
            ready_nodes = finished_nodes

    def _contract_right_grid(self, grid, c0_outer, j_outer):
        ready_nodes = [[c0_outer, j_outer]]
        for j_site in range(self.L - 1, -1, -1):
            finished_nodes = []
            for cR, jR in ready_nodes:
                conns = [i for i, j in self.H._graph[j_site] if j == jR]
                for i in conns:
                    res = self._contract_cR(cR, j_site, self.H._graph[j_site][(i, jR)])
                    if grid[j_site][i][0] is None:
                        grid[j_site][i][0] = res
                    else:
                        grid[j_site][i][0] += res
                    grid[j_site][i][1].remove(jR)
                    if not grid[j_site][i][1]:  # all ingoing indices summed up
                        finished_nodes.append((grid[j_site][i][0], i))
                # delete cR, not needed anymore & saves storage
                if j_site != self.L - 1:
                    # double check that set with ingoing elements for ready node is empty
                    assert not grid[j_site + 1][jR][1]
                    del grid[j_site + 1][jR][0]  # won't be accessed anymore
            ready_nodes = finished_nodes

    def init_LP_RP_iterative(self, which='both', calc_E=False, tol_c0=None, gmres_options=None, tol_id=1e-12):
        """Construct boundary environments for periodic MPO environments.

            See class docstring for an explanation.

        Parameters
        ----------
        which : {'LP', 'RP', 'both'}
            Specifies which environments to compute.
        tol_c0 : float | None
            Tolerance for explicitly computing the dominant left and right eigenvectors
            of the :class:`MPSTransferMatrix` associated with :attr:`self.ket`, if numerical errors
            affect the MPS canonical form. Ignored if `None`. In this case uses `c0=Id`.
        calc_E : bool
            Whether to return the energy. Only permitted when the expectation value scales
            at most linearly with system size. For higher-order scaling,
            expectation values must be computed via explicit contractions.
        gmres_options : dict
            Further optional parameters passed to :class:`lasyten.tensors.krylov_based.GMRES`.
        tol_id : float
            Cycles with smaller norm are discarded.

        Returns
        -------
        init_env_data : dict
            Dictionary with `init_LP` and `init_RP` in the same format as
            :meth:`MPOTransferMatrix.find_init_LP_RP`.
        envs : dict of list
            All environments grouped by powers of `n`.
            envs['init_LP'][j]=`LP[0][j]` and envs['init_RP'][j]=`RP[self.L-1][j]`
        E : float
            Energy per site, only returned if `calc_E` is True.

        """
        if not self.H.chinfo.trivial_shift:
            raise NotImplementedError(
                'Iterative LP/RP initialization is not yet supported for shift-symmetry with infinite systems.'
            )
        if _mpo_check_for_iter_LP_RP_infinite(self.H) is False:
            raise ValueError('Iterative environment initialization failed: Hamiltonian cannot be ordered.')
        assert which == 'LP' or 'RP' or 'both', f'Invalid environment type "{which}"'
        ones = self._determine_cycles()
        n_terms = len(ones)
        # gmres defaults, set N_min=0 for states close to product states
        if gmres_options is None:
            gmres_options = {'N_min': 0, 'res': 1e-11}
        else:
            gmres_options['N_min'] = gmres_options.get('N_min', 0)
            gmres_options['res'] = gmres_options.get('res', 1e-11)
        legs_labels = {
            'init_LP': (
                [
                    self.H.get_W(0).get_leg('wL').conj(),
                    self.ket.get_B(0).get_leg('vL').conj(),
                    self.ket.get_B(0).get_leg('vL'),
                ],
                ['wR', 'vR', 'vR*'],
            ),
            'init_RP': (
                [
                    self.H.get_W(self.L - 1).get_leg('wR').conj(),
                    self.ket.get_B(self.L - 1).get_leg('vR').conj(),
                    self.ket.get_B(self.L - 1).get_leg('vR'),
                ],
                ['wL', 'vL', 'vL*'],
            ),
        }
        envs = {}
        # only for MPOEnvironments of extensive Hamiltonians, i.e. len(n_terms)==2
        Es = [1.0, 1.0]  # per unit cell

        # NOTE: main work starts here
        for name in ['init_LP', 'init_RP'] if which == 'both' else ['init_' + which]:
            # Ms, Ns as needed for TransferMatrix
            form = 'A' if name == 'init_LP' else 'B'
            self._Ms = [self.ket.get_B(i, form=form) for i in range(self.L)]
            self._Ns = [self.ket.get_B(i, form=form).conj() for i in range(self.L)]
            envs[name] = [
                npc.Array(legs_labels[name][0], dtype=self.dtype, labels=legs_labels[name][1]) for _ in range(n_terms)
            ]
            grids = self._make_grids(name, ones)
            last_site = self.L - 1 if name == 'init_LP' else 0

            # dominant eigenvector c0 = c0*TW_00, analytical prediction c0=Id
            # Unstable w.r.t. canonical form of the MPS <- fixed by checking explicitly
            # normalized via npc.inner(c0,rho) = 1 with rho = TW_00*rho the associated density
            c0_base, rho = self._c0_rho(name, legs_labels, tol_c0)

            m = 0
            for j_outer in self.H._outer_permutation if name == 'init_LP' else reversed(self.H._outer_permutation):
                cs = []
                eps_temp = []
                # NOTE: contributions ~ c0
                if j_outer in ones:
                    c0 = c0_base.copy()
                    if m != 0:  # compute next epsilon
                        Ctot = self._ctot_loop(grids[m - 1], self.H._cycles[j_outer], name)
                        next_eps = np.real(npc.inner(Ctot, rho) / m)
                        if m == 1:
                            index = 0 if name == 'init_LP' else 1
                            Es[index] = next_eps  # only meaningful if len(ones)==2
                        eps_temp.insert(0, next_eps)
                        c0 *= next_eps
                    envs[name][m][j_outer] = c0
                    cs.append(c0)
                    if m < len(grids):
                        self._contract_grid(grids[m], c0, j_outer, name)
                    # compute c0 contributions for lower envs and adjust epsilons
                    for gamma in range(m - 1, 0, -1):
                        Ctot_gamma = self._ctot_loop(grids[gamma - 1], self.H._cycles[j_outer], name)
                        eps_gamma = np.real(npc.inner(Ctot_gamma, rho))
                        for j_eps, alpha in enumerate(range(gamma + 1, m + 1)):
                            # print("eps_temp j_eps:",eps_temp[j_eps],comb(alpha,gamma-1))
                            eps_gamma -= eps_temp[j_eps] * sp_comb(alpha, gamma - 1)
                        eps_gamma /= gamma
                        eps_temp.insert(0, eps_gamma)
                        # add to environment afterwards
                    m += 1
                # NOTE: contributions orthogonal to c0
                offset = 1 if j_outer in ones else 0
                for gamma in range(m - 1 - offset, -1, -1):
                    if j_outer in self.H._cycles:
                        Ctot = self._ctot_loop(grids[gamma], self.H._cycles[j_outer], name)
                    else:
                        Ctot = grids[gamma][last_site][j_outer][0]
                        if Ctot is None:  # nothing to sum up
                            Ctot = npc.zeros(
                                legs_labels[name][0][1:], dtype=self.dtype, labels=legs_labels[name][1][1:]
                            )
                    for j_cs, alpha in enumerate(range(gamma + 1, m)):
                        Ctot -= sp_comb(alpha, gamma) * cs[j_cs]
                    if j_outer in self.H._cycles:
                        res = self._solve_cj(self.H._cycles[j_outer], name, Ctot, offset, gmres_options)
                        if offset == 1 and gamma != 0:
                            res += (eps_temp[gamma - 1] / eps_temp[-1]) * cs[-1]
                        cs.insert(0, res)
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            # ignore complex warning when self.dtype=float since GMRES internally uses complex
                            envs[name][gamma][j_outer] = res
                        self._contract_grid(grids[gamma], res, j_outer, name)
                    else:
                        cs.insert(0, Ctot)
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore')
                            # ignore complex warning when self.dtype=float since GMRES internally uses complex
                            envs[name][gamma][j_outer] = Ctot
                        self._contract_grid(grids[gamma], Ctot, j_outer, name)
        if calc_E and n_terms == 2 and which == 'both':
            return {k: envs[k][0] for k in envs.keys()}, envs, [E / self.L for E in Es]
        return {k: envs[k][0] for k in envs.keys()}, envs

    def _make_grids(self, name, ones):
        """Initialize grids for `self.init_LP_RP_iterative()`"""
        js_loops = sorted([self.H._outer_permutation.index(j) for j in ones])
        if name == 'init_LP':
            gs = [self._left_grid(self.H._outer_permutation[:j0]) for j0 in js_loops[:-1]]
            # last norm 1 cycle not on last index
            if self.H._outer_permutation[-1] not in ones:
                gs += [self._left_grid(self.H._outer_permutation[: js_loops[-1]])]
        else:
            gs = [self._right_grid(self.H._outer_permutation[j0 + 1 :]) for j0 in reversed(js_loops[1:])]
            if self.H._outer_permutation[0] not in ones:
                gs += [self._right_grid(self.H._outer_permutation[js_loops[0] + 1 :])]
        return gs

    def _contract_grid(self, grid, c0_outer, j_outer, name):
        """For `self.init_LP_RP_iterative()`"""
        if name == 'init_LP':
            self._contract_left_grid(grid, c0_outer, j_outer)
        else:
            self._contract_right_grid(grid, c0_outer, j_outer)

    def _ctot_loop(self, grid, cycle, name):
        """For `self.init_LP_RP_iterative()`

        Compute Ctot for indices with cycles
        """
        if name == 'init_LP':
            return self._ctot_loop_left(grid, cycle)
        else:
            return self._ctot_loop_right(grid, cycle)

    def _ctot_loop_left(self, grid, cycle):
        j_start = 0
        c_loop = None
        for j_site in range(self.L):
            # double check, should not trigger
            assert len(grid[j_site][cycle[j_site + 1]][1]) == 1 and cycle[j_site] in grid[j_site][cycle[j_site + 1]][1]
        for j_site in range(self.L):
            if grid[j_site][cycle[j_site + 1]][0] is not None:
                c_loop = grid[j_site][cycle[j_site + 1]][0]
                j_start = j_site
                break
        # unlikely but not accounted for beforehand
        assert c_loop is not None, 'Hamiltonian contains cycle that does not connect to other indices'
        # do contractions
        for j_site in range(j_start + 1, self.L):
            c_loop = self._contract_cL(c_loop, j_site, self.H._graph[j_site][(cycle[j_site], cycle[j_site + 1])])
            if grid[j_site][cycle[j_site + 1]][0] is not None:
                c_loop += grid[j_site][cycle[j_site + 1]][0]
        return c_loop

    def _ctot_loop_right(self, grid, cycle):
        j_start = self.L - 1
        c_loop = None
        for j_site in range(self.L - 1, -1, -1):
            # double check, should not trigger
            assert len(grid[j_site][cycle[j_site]][1]) == 1 and cycle[j_site + 1] in grid[j_site][cycle[j_site]][1]
        for j_site in range(self.L - 1, -1, -1):
            if grid[j_site][cycle[j_site]][0] is not None:
                c_loop = grid[j_site][cycle[j_site]][0]
                j_start = j_site
                break
        assert c_loop is not None, 'Hamiltonian contains cycle that does not connect to other indices'
        # do contractions
        for j_site in range(j_start - 1, -1, -1):
            c_loop = self._contract_cR(c_loop, j_site, self.H._graph[j_site][(cycle[j_site], cycle[j_site + 1])])
            if grid[j_site][cycle[j_site]][0] is not None:
                c_loop += grid[j_site][cycle[j_site]][0]
        return c_loop

    def _c0_rho(self, name, legs_labels, tol_c0):
        """For `self.init_LP_RP_iterative()`

        Determine dominant left and right eigenvectors of the `MPSTransferMatrix`
        associated with `self.ket`.
        """
        # Identity
        c0 = npc.diag(1.0, legs_labels[name][0][1], dtype=self.dtype, labels=legs_labels[name][1][1:])
        if tol_c0 is None:  # ignore canonical form errors
            S = self.ket.get_SR(self.L - 1) if name == 'init_LP' else self.ket.get_SL(0)
            if isinstance(S, npc.Array):
                rho = npc.tensordot(S, S.conj(), axes=['vR', 'vR*'] if name == 'init_LP' else ['vL', 'vL*'])
                rho.iset_leg_labels(legs_labels[name][1][1:])
            else:
                rho = npc.diag(S**2, legs_labels[name][0][1].conj(), labels=legs_labels[name][1][-1:-3:-1])
            return c0, rho
        # Compute dominant eigenvector pair if needed
        _TM = TransferMatrix.from_Ns_Ms(
            self._Ns,
            self._Ms,
            transpose=True if name == 'init_LP' else False,
            charge_sector=None,
            p_label=self._p_label,
            conjugate_Ns=False,
        )
        if npc.norm(_TM.matvec(c0) - c0) < tol_c0:
            S = self.ket.get_SR(self.L - 1) ** 2 if name == 'init_LP' else self.ket.get_SL(0) ** 2
            if isinstance(S, npc.Array):
                rho = npc.tensordot(S, S.conj(), axes=['vR', 'vR*'] if name == 'init_LP' else ['vL', 'vL*'])
                rho.iset_leg_labels(legs_labels[name][1][1:])
            else:
                rho = npc.diag(S**2, legs_labels[name][0][1].conj(), labels=legs_labels[name][1][-1:-3:-1])
            # NOTE: iMPS should always be normalized s.t. npc.inner(c0,rho)=1
            return c0, rho
        msg = f'Identity not dominant eigenvector of MPSTransferMatrix up to tol={tol_c0:.1e}. Computing explicitly...'
        warnings.warn(msg)
        c0 = _TM.eigenvectors()[1][0]
        c0 = c0.split_legs()
        c1 = TransferMatrix.from_Ns_Ms(
            self._Ns,
            self._Ms,
            transpose=False if name == 'init_LP' else True,
            charge_sector=None,
            p_label=self._p_label,
            conjugate_Ns=False,
        ).eigenvectors()[1][0]
        c1 = c1.split_legs()
        if name == 'init_LP':
            if npc.trace(c1) < 0.0:
                c1 *= -1.0  # fix possible negative sign
            c1._labels = legs_labels[name][1][-1:-3:-1]
            c0 /= npc.inner(c0, c1)  # normalization
            return c0, c1
        if npc.trace(c1) < 0:  # init_RP
            c1 *= -1.0
        c1._labels = legs_labels[name][1][-1:-3:-1]
        c0 /= npc.inner(c1, c0)
        return c0, c1

    def _solve_cj(self, loop, name, b, norm_one, options):
        """For `self._init_LP_RP_iterative()`: Solves c_gamma^j (1-TWjj) = b"""
        if npc.norm(b) == 0.0:
            # A has not full rank if Wjj=id, as Id(1-TWjj)=0
            # Contributions in the kernel are already subtracted though
            # we can thus assume norm(b)==0 => x=npc.zeros()
            return npc.zeros(b.legs, dtype=b.dtype, qtotal=b.qtotal, labels=b._labels)
        # TWjj
        transpose = True if name == 'init_LP' else False
        if norm_one == 1:  # skip Id contractions
            ket_M = self._Ms
        else:
            ops = [self.H._graph[j][(loop[j], loop[j + 1])] for j in range(self.L)]
            ket_M = [
                npc.tensordot(self._Ms[j], ops[j], axes=[self.ket._p_label, self.ket._get_p_label('*')])
                for j in range(self.L)
            ]
        TWjj = TransferMatrix.from_Ns_Ms(
            self._Ns,
            ket_M,
            transpose=transpose,
            charge_sector=None,
            p_label=self.ket._p_label,
            conjugate_Ns=False,
            unit_cell_width=self.ket.unit_cell_width,
        )
        # GMRES solver
        A = npc.ShiftNpcLinearOperator(TWjj, -1.0)
        solver = lasy.tensors.krylov_based.GMRES(A, b, b, options=options)  # makes internal copy
        x_sol, res, _, _ = solver.run()
        if res > options['res']:
            msg = f'GMRES converged within tol={res} in environment initialization, requested was tol={options["res"]}.'
            warnings.warn(msg)
        # fix legs
        legs = ['vR', 'vR*'] if name == 'init_LP' else ['vL', 'vL*']
        x_sol.split_legs()
        x_sol.itranspose(legs)
        return -x_sol  # cancel global minus sign


class MPOTransferMatrix(lasy.sparse.LinearOperator):
    """Transfermatrix of a Hamiltonian-like MPO sandwiched between canonicalized MPS.

    Given an MPS in canonical form, this class helps to find the correct initial MPO environment
    on the left or right by diagonalizing the transfer matrix.
    This is only needed for *infinite* range Hamiltonians; for finite range you can just use
    :meth:`MPOEnvironment.init_first_LP_last_RP` with ``start_env_sites=H.max_range``.
    This class **assumes** that `H` has the block-upper-triangular structure that results e.g.
    from :class:`MPOGraph`, see :meth:`partition_W`. As a result, the transfer matrix has
    a Jordan Block form.

    Parameters
    ----------
    H : :class:`~tenpy.networks.mpo.MPO`
        The MPO sandwiched between `psi`.
        Should have 'IdL' and 'IdR'.
    psi : :class:`~tenpy.networks.mps.MPS`
        The MPS to project on. Should be given in usual 'ket' form;
        we call `conj()` on the matrices directly.
    transpose : bool
        Whether `self.matvec` acts on `RP` (``False``) or `LP` (``True``).
    guess : :class:`~tenpy.linalg.np_conserved.Array`
        Initial guess for the converged environment.

    Attributes
    ----------
    transpose : bool
        Whether `self.matvec` acts on `RP` (``False``) or `LP` (``True``).
    dtype :
        Common dtype of `H` and `psi`.
    IdL, IdR : int
        Indices of the MPO leg between unit cells, where only identities are to the left/right.
    _M, _M_conj, _W : list of :class:`~tenpy.linalg.np_conserved.Array`
        Tensors to be contracted into `vec` in :meth:`matvec`.
    guess : :class:`~tenpy.linalg.np_conserved.Array`
        Initial guess as npc Array.
    flat_linop : :class:`~tenpy.linalg.sparse.FlatLinearOperator`
        Wrapper to allow calling scipy sparse functions.
    flat_guess :
        Initial guess suitable for `flat_linop` in non-tenpy form.
    unit_cell_width : int
        See :attr:`~tenpy.models.lattice.Lattice.mps_unit_cell_width`.

    """

    def __init__(self, H, psi, transpose=False, guess=None, _subtraction_gauge='rho'):
        raise NotImplementedError('TODO: MPOTransferMatrix')
        if psi.finite or H.bc != 'infinite':
            raise ValueError('Only makes sense for infinite MPS')
        self.L = L = lcm(H.L, psi.L)
        if np.linalg.norm(psi.norm_test()) > 1.0e-10:
            raise ValueError('psi should be in canonical form!')
        if psi._p_label != ['p']:
            raise NotImplementedError('What would the MPO act on...?')
        self.dtype = dtype = np.promote_types(psi.dtype, H.dtype)
        self.transpose = transpose
        self._M = []
        self._M_conj = []
        self._W = []
        self.IdL = H.get_IdL(0)
        self.IdR = H.get_IdR(-1)  # on bond between MPS unit cells
        self.unit_cell_width = H.unit_cell_width * (L // H.L)
        if self.IdL is None or self.IdR is None:
            raise ValueError('MPO needs to have structure with IdL/IdR')
        S = psi.get_SL(0)
        if not transpose:  # right to left
            wR = H.get_W(self.L - 1).get_leg('wR')
            wL = wR.conj()
            vR = psi.get_B(psi.L - 1, 'B').get_leg('vR')
            if isinstance(S, npc.Array):
                rho = npc.tensordot(S, S.conj(), axes=['vL', 'vL*'])
            else:
                S2 = S**2
                rho = npc.diag(S2, vR, labels=['vR', 'vR*'])

            self.acts_on = ['vL', 'wL', 'vL*']  # vec: vL wL vL*

            for i in reversed(range(self.L)):
                # optimize: transpose arrays to mostly avoid it in matvec
                B = psi.get_B(i, 'B').astype(dtype, False)
                self._M.append(B.transpose(['vL', 'p', 'vR']))
                self._W.append(H.get_W(i).transpose(['p*', 'wR', 'p', 'wL']).astype(dtype, False))
                self._M_conj.append(B.conj().itranspose(['vR*', 'p*', 'vL*']))

            # vR = self._M[0].get_leg('vR')
            self._chi0 = chi0 = vR.ind_len
            eye_R = npc.diag(1.0, vR.conj(), dtype=dtype, labels=['vL', 'vL*'])
            self._E_shift = eye_R.add_leg(wL, self.IdL, axis=1, label='wL')  # vL wL vL*
            self._proj_trace = self._E_shift.conj().iset_leg_labels(['vR', 'wR', 'vR*']) / chi0
            self._proj_norm = eye_R.add_leg(wL, self.IdR, axis=1, label='wL').conj()  # vL* wL* vL
            self._proj_rho = rho.add_leg(wR, self.IdL, axis=1, label='wR')  # vR wR vR*
        else:  # left to right
            wL = H.get_W(0).get_leg('wL')
            wR = wL.conj()
            vL = psi.get_B(0, 'A').get_leg('vL')
            if isinstance(S, npc.Array):
                rho = npc.tensordot(S.conj(), S, axes=['vR*', 'vR'])
            else:
                S2 = S**2
                rho = npc.diag(S2, vL.conj(), labels=['vL*', 'vL'])

            self.acts_on = ['vR*', 'wR', 'vR']  # labels of the vec

            for i in range(self.L):
                A = psi.get_B(i, 'A').astype(dtype, False)
                self._M.append(A.transpose(['vL', 'p', 'vR']))
                self._W.append(H.get_W(i).transpose(['wR', 'p', 'wL', 'p*']).astype(dtype, False))
                self._M_conj.append(A.conj().itranspose(['vR*', 'p*', 'vL*']))

            # vL = self._M[0].get_leg('vL')
            self._chi0 = chi0 = vL.ind_len
            eye_L = npc.diag(1.0, vL, dtype=dtype, labels=['vR*', 'vR'])
            self._E_shift = eye_L.add_leg(wR, self.IdR, axis=1, label='wR')  # vR* wR vR
            self._proj_trace = self._E_shift.conj().iset_leg_labels(['vL*', 'wL', 'vL']) / chi0
            self._proj_norm = eye_L.add_leg(wR, self.IdL, axis=1, label='wR').conj()  # vR wR* vR*
            self._proj_rho = rho.add_leg(wL, self.IdR, axis=1, label='wL')  # vL* wL vL
        if _subtraction_gauge == 'trace':
            self._proj_subtr = self._proj_trace
        elif _subtraction_gauge == 'rho':
            self._proj_subtr = self._proj_rho
        else:
            raise ValueError(f'unknown _subtraction_gauge={_subtraction_gauge!r}')
        # check guess for correctness
        if guess is not None:
            try:
                if not transpose:
                    guess.get_leg('wL').test_equal(wL)
                    guess.get_leg('vL').test_contractible(vR)
                    guess.get_leg('vL*').test_equal(vR)
                else:
                    guess.get_leg('wR').test_equal(wR)
                    guess.get_leg('vR').test_contractible(vL)
                    guess.get_leg('vR*').test_equal(vL)
            except ValueError:
                logger.warning('dropping guess for MPOTransferMatrix with incompatible legs')
                guess = None
        if guess is None:
            if not transpose:
                guess = eye_R.add_leg(wL, self.IdR, axis=1, label='wL')  # vL wL vL*
            else:
                guess = eye_L.add_leg(wR, self.IdL, axis=1, label='wR')  # vR* wR vR
            # no need to _project: E = 0
        else:
            if not transpose:
                guess = guess.transpose(['vL', 'wL', 'vL*'])  # copy!
            else:
                guess = guess.transpose(['vR*', 'wR', 'vR'])  # copy!
            self._project(guess)
        self.guess = guess
        self.flat_linop, self.flat_guess = npc.FlatLinearOperator.from_guess_with_pipe(
            self.matvec, self.guess, dtype=dtype
        )
        self._explicit_plus_hc = H.explicit_plus_hc

    def matvec(self, vec: lasy.Tensor, project: bool = True) -> lasy.Tensor:
        """One matvec-operation.

        Parameters
        ----------
        project : bool
            If True, project away the trace of the "IdL" part (transpose=False)
            or "IdR" part (transpose=True), respectively, to transform the Jordan-Block structure
            into something that is translation invariant.

        """
        if not self.transpose:  # right to left
            assert vec.labels.are('vL', 'wL', 'vL*', planar=True)
            vec.itranspose(['vL', 'wL', 'vL*'])  # shouldn't do anything
            for Bc, W, B in zip(self._M_conj, self._W, self._M):
                vec = MPOEnvironment.RP_contraction.evaluate(dict(RP=vec, Bk=B, W=W, Bb=Bc))
            vec = vec.shift_charges_horizontal(dx_0=self.unit_cell_width)
        else:
            assert vec.labels.are('vR*', 'wR', 'vR', planar=True)
            for Ac, W, A in zip(self._M_conj, self._W, self._M):
                vec = MPOEnvironment.LP_contraction.evaluate(dict(LP=vec, Bk=A, W=W, Bb=Ac))
            vec = vec.shift_charges_horizontal(dx_0=-self.unit_cell_width)
        if project:
            self._project(vec)
        return vec

    def _project(self, vec):
        """Project out additive energy part from vec."""
        if not self.transpose:  # Acts to the right, T * RP = RP + e_R * I
            vec.itranspose(['vL', 'wL', 'vL*'])  # shouldn't do anything
            E = npc.inner(vec, self._proj_subtr, axes=[['vL', 'wL', 'vL*'], ['vR', 'wR', 'vR*']])
            vec -= self._E_shift * E
        else:  # Acts to the left, LP * T = LP + e_L * I
            vec.itranspose(['vR*', 'wR', 'vR'])  # shouldn't do anything
            E = npc.inner(vec, self._proj_subtr, axes=[['vR*', 'wR', 'vR'], ['vL*', 'wL', 'vL']])
            vec -= self._E_shift * E

    def dominant_eigenvector(self, **kwargs) -> tuple[float | complex, lasy.Tensor]:
        """Find dominant eigenvector of self using :mod:`scipy.sparse`.

        Parameters
        ----------
        **kwargs :
            Keyword arguments for :meth:`~tenpy.linalg.sparse.FlatLinearOperator.eigenvectors`.

        Returns
        -------
        val : float
            Eigenvalue for the transfer matrix; should be (very) close to 1.
        vec :
            Eigenvector to be used as initial LP/RP for an :class:`MPOEnvironment`.

        """
        if 'v0_npc' not in kwargs:
            kwargs.setdefault('v0', self.flat_guess)
        vals, vecs = self.flat_linop.eigenvectors(**kwargs)
        val = vals[0]
        v0 = vecs[0]
        v0 = v0.split_legs()
        norm = npc.inner(self._proj_norm, v0, axes='range', do_conj=False) / self._chi0
        return val, v0 / norm

    def energy(self, dom_vec: lasy.Tensor) -> float | complex:
        """Given the dominant eigenvector, calculate the energy per MPS site.

        **Assumes** that `dominant_vec` is the result of :meth:`dominant_eigenvector`.

        Returns
        -------
        energy : float | complex
            Energy *per site* of the MPS.

        """
        if not self.transpose:
            axes = (['vL', 'wL', 'vL*'], ['vR', 'wR', 'vR*'])
        else:
            axes = (['vR*', 'wR', 'vR'], ['vL*', 'wL', 'vL'])
        E0 = npc.inner(dom_vec, self._proj_rho, axes)
        vec = self.matvec(dom_vec, project=False)
        E = npc.inner(vec, self._proj_rho, axes)
        E = (E - E0) / self.L
        if self._explicit_plus_hc:
            E = np.real(E + np.conj(E))
        return E

    @classmethod
    def find_init_LP_RP(
        cls,
        H,
        psi,
        first=0,
        last=None,
        guess_init_env_data=None,
        calc_E=False,
        tol_ev0=1.0e-8,
        _subtraction_gauge='rho',
        **kwargs,
    ):
        """Find the initial LP and RP.

        .. note ::

            - In most cases :meth:`MPOEnvironmentBuilder.init_LP_RP_iterative` will provide
              better performance. Additionally, it allows to compute  :attr:`_subtraction_gauge`
              explicitly, therefore being stable against errors in the MPS canonical form.

        Parameters
        ----------
        H, psi :
            MPO and MPS, see class docstring.
        first, last : int
            Indices to the left/right of which to extract the environments.
        calc_E : bool
            Wether to calculate and return the energy.
        tol_ev0 : float
            Tolerance to trigger a warning about non-unit eigenvalue.
        guess : None | dict
            Possible `init_env_data` with the guess/result of DMRG updates.
            If some legs are incompatible, trigger a warning and ignore.
        _subtraction_gauge : string
            How the additive part of the generalized eigenvector is subtracted out.
            Possible values are 'rho' and 'trace'; see documentation for MPOTransferMatrix
            for more details.
        **kwargs :
            Further keyword arguments for
            :meth:`~tenpy.linalg.sparse.FlatLinearOperator.eigenvectors`.

        Returns
        -------
        init_env_data : dict
            Dictionary with `init_LP` and `init_RP` that can be given to :class:`MPOEnvironment`.
        E : float
            Energy per site. Only returned if `calc_E` is True.
        eps : float
            The contraction of ``<LP |SS|RP>`` for the environment

        """
        # first right to left
        envs = []
        Es = []
        if guess_init_env_data is None:
            guess_init_env_data = {}
        for transpose in [False, True]:
            guess = guess_init_env_data.get('init_LP' if transpose else 'init_RP', None)
            TM = cls(H, psi, transpose=transpose, guess=guess, _subtraction_gauge=_subtraction_gauge)
            val, vec = TM.dominant_eigenvector(**kwargs)
            if abs(1.0 - val) > tol_ev0:
                logger.warning('MPOTransferMatrix eigenvalue not 1: got %s', val)
            envs.append(vec)
            if calc_E:
                Es.append(TM.energy(vec))  # E_R, E_L
            L = TM.L
            del TM
        init_env_data = {'init_LP': envs[1], 'init_RP': envs[0], 'age_LP': 0, 'age_RP': 0}
        if first != 0 or (last is not None and last % L != L - 1):
            env = MPOEnvironment(psi, H, psi, **init_env_data)
            if first % L != 0:
                init_env_data['init_LP'] = env.get_LP(first, store=False)
            if last is not None and last % L != L - 1:
                init_env_data['init_RP'] = env.get_RP(last, store=False)
        if calc_E:
            # We need this for segment excitation energies.
            # TODO: this doesn't work for non-default first/last!?
            if first != 0 or last is not None:
                assert (last + 1) % L == first % L, (
                    'Need to have an integer number of unit cells for the bond to be the same.'
                )
            SL = psi.get_SL(first)
            if not isinstance(SL, npc.Array):
                vL = init_env_data['init_LP'].get_leg('vR').conj()
                SL = npc.diag(SL, vL, dtype=np.promote_types(psi.dtype, H.dtype), labels=['vL', 'vR'])
            E0 = npc.tensordot(init_env_data['init_LP'], SL, axes=(['vR'], ['vL']))
            E0 = npc.tensordot(E0, SL.conj(), axes=(['vR*'], ['vL*']))
            E0 = npc.tensordot(E0, init_env_data['init_RP'], axes=(['vR', 'wR', 'vR*'], ['vL', 'wL', 'vL*']))
            # E0 = LP * s^2 * RP on site 0
            return init_env_data, Es, E0
        # else:
        return init_env_data


def grid_insert_ops(site, grid):
    """Replaces entries representing operators in a grid of ``W[i]`` with npc.Arrays.

    Parameters
    ----------
    site : :class:`lasyten.Site`
        The site on which the grid acts.
    grid : list of list of `entries`
        Represents a single matrix `W` of an MPO, i.e. the lists correspond to the legs
        ``'vL', 'vR'``, and entries to onsite operators acting on the given `site`.
        `entries` may be ``None``, :class:`~tenpy.linalg.np_conserved.Array`, a single string
        or of the form ``[('opname', strength), ...]``, where ``'opname'`` labels an operator in
        the `site`.

    Returns
    -------
    grid : list of list of {None | :class:`~tenpy.linalg.np_conserved.Array`}
        Copy of `grid` with entries ``[('opname', strength), ...]`` replaced by
        ``sum([strength*site.get_op('opname') for opname, strength in entry])``
        and entries ``'opname'`` replaced by ``site.get_op('opname')``.

    """
    raise NotImplementedError('TODO: MPO.from_grids')
    new_grid = [None] * len(grid)
    for i, row in enumerate(grid):
        new_row = new_grid[i] = list(row)
        for j, entry in enumerate(new_row):
            if entry is None or isinstance(entry, npc.Array):
                continue
            if isinstance(entry, str):
                new_row[j] = site.get_op(entry)
            else:
                opname, strength = entry[0]
                res = strength * site.get_op(opname)
                for opname, strength in entry[1:]:
                    res = res + strength * site.get_op(opname)
                new_row[j] = res  # replace entry
                # new_row[j] = sum([strength*site.get_op(opname) for opname, strength in entry])
    return new_grid


def _calc_grid_legs_finite(chinfo, grids, Ws_qtotal, leg0):
    raise NotImplementedError('TODO: MPO.from_grids')
    """Calculate LegCharges from `grids` for a finite MPO.

    This is the easier case. We just gauge the very first leg to the left to zeros, then all other
    charges (hopefully) follow from the entries of the grid.
    """
    if leg0 is None:
        if len(grids[0]) != 1:
            raise ValueError('finite MPO with len of first bond != 1')
        q = chinfo.make_valid()
        leg0 = npc.LegCharge.from_qflat(chinfo, [q], qconj=+1)
    legs = [leg0]
    for i, gr in enumerate(grids):
        gr_legs = [legs[-1], None]
        gr_legs = npc.detect_grid_outer_legcharge(gr, gr_legs, qtotal=Ws_qtotal[i], qconj=-1, bunch=False)
        legs.append(gr_legs[1].conj())
    return legs


def _calc_grid_legs_infinite(chinfo, grids, Ws_qtotal, leg0, IdL_0):
    """Calculate LegCharges from `grids` for an iMPO.

    Similar like :func:`_calc_grid_legs_finite`, but the hard case.
    Initially, we do not know all charges of the first leg; and they have to
    be consistent with the final leg.

    The way this works: gauge 'IdL' on the very left leg to 0,
    then gradually calculate the charges by going along the edges of the graph
    (maybe also over the iMPO boundary).
    """
    raise NotImplementedError('TODO: MPO.from_grids')
    if leg0 is not None:
        # have charges of first leg: simple case, can use the _calc_grid_legs_finite version.
        legs = _calc_grid_legs_finite(chinfo, grids, Ws_qtotal, leg0)
        legs[-1].test_contractible(legs[0])  # consistent?
        return legs
    L = len(grids)
    chis = [len(g) for g in grids]
    charges = [[None] * chi for chi in chis]
    charges.append(charges[0])  # the *same* list is shared for 0 and -1.

    charges[0][IdL_0] = chinfo.make_valid(None)  # default charge = 0.

    for _ in range(1000 * L):  # I don't expect interactions with larger range than that...
        for i in range(L):
            grid = grids[i]
            QsL, QsR = charges[i : i + 2]
            for vL, row in enumerate(grid):
                qL = QsL[vL]
                if qL is None:
                    continue  # don't know the charge on the left yet
                for vR, op in enumerate(row):
                    if op is None:
                        continue
                    # calculate charge qR from the entry of the grid
                    qR = chinfo.make_valid(qL + op.qtotal - Ws_qtotal[i])
                    if QsR[vR] is None:
                        QsR[vR] = qR
                    elif np.any(QsR[vR] != qR):
                        raise ValueError('incompatible charges while creating the MPO')
        if not any(q is None for Qs in charges for q in Qs):
            break
    else:  # no `break` in the for loop, i.e. we are unable to determine all grid legcharges.
        # this should not happen (if we have no bugs), but who knows ^_^
        # if it happens, there might be unconnected parts in the graph
        raise ValueError("Can't determine LegCharge for the MPO")
    legs = [npc.LegCharge.from_qflat(chinfo, qflat, qconj=+1) for qflat in charges[:-1]]
    legs.append(legs[0])
    return legs


def _mpo_graph_state_order(key):
    """Key-function for sorting they `states` of an MPO Graph.

    We use the following order::

        - 'IdL' (if it exists)
        - 'Id' (if it exists, which appears in WI / WII evolution MPOs)
        - any other keys, ordered alphabetically
        - 'IdR' (if it exists)

    The goal is to ensure that standard TeNPy MPOs yield an upper-right W for the MPO.
    """
    if key == 'IdL':
        return 0, ''
    if key == 'Id':
        return 1, ''
    if key == 'IdR':
        return 3, ''
    return 2, str(key)


def _mpo_check_for_iter_LP_RP_infinite(mpo):
    """Check that :meth:`MPOEnvironmentBuilder.init_LP_RP_iterative` works for an MPO

    Initializes the respective attributes on the fly if needed
    """
    if mpo._graph is None:
        mpo._make_graph()
    if mpo._outer_permutation is None:
        mpo._order_graph()
    return mpo._outer_permutation


def _identity_cell(W: lasy.Tensor) -> lasy.Tensor:
    """The identity cell of `W` as a 4-leg tensor, with trivial virtual legs matching those of `W`."""
    Id = lasy.SymmetricTensor.from_eye([W.get_leg('p')], W.backend, labels=['p', 'p*'])
    Id = lasy.add_trivial_leg(Id, codomain_pos=0, label='wL', is_dual=W.get_leg('wL').is_dual)
    Id = lasy.add_trivial_leg(Id, domain_pos=-1, label='wR', is_dual=not W.get_leg('wR').is_dual)
    return Id


def _upper_triangular_violation(
    W: lasy.Tensor,
    IdL='IdL',
    IdR='IdR',
    left_boundary: bool = False,
    right_boundary: bool = False,
) -> str | None:
    """The first violated condition of the structure described in :func:`partition_W`, or ``None``.

    Single source of truth for :func:`partition_W` (which raises a ``ValueError`` with this message)
    and :func:`_W_has_upper_triangular_structure` (which returns a bool). Does not use ``assert``.
    """
    if left_boundary and right_boundary:
        return 'Can not be left and right boundary at the same time'
    for leg_name in ('wL', 'wR'):
        if getattr(W.get_leg(leg_name), 'summand_labels', None) is None:
            return f'The virtual leg {leg_name!r} has no summand labels'
    labels_L = W.get_leg('wL').summand_labels
    labels_R = W.get_leg('wR').summand_labels
    Id = _identity_cell(W)
    others_wL = [i for i, l in enumerate(labels_L) if l not in [IdL, IdR]]
    others_wR = [i for i, l in enumerate(labels_R) if l not in [IdL, IdR]]

    def vanishes(rows, cols):
        if len(rows) == 0 or len(cols) == 0:
            return True  # nothing to check
        return lasy.norm(lasy.tensor_subgrid(W, rows, cols, 'wL', 'wR')).to_numpy() == 0

    def is_identity(label):
        return lasy.almost_equal(lasy.tensor_grid_cell(W, label, label, 'wL', 'wR'), Id)

    if left_boundary:
        if labels_L != [IdL]:
            return f'The left leg of a left boundary tensor needs the single summand label {IdL!r}'
        if not all(l in labels_R for l in (IdL, IdR)):
            return f'The right leg needs the summand labels {IdL!r} and {IdR!r}'
        if not is_identity(IdL):
            return f'The {IdL!r}-{IdL!r} cell is not the identity'
        return None
    if right_boundary:
        if not all(l in labels_L for l in (IdL, IdR)):
            return f'The left leg needs the summand labels {IdL!r} and {IdR!r}'
        if labels_R != [IdR]:
            return f'The right leg of a right boundary tensor needs the single summand label {IdR!r}'
        if not is_identity(IdR):
            return f'The {IdR!r}-{IdR!r} cell is not the identity'
        return None
    if not all(l in labels for l in (IdL, IdR) for labels in (labels_L, labels_R)):
        return f'Both virtual legs need the summand labels {IdL!r} and {IdR!r}'
    if not is_identity(IdL):
        return f'The {IdL!r}-{IdL!r} cell is not the identity'
    if not vanishes(others_wL, [IdL]):
        return f'There are nonzero entries below the {IdL!r}-{IdL!r} cell (in the column {IdL!r})'
    if not vanishes([IdR], [IdL]):
        return f'The {IdR!r}-{IdL!r} cell is nonzero'
    if not vanishes([IdR], others_wR):
        return f'There are nonzero entries left of the {IdR!r}-{IdR!r} cell (in the row {IdR!r})'
    if not is_identity(IdR):
        return f'The {IdR!r}-{IdR!r} cell is not the identity'
    return None


def _W_has_upper_triangular_structure(
    W: lasy.Tensor,
    IdL='IdL',
    IdR='IdR',
    left_boundary: bool = False,
    right_boundary: bool = False,
) -> bool:
    """Whether `W` has the structure described in :func:`partition_W`; same conditions, but no raise."""
    return _upper_triangular_violation(W, IdL, IdR, left_boundary, right_boundary) is None


def partition_W(
    W: lasy.Tensor,
    IdL='IdL',
    IdR='IdR',
    Id_summand_label='Id',
    left_boundary: bool = False,
    right_boundary: bool = False,
) -> tuple[lasy.Tensor | None, lasy.Tensor | None, lasy.Tensor | None, lasy.Tensor, lasy.Tensor]:
    """Assume an MPO tensor of the usual upper-block-triangular form and extract its blocks.

    We assume that as a matrix of the summand_labels ``['IdL', *others, 'IdR']``, the
    tensor `W` has the following grid structure on legs ``wL, wR``::

        |        [[1  C  D]
        |   W  =  [0  A  B]
        |         [0  0  1]]

    Or at a finite boundary::

        |                                                    [[D]]
        |   W_left =  [[1  C  D]        ;        W_right  =  [[B]]
        |                                                    [[1]]

    We verify that structure and extract the grid cells ``A, B, C, D``.

    Parameters
    ----------
    W : :class:`lasyten.Tensor`
        The MPO tensor with legs ``wL, p, wR, p*`` and summand labels on ``wL, wR``.
    IdL, IdR : str
        The summand labels of the first and last row/column.
    Id_summand_label : str
        Unused.
    left_boundary, right_boundary : bool
        Whether `W` is the first / last tensor of a finite MPO.

    Returns
    -------
    A, B, C, D: :class:`lasyten.Tensor` | None
        The subgrids of W. Blocks without entries (at a boundary, or if there are no summands
        besides `IdL` and `IdR` on the relevant virtual leg, e.g. for only on-site terms) are ``None``.
    Id: :class:`lasyten.Tensor`
        The identity cell, as a 4-leg Tensor

    Raises
    ------
    ValueError
        If `W` does not have the structure above (e.g. a rescaled first tensor, nonzero entries
        below the diagonal blocks or missing summand labels).

    """
    violation = _upper_triangular_violation(W, IdL, IdR, left_boundary, right_boundary)
    if violation is not None:
        raise ValueError(f'partition_W: the tensor does not have the upper-block-triangular structure: {violation}.')
    Id = _identity_cell(W)
    others_wL = [i for i, l in enumerate(W.get_leg('wL').summand_labels) if l not in [IdL, IdR]]
    others_wR = [i for i, l in enumerate(W.get_leg('wR').summand_labels) if l not in [IdL, IdR]]

    def subgrid(rows, cols):
        if len(rows) == 0 or len(cols) == 0:
            return None
        return lasy.tensor_subgrid(W, rows, cols, 'wL', 'wR')

    if left_boundary:
        C = subgrid([IdL], others_wR)
        D = subgrid([IdL], [IdR])
        return None, None, C, D, Id

    if right_boundary:
        D = subgrid([IdL], [IdR])
        B = subgrid(others_wL, [IdR])
        return None, B, None, D, Id

    # remaining case: bulk tensor
    C = subgrid([IdL], others_wR)
    D = subgrid([IdL], [IdR])
    A = subgrid(others_wL, others_wR)
    B = subgrid(others_wL, [IdR])
    return A, B, C, D, Id


def _show_W_grid(W: lasy.SymmetricTensor, wL='wL', wR='wR'):
    """Helper for :meth:`MPO.show_W_grid`."""
    assert W.codomain_labels[0] == wL  # assumption for checking vs Id below
    assert W.domain_labels[-1] == wR  # assumption for checking vs Id below
    wL_labels = W.get_leg(wL).summand_labels
    wR_labels = W.get_leg(wR).summand_labels
    assert None not in wL_labels
    assert None not in wR_labels

    info_grid = np.full((len(wL_labels), len(wR_labels)), '  ', dtype='<U2')
    for i, labelL in enumerate(wL_labels):
        for j, labelR in enumerate(wR_labels):
            cell = lasy.tensor_grid_cell(W, labelL, labelR, wL, wR)
            cell_norm = lasy.norm(cell)
            if cell_norm < 1e-14:
                info_grid[i, j] = '  '
                continue

            # check overlap with identity
            if not W.symmetry.has_symmetric_braid:
                raise NotImplementedError  # should check vs "over Id" *and* "under Id"

            braided = lasy.move_leg(cell, wL, codomain_pos=-1)
            if braided.codomain == braided.domain:
                id_ov = lasy.trace(braided)
                id_norm = lasy.sqrt(cell.domain.dim)
                if abs(abs(id_ov) - id_norm * cell_norm) < 1e-14:
                    if abs(id_ov - id_norm**2) < 1e-14:
                        # exactly identity
                        info_grid[i, j] = 'Id'
                    else:
                        # multiple of identity
                        info_grid[i, j] = '~I'
                    continue

            # no special case:
            info_grid[i, j] = '**'

    row_labels = [str(label) for label in wL_labels]
    column_labels = [str(label) for label in wR_labels]

    row_symbols = [label if label in ('IdL', 'IdR') else str(index) for index, label in enumerate(row_labels)]
    column_symbols = [label if label in ('IdL', 'IdR') else str(index) for index, label in enumerate(column_labels)]
    row_label_width = max(map(len, row_symbols))
    column_width = max(3, max(max(np.max(np.char.str_len(info_grid)), len(symbol)) for symbol in column_symbols))
    full_label_width = max(9, max(map(len, row_labels)))

    header = (
        ' ' * row_label_width
        + ' || '
        + ' | '.join(symbol.center(column_width) for symbol in column_symbols)
        + ' || '
        + 'row label'.ljust(full_label_width)
    )
    divider = (
        '=' * row_label_width
        + '=++='
        + '=+='.join('=' * column_width for _ in column_labels)
        + '=++='
        + '=' * full_label_width
    )
    row_divider = (
        '-' * row_label_width
        + '-++-'
        + '-+-'.join('-' * column_width for _ in column_labels)
        + '-++-'
        + '-' * full_label_width
    )
    rows = []
    for row_number, symbol in enumerate(row_symbols):
        rows.append(
            symbol.rjust(row_label_width)
            + ' || '
            + ' | '.join(
                info_grid[row_number, column_index].center(column_width) for column_index in range(len(column_labels))
            )
            + ' || '
            + row_labels[row_number].ljust(full_label_width)
        )
        if row_number < len(row_labels) - 1:
            rows.append(row_divider)

    wrapped_column_labels = []
    for label in column_labels:
        compact_width = column_width + 2 if len(label) > 2 * column_width else column_width
        wrapped_column_labels.append(
            [label[offset : offset + compact_width] for offset in range(0, len(label), compact_width)] or ['']
        )
    rows.append(row_divider)
    for line_number in range(max(map(len, wrapped_column_labels))):
        label_fields = []
        for label_lines in wrapped_column_labels:
            label = label_lines[line_number] if line_number < len(label_lines) else ''
            if len(label_lines[0]) > column_width:
                label_fields.append(label.ljust(column_width + 2))
            else:
                label_fields.append(' ' + label.ljust(column_width) + ' ')
        rows.append(' ' * row_label_width + ' ||' + '|'.join(label_fields) + '||')

    return '\n'.join([header, divider, *rows])
