r"""The Schwinger Model for 1+1D QED.

Formulated in a staggered Kogut-Susskind fermion formation :cite:`banks1976`.

This model provides a framework for studying fermion confinement
and strong interaction dynamics in a lattice gauge theory.
"""
# Copyright (C) TeNPy Developers, Apache license

import numpy as np

from ..networks.site import SpinHalfSite
from .model import CouplingMPOModel

__all__ = ['SchwingerModel']


class SchwingerModel(CouplingMPOModel):
    r"""The Schwinger Model for 1+1D QED, formulated on a finite chain of spin-1/2 sites.

    The Hamiltonian reads:

    .. math ::

        H = x \sum_{n=0}^{N-2} [\sigma_n^+  \sigma_{n+1}^- + \sigma_n^- \sigma_{n+1}^+]
            + \frac{\mu}{2} \sum_{n=0}^{N-1} [1 + (-1)^n \sigma_n^z]
            + \sum_{n=0}^{N-2} \left[ l + \frac{1}{2} \sum_{k=0}^n ((-1)^k + \sigma_k^z) \right]^2
            - E_\texttt{offset}

    where we have added a constant energy offset that is not part of the original Hamiltonian.
    It is chosen such that after expansion of the terms (see notes below) we
    have no constant term left. It is available as :attr:`E_offset` if you need to recover
    absolute energies of the original Hamiltonian.

    Given a lattice spacing :math:`a`, coupling :math:`g`, background electric field :math:`l`, and
    fermion mass :math:`m`, the dimensionless parameters can be expressed as:

    .. math ::

        x = \frac{1}{a^2 g^2} \qquad
        \mu = \frac{2m}{g^2 a}

    .. warning ::
        The Hamiltonian includes (almost) all-to-all couplings via the electric field term
        (bracket squared), which makes the MPO bond dimension grow with system size

    .. note ::
        The model as given above only makes sense on a finite chain.
        For approaches to 1+1D QED on an infinite chain, see :arxiv:`1312.6654`, which studies a
        different lattice model, retaining the gauge degrees of freedom explicitly.

    Parameters
    ----------
    model_params : dict | :class:`~tenpy.tools.params.Config`
        Parameters for the model. See :cfg:config:`SchwingerModel` below.

    Options
    -------
    .. cfg:config :: SchwingerModel
        :include: CouplingMPOModel

        conserve : 'best' | 'Sz' | 'parity' | None
            What should be conserved. Defaults to ``'best'``, which maps
            to ``'Sz'``, which corresponds to conservation of total
            fermion number relative to the staggered vacuum.
            See :class:`~tenpy.networks.site.SpinHalfSite`.
        sort_charge : bool
            Whether to sort by charges of physical legs. Defaults to ``True``.
        x, mu, l : float | array
            Coupling as defined for the Hamiltonian above.
            By default, all couplings are zero.

    Notes
    -----
    The default couplings are:

    >>> model = tenpy.models.schwinger.SchwingerModel({})
    >>> for name in ['x', 'mu', 'l']:
    ...     print(f'{name} : {model.options[name]}')
    x : 0.0
    mu : 0.0
    l : 0.0

    For implementation purposes, the Hamiltonian is rewritten as

    .. math ::
        H = \sum_{n=0}^{N-2} x [\sigma_n^+  \sigma_{n+1}^- + \sigma_n^- \sigma_{n+1}^+]
            + \sum_{n=0}^{N-2} \sum_{d=1}^{N-1-n} v_{n,d} \sigma_n^z \sigma_{n+d}^z
            + \sum_{n=0}^{N-1} h_n \sigma_n^z

    where

    .. math ::
        h_n &= \frac{\mu}{2}(1 - 2p_n) + l(N - 1 - n) + \frac{N - n - p_N - p_n}{4}, \\
        v_{n,d} &= \frac{N - 1 - n - d}{2}, \\
        E_\texttt{offset} &= \frac{\mu N}{2} + (N - 1)l^2
            + \frac{N - p_N}{2}\left(l + \frac{1}{4}\right)
            + \frac{N(N - 1)}{8}.

    where we write :math:`p_j = \delta_{j,\mathrm{odd}} = j \bmod 2` for the parity of an index `j`.

    """

    default_lattice = 'Chain'
    force_default_lattice = True
    coupling_defaults = dict(x=0.0, mu=0.0, l=0.0)

    def init_sites(self, model_params):
        """Define the local Hilbert space and operators; required by :class:`CouplingMPOModel`.

        Parameters
        ----------
        model_params : dict
            The model parameters given to ``__init__``.

        Returns
        -------
        sites : (tuple of) :class:`~tenpy.networks.site.Site`
            The local sites of the lattice, defining the local basis states and operators.

        """
        sort_charge = model_params.get('sort_charge', True, bool)
        conserve = model_params.get('conserve', 'best', str)
        if conserve == 'best':
            conserve = 'Sz'
        return SpinHalfSite(conserve=conserve, sort_charge=sort_charge)  # use predefined Site

    def init_terms(self, model_params):
        """Add the onsite and coupling terms to the model to build the Hamiltonian."""
        if self.lat.boundary_conditions != ['open']:
            raise ValueError('SchwingerModel is only defined for open boundary conditions.')

        # Read out parameters
        x = model_params.get('x', expect_type='real')
        mu = model_params.get('mu', expect_type='real')
        ell = model_params.get('l', expect_type='real')

        N = self.lat.N_sites
        p_N = N % 2
        n = np.arange(N)
        p_n = n % 2
        h_n = 0.5 * mu * (1 - 2 * p_n) + ell * (N - 1 - n) + (N - n - p_N - p_n) / 4
        u1 = u2 = u = 0  # chain -> 1-site unit cell -> all allowed u are 0

        self.E_offset = mu * N / 2 + (N - 1) * ell**2 + 0.5 * (N - p_N) * (ell + 0.25) + N * (N - 1) / 8
        self.add_coupling(x, 0, 'Sp', u2, 'Sm', dx=1, plus_hc=True)
        for dx in range(1, N):
            num_terms = N - dx
            v_nd = 0.5 * (N - 1 - n[:num_terms] - dx)
            self.add_coupling(v_nd, u1, 'Sigmaz', u2, 'Sigmaz', dx)
        self.add_onsite(h_n, u, 'Sigmaz')
