r"""Implementation of the Schwinger Model (1+1D QED)

Formulated in a staggered Kogut-Susskind fermion formation :cite:`banks1976`.

This model provides a framework for studying fermion confinement
and strong interaction dynamics in a lattice gauge theory.
"""
# Copyright (C) TeNPy Developers, Apache license

from .model import CouplingMPOModel
from ..networks.site import SpinHalfSite

__all__ = ['SchwingerModel']

class SchwingerModel(CouplingMPOModel):
    r"""The Hamiltonian reads:

    .. math ::

        H = x \sum_{n=0}^{N-2} [\sigma_n^+  \sigma_{n+1}^- + \sigma_n^- \sigma_{n+1}^+]
            + \frac{\mu}{2} \sum_{n=0}^{N-1} [1 + (-1)^n \sigma_n^z]
            + \sum_{n=0}^{N-2} \left[ l + \frac{1}{2} \sum_{k=0}^n ((-1)^k + \sigma_k^z) \right]^2

    Given a lattice spacing :math:`a`, coupling :math:`g`, background electric field :math:`l`, and
    fermion mass :math:`m`, the dimensionless parameters can be expressed as:

    .. math ::

        x = \frac{1}{a^2 g^2} \qquad
        \mu = \frac{2m}{g^2 a}

    Parameters
    ----------
    model_params : dict | :class:`~tenpy.tools.params.Config`
        Parameters for the model. See :cfg:config:`SchwingerModel` below.

    Options
    -------
    .. cfg:config :: SchwingerModel
        :include: CouplingMPOModel

        L : int
            Length of the chain.

        conserve : 'best' | 'Sz' | 'parity' | None
            What should be conserved. Defaults to ``'best'``, which maps
            to ``'Sz'``, which corresponds to conservation of total
            fermion number relative to the staggered vacuum.
            See :class:`~tenpy.networks.site.SpinHalfSite`.

        sort_charge : bool
            Whether to sort by charges of physical legs. Defaults to ``True``.

        x : float | array
            Dimensionless hopping coupling.

        mu : float | array
            Dimensionless fermion mass.

        l : float | array
            Background electric field.

    """

    default_lattice = 'Chain'
    force_default_lattice = True

    coupling_defaults = dict(x=1.0, mu=0.0, l=0.0)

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

    def init_terms(self, model_params: dict):
        """Add the onsite and coupling terms to the model to build the Hamiltonian."""
        # Read out parameters
        x = model_params.get('x', expect_type='real_or_array')
        mu = model_params.get('mu', expect_type='real_or_array')
        l = model_params.get('l', expect_type='real_or_array')

        N = self.lat.N_sites

        # Note: all Sz are multiplied by 2 because Sz = \sigma_z / 2

        # Hopping term:
        #   x \sum_{n=0}^{N-2} [\sigma_n^+  \sigma_{n+1}^- + \sigma_n^- \sigma_{n+1}^+]
        for u1, u2, dx in self.lat.pairs['nearest_neighbors']:
            self.add_coupling(x, u1, 'Sp', u2, 'Sm', dx, plus_hc=True)

        # Staggered mass non-constant term:
        #   \frac{\mu}{2} \sum_{n=0}^{N-1} (-1)^n \sigma_n^z
        for n in range(N):
            self.add_onsite_term(mu * (-1) ** n, n, 'Sz')

        # Electric field term, non-constant part:
        #   \sum_{n=0}^{N-2} [l + \frac{1}{2} \sum_{k=0}^n ((-1)^k + \sigma_k^z)]^2
        for n in range(N - 1):  # Sum from 0 to N-2 inclusive
            for k in range(n + 1):  # Sum from 0 to n inclusive
                self.add_onsite_term(2 * l, k, 'Sz')
                # Square sum term
                self.add_onsite_term((-1) ** k, k, 'Sz')
                for m in range(k + 1, n + 1):
                    self.add_onsite_term((-1) ** k, m, 'Sz')
                    self.add_onsite_term((-1) ** m, k, 'Sz')
                    self.add_coupling_term(2, k, m, 'Sz', 'Sz')

        # Background field and other constant terms
        # Could be solved analytically to improve performance
        c = 0
        for n in range(N):
            c += mu * 0.5
        for n in range(N - 1):  # Sum from 0 to N-2 inclusive
            c += l**2
            for k in range(n + 1):  # Sum from 0 to n inclusive
                c += l * (-1) ** k
                # Square sum term
                c += 0.5
                for m in range(k + 1, n + 1):
                    c += 0.5 * (-1) ** (k + m)
        self.add_onsite_term(c, 0, 'Id')
