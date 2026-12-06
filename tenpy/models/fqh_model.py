"""Fractional quantum Hall model on a cylinder (symmetric gauge)"""

from .model import ModelBuilder


class FQHModel(ModelBuilder):
    def init_sites(self, model_params):
        pass

    def init_couplings(self, model_params):
        pass

    def init_terms(self, model_params):
        pass


class FQHChain(FQHModel):
    pass
