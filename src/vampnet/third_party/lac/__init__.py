"""Vendored LAC codec (https://github.com/hugofloresgarcia/lac, MIT licence, (c) Descript).

Only the model + quantizer are vendored (no training losses/optimizers). Import paths were
made relative; the code is otherwise unchanged.
"""

from .model.lac import LAC

__all__ = ["LAC"]
