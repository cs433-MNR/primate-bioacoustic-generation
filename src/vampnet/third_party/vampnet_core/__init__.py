"""Vendored VampNet model code (https://github.com/hugofloresgarcia/vampnet, MIT licence).

Only the model definition is vendored (transformer, layers, activations, masking helpers) so
that VampNet's hard pins (torch==2.4.1, numpy==1.23, wavebeat, gradio, ...) don't have to be
installed next to this project. The original files are unchanged apart from import paths.
"""

from .transformer import VampNet

__all__ = ["VampNet"]
