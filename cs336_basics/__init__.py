import importlib.metadata

__version__ = importlib.metadata.version("cs336_basics")

from .bpe_trainer import BpeTrainer
from .tokenizer import Tokenizer
