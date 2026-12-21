import pytest
import torch

from tinylm.data import load_stories
from tinylm.model import Config, GPT
from tinylm.tokenizer import BPETokenizer


@pytest.fixture(scope="session")
def stories():
    return load_stories()


@pytest.fixture(scope="session")
def tok(stories):
    return BPETokenizer.train("\n\n".join(stories[:8]), 300)


@pytest.fixture
def cfg(tok):
    return Config(vocab_size=tok.vocab_size, n_layer=2, n_head=4, n_kv_head=2,
                  d_model=32, max_seq=64)


@pytest.fixture
def model(cfg):
    torch.manual_seed(0)
    return GPT(cfg)
