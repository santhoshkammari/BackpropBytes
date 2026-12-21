from tinylm.tokenizer import BPETokenizer


def test_roundtrip(tok):
    for text in ["Hello, world!", "naive cafe \u2615", "", "\n\n", "\U0001F600 emoji", "  spaces  "]:
        assert tok.decode(tok.encode(text)) == text


def test_vocab_size(tok):
    assert tok.vocab_size == 300


def test_deterministic(stories):
    a = BPETokenizer.train(stories[0], 260)
    b = BPETokenizer.train(stories[0], 260)
    assert a.merges == b.merges


def test_compression(stories, tok):
    text = stories[0]
    assert len(tok.encode(text)) < len(text.encode())


def test_token_bytes_match_decode(tok):
    ids = tok.encode("a story about a cat")
    assert b"".join(tok.token_bytes(i) for i in ids) == b"a story about a cat"
    assert tok.decode(ids) == "a story about a cat"


def test_save_load(tmp_path, tok):
    path = tmp_path / "tok.json"
    tok.save(path)
    other = BPETokenizer.load(path)
    assert other.merges == tok.merges
    assert other.decode(other.encode("round trip")) == "round trip"
