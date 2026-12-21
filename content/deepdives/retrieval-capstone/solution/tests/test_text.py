from desk import text as T


def test_redact_removes_every_pii_kind():
    raw = ("Mail jane.doe@example.com or call +1 (415) 555-0134; card 4111 1111 1111 1111, "
           "SSN 123-45-6789, see https://internal.example.com/t/1")
    clean, counts = T.redact(raw)
    for kind in ("EMAIL", "PHONE", "CARD", "SSN", "URL"):
        assert counts.get(kind, 0) >= 1, kind
        assert f"[{kind}]" in clean
    assert "jane.doe" not in clean and "4111" not in clean and "123-45-6789" not in clean


def test_redact_keeps_ordinary_numbers():
    clean, counts = T.redact("The retry runs on days 1, 3 and 5 and the file limit is 2 GB.")
    assert counts == {}
    assert "2 GB" in clean


def test_normalize_folds_typographic_characters():
    assert T.normalize("Türkiye\u2019s \u201cquoted\u201d \u2014 dash\u00a0here") == 'Türkiye\'s "quoted" - dash here'


def test_sentence_offsets_round_trip():
    text = "One charge is wrong. The second one is fine!  Is it?\nNew line."
    for sentence, a, b in T.sentences(text):
        assert text[a:b] == sentence
    assert len(T.sentences(text)) == 4


def test_tokens_drop_stopwords_and_stem_variants_meet():
    assert T.tokens("The charges are duplicated on the invoice") == ["charges", "duplicated", "invoice"]
    assert T.stems(["charging", "charges"]) == ["charg", "charg"]


def test_word_overlap_is_bounded():
    assert T.word_overlap("refund not received", "the refund arrived") > 0.4
    assert T.word_overlap("refund not received", "sync is slow") == 0.0


def test_spellfix_repairs_typos_against_the_vocabulary():
    vocab = {"duplicate", "charge", "invoice", "chunk"}
    assert T.spellfix("dupliacte charge on invoce", vocab) == "duplicate charge on invoice"
    assert T.spellfix("already known words", vocab) == "already known words"
