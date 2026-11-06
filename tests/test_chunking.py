from redactor.chunking import chunk_text


def test_empty_text():
    assert chunk_text("", 10) == []


def test_single_chunk_when_short():
    chunks = chunk_text("one two three", max_words=10)
    assert len(chunks) == 1
    assert chunks[0].text == "one two three"
    assert (chunks[0].start_word, chunks[0].end_word) == (0, 3)


def test_multiple_chunks_count_matches_ceil():
    text = " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(text, max_words=10, overlap=0)
    # ceil(25/10) = 3 chunks
    assert len(chunks) == 3
    assert chunks[0].text.split() == [f"w{i}" for i in range(10)]
    assert chunks[-1].text.split() == [f"w{i}" for i in range(20, 25)]


def test_overlap_shares_words():
    text = " ".join(f"w{i}" for i in range(20))
    chunks = chunk_text(text, max_words=10, overlap=3)
    # step = 7, so chunk starts at 0, 7, 14
    assert chunks[0].start_word == 0
    assert chunks[1].start_word == 7
    # overlap region shared between chunk 0 and chunk 1
    assert "w7" in chunks[0].text and "w7" in chunks[1].text


def test_preserves_original_spacing():
    text = "Dr. Smith   saw\nthe patient"
    chunks = chunk_text(text, max_words=100)
    assert chunks[0].text == text
