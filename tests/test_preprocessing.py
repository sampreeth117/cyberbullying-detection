"""Unit tests for NLP text preprocessing."""

from src.preprocessing import clean_corpus, clean_text


def test_clean_text_removes_urls_mentions_and_punctuation():
    raw = "Hey @user123 check https://example.com/test!! #StopBullying 123"
    result = clean_text(raw)
    assert "https" not in result
    assert "user123" not in result
    assert "stopbullying" in result
    assert "123" not in result


def test_clean_text_preserves_negations():
    raw = "You are not welcome here and never will be"
    result = clean_text(raw)
    assert "not" in result
    assert "never" in result


def test_clean_text_expands_slang_abbreviations():
    assert "kill" in clean_text("kys")
    assert "shut" in clean_text("stfu")
    assert "trash" in clean_text("u r a pos")


def test_clean_text_handles_empty_and_non_string():
    assert clean_text("") == ""
    assert clean_text("   ") == ""
    assert clean_text(None) == ""  # type: ignore[arg-type]


def test_clean_corpus_batch():
    texts = ["Hello @alice!", "Visit www.test.org now"]
    cleaned = clean_corpus(texts)
    assert len(cleaned) == 2
    assert cleaned[0] == "hello"
    assert "visit" in cleaned[1]
