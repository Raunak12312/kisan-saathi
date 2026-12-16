import pytest

from server.hindi import decimal_to_hindi, number_to_hindi, prepare_for_speech, split_sentences


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "शून्य"),
        (7, "सात"),
        (18, "अठारह"),
        (45, "पैंतालीस"),
        (92, "बानवे"),
        (99, "निन्यानवे"),
        (100, "एक सौ"),
        (148, "एक सौ अड़तालीस"),
        (608, "छह सौ आठ"),
        (1000, "एक हज़ार"),
        (2026, "दो हज़ार छब्बीस"),
        (51_517_090, "पाँच करोड़ पंद्रह लाख सत्रह हज़ार नब्बे"),
        (-3, "माइनस तीन"),
    ],
)
def test_number_to_hindi(n: int, words: str) -> None:
    assert number_to_hindi(n) == words


def test_all_numbers_below_100_have_distinct_words() -> None:
    words = [number_to_hindi(i) for i in range(100)]
    assert len(set(words)) == 100


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("6.5", "छह दशमलव पाँच"),
        ("6.55", "छह दशमलव पाँच पाँच"),
        ("1,200", "एक हज़ार दो सौ"),
        ("९२", "बानवे"),  # Devanagari digits
    ],
)
def test_decimal_to_hindi(text: str, words: str) -> None:
    assert decimal_to_hindi(text) == words


def test_prepare_for_speech_spells_numbers_and_units() -> None:
    spoken = prepare_for_speech("नाइट्रोजन 92 mg/kg है, नमी 18% है।")
    assert spoken == "नाइट्रोजन बानवे मिलीग्राम प्रति किलो है, नमी अठारह प्रतिशत है।"


def test_prepare_for_speech_removes_markdown_and_emoji() -> None:
    spoken = prepare_for_speech("**ध्यान दें** 🌾\n- पोटैशियम 608")
    assert "*" not in spoken and "🌾" not in spoken and "-" not in spoken
    assert "छह सौ आठ" in spoken


def test_prepare_for_speech_keeps_identifiers_with_digits_readable() -> None:
    # Numbers glued to letters (IDs) are not converted mid-word.
    assert "A1" in prepare_for_speech("FIELD-A1 ठीक है")


def test_split_sentences() -> None:
    assert split_sentences("पहला वाक्य। दूसरा? तीसरा!") == ["पहला वाक्य।", "दूसरा?", "तीसरा!"]


def test_oblique_case_for_field_names() -> None:
    from server.hindi import oblique

    assert oblique("गन्ने का खेत") == "गन्ने के खेत"
    assert oblique("खेत") == "खेत"
