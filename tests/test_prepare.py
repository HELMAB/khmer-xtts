"""How numbers are read out. When you hear one read wrong, add it here first, then fix prepare.py."""
import pytest

from khmer_tts.prepare import prepare_text, to_speech


@pytest.mark.parametrize("shown, spoken", [
    # whole numbers and thousands: . and , both separate groups of three
    ("២៩", "ម្ភៃប្រាំបួន"),
    ("២០១២", "ពីរពាន់ដប់ពីរ"),
    ("625,000", "ប្រាំមួយរយម្ភៃប្រាំពាន់"),
    ("២៥.០០០", "ម្ភៃប្រាំពាន់"),
    ("1.250.000", "មួយលានពីររយហាសិបពាន់"),
    # decimals
    ("21,46", "ម្ភៃមួយក្បៀសសែសិបប្រាំមួយ"),
    ("0,125", "សូន្យក្បៀសមួយរយម្ភៃប្រាំ"),
    ("1,250.50", "មួយពាន់ពីររយហាសិបក្បៀសហាសិប"),
    ("1.250,50", "មួយពាន់ពីររយហាសិបក្បៀសហាសិប"),
    # percentages: 3.125% is a rate, not three thousand
    ("50%", "ហាសិបភាគរយ"),
    ("3.125%", "បីក្បៀសមួយរយម្ភៃប្រាំភាគរយ"),
    ("1,250%", "មួយពាន់ពីររយហាសិបភាគរយ"),
    # money
    ("$5", "ប្រាំដុល្លារ"),
    ("$5 លាន", "ប្រាំលានដុល្លារ"),
    ("$1,250.50", "មួយពាន់ពីររយហាសិបក្បៀសហាសិបដុល្លារ"),
    # dates, ranges, phone numbers
    ("18/11/2026", "ថ្ងៃទីដប់ប្រាំបី ខែវិច្ឆិកា ឆ្នាំពីរពាន់ម្ភៃប្រាំមួយ"),
    ("2020-2025", "ពីរពាន់ម្ភៃ ដល់ ពីរពាន់ម្ភៃប្រាំ"),
    ("012345678", "សូន្យមួយពីរបីបួនប្រាំប្រាំមួយប្រាំពីរប្រាំបី"),
])
def test_numbers(shown, spoken):
    assert to_speech(shown) == spoken


@pytest.mark.parametrize("shown, spoken", [
    ("ម៉ោង ៤:៣០", "ម៉ោង បួន និងសាមសិបនាទី"),
    ("ម៉ោង ៤.៣០", "ម៉ោង បួន និងសាមសិបនាទី"),
    ("ម៉ោងផ្សាយៈ ៤.០០ - ២២.០០", "ម៉ោងផ្សាយៈ បួន ដល់ ម្ភៃពីរ"),
    ("ម៉ោង ៤.៣០ ដល់ ៦.០០", "ម៉ោង បួន និងសាមសិបនាទី ដល់ ប្រាំមួយ"),
    # not clock times: a duration followed by a price, a price after ម៉ោង, an impossible hour
    ("៨ ម៉ោង 4.50 ដុល្លារ", "ប្រាំបី ម៉ោង បួនក្បៀសហាសិប ដុល្លារ"),
    ("ម៉ោងនេះ ៤.៥០ ដុល្លារ", "ម៉ោងនេះ បួនក្បៀសហាសិប ដុល្លារ"),
    ("ម៉ោង 25.30", "ម៉ោង ម្ភៃប្រាំក្បៀសសាមសិប"),
])
def test_clock_times(shown, spoken):
    assert to_speech(shown) == spoken


@pytest.mark.parametrize("shown, spoken", [
    ("៣. អាហារ", "ចំណុចទីបី អាហារ"),
    ("៣.អាហារ", "ចំណុចទីបី អាហារ"),
    ("3) អាហារ", "ចំណុចទីបី អាហារ"),
    ("3.5% ក្នុងឆ្នាំនេះ", "បីក្បៀសប្រាំភាគរយ ក្នុងឆ្នាំនេះ"),  # a line can start with a decimal
])
def test_list_numbers(shown, spoken):
    assert to_speech(shown) == spoken


def test_captions_keep_the_digits_and_match_the_lines():
    p = prepare_text("តម្លៃ ២៥.០០០ រៀល។\nប្រភព៖ RFI\nម៉ោងផ្សាយៈ ៤.០០ - ២២.០០")
    assert p.lines == ["តម្លៃ ម្ភៃប្រាំពាន់ រៀល។", "ម៉ោងផ្សាយៈ បួន ដល់ ម្ភៃពីរ"]
    assert p.captions == ["តម្លៃ ២៥.០០០ រៀល", "ម៉ោងផ្សាយៈ ៤.០០ - ២២.០០"]
    assert p.dropped == ["ប្រភព៖ RFI"]
