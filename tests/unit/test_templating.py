from datetime import UTC, datetime, timedelta

import pytest

from clipmind.web.templating import expires_in, hours_word


@pytest.mark.parametrize(
    ("n", "word"),
    [(1, "godzinę"), (2, "godziny"), (4, "godziny"), (5, "godzin"), (12, "godzin"),
     (14, "godzin"), (22, "godziny"), (23, "godziny"), (25, "godzin"), (71, "godzin")],
)  # fmt: skip
def test_polish_plural_of_hours(n: int, word: str) -> None:
    assert hours_word(n) == word


def test_expires_in_text() -> None:
    now = datetime.now(UTC)
    assert expires_in(now + timedelta(minutes=30)) == "mniej niż godzinę"
    assert expires_in(now + timedelta(hours=23, minutes=59)) == "23 godziny"
    assert expires_in(None) == ""
