"""Demo videos: FOSDEM 2025 lightning talks from the official archive (CC BY 2.0 BE).

Only files from the conference's own archive are imported (``ALLOWED_PREFIXES``); nothing is
downloaded from YouTube or other video platforms. Title, speaker, licence and source are
shown next to every sample.
"""

from dataclasses import dataclass

LICENSE = "CC BY 2.0 BE"
LICENSE_URL = "https://creativecommons.org/licenses/by/2.0/be/deed.en"
ALLOWED_PREFIXES = ("https://video.fosdem.org/",)


@dataclass(frozen=True)
class Sample:
    slug: str
    title: str
    speaker: str
    file_url: str
    page_url: str

    @property
    def attribution(self) -> str:
        return f"{self.speaker}, FOSDEM 2025"


SAMPLES: tuple[Sample, ...] = (
    Sample(
        "fosdem25-typed-html",
        "Typed HTML in my Python?",
        "Athena Wolfskämpf",
        "https://video.fosdem.org/2025/h2215/fosdem-2025-6595-typed-html-in-my-python-.mp4",
        "https://archive.fosdem.org/2025/schedule/event/fosdem-2025-6595-typed-html-in-my-python-/",
    ),
    Sample(
        "fosdem25-killer-readme",
        "How to Write a Killer README",
        "Emily Omier",
        "https://video.fosdem.org/2025/h2215/fosdem-2025-4990-how-to-write-a-killer-readme.mp4",
        "https://archive.fosdem.org/2025/schedule/event/fosdem-2025-4990-how-to-write-a-killer-readme/",
    ),
    Sample(
        "fosdem25-bots",
        "Bamboozling badly behaving bots",
        "Ryan Lee",
        "https://video.fosdem.org/2025/h2215/fosdem-2025-4933-bamboozling-badly-behaving-bots.mp4",
        "https://archive.fosdem.org/2025/schedule/event/fosdem-2025-4933-bamboozling-badly-behaving-bots/",
    ),
    Sample(
        "fosdem25-poppler",
        "Poppler – the PDF rendering library",
        "Albert Astals Cid",
        "https://video.fosdem.org/2025/h2215/fosdem-2025-6000-poppler-the-pdf-rendering-library.mp4",
        "https://archive.fosdem.org/2025/schedule/event/fosdem-2025-6000-poppler-the-pdf-rendering-library/",
    ),
)


def is_allowed(url: str) -> bool:
    return url.startswith(ALLOWED_PREFIXES)
