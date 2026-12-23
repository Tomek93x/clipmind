# ClipMind

[![CI](https://github.com/Tomek93x/clipmind/actions/workflows/ci.yml/badge.svg)](https://github.com/Tomek93x/clipmind/actions/workflows/ci.yml)

**Filmy, które można przeszukiwać i o które można pytać.** ClipMind koduje wgrany film do
streamingu adaptacyjnego (HLS), spisuje transkrypcję ze znacznikami czasu i przepuszcza ją
przez model językowy: powstają streszczenie, rozdziały, kluczowe momenty i quiz. Film ogląda
się z rozdziałami na osi czasu i transkrypcją, która przewija się razem z obrazem. Można go
przeszukiwać semantycznie (wynikiem jest konkretny moment z klatką) i rozmawiać o nim w czacie
z RAG, który podaje źródła jako klikalne znaczniki czasu.

**Demo:** https://clipmind.tomaszherman.eu. Przycisk „Wypróbuj demo”, bez rejestracji; można
wgrać własny krótki film (dane gości są usuwane po 24 h). Filmy demo to wykłady z FOSDEM 2025
na licencji CC BY 2.0 BE, z podanym autorem i źródłem.

![Strona filmu](docs/screenshots/video.png)

## Co potrafi

- **Wznawialny upload prosto do magazynu:** S3 multipart z podpisanymi URL-ami części.
  Przeglądarka wysyła po 5 MB, trzy części naraz (na wolnym łączu po jednej), z ponowieniami. Po zerwaniu połączenia albo
  zamknięciu karty wysyła tylko brakujące części (`ListParts` + `localStorage`). Aplikacja nie
  przepuszcza bajtów filmu przez siebie.
- **Walidacja w trzech miejscach:**
  - deklarowany rozmiar i typ przed startem;
  - rzeczywisty rozmiar po złożeniu pliku;
  - sygnatura kontenera i `ffprobe` w potoku: format, długość, obrót, audio.

  Limity: gość 5 min / 200 MB, konto demo 15 min.
- **Potok zadań w tle:** każdy etap to osobne zadanie z własnym statusem, licznikiem prób
  i postępem, który widać na żywo (Redis pub/sub → SSE). Działają ponowienia z backoffem,
  ręczne ponowienie etapu i reaper zawieszonych zadań. Dwie kolejki: lekka i ciężka (ffmpeg,
  Whisper; jedno zadanie naraz, twardy limit CPU/RAM).
- **Streaming HLS:**
  - warianty 360p, 720p i 1080p (nigdy powyżej źródła) ze wspólnymi granicami segmentów;
  - miniatura i sprite do podglądu klatki na osi czasu;
  - prywatny bucket: playlisty przepisywane przez API, segmenty jako podpisane, wygasające
    linki.
- **Transkrypcja za abstrakcją dostawcy:** Gemini (audio w częściach po 5 min), lokalny
  faster-whisper na CPU albo `fake` w testach. Z transkrypcji powstają napisy WebVTT.
- **Analiza LLM:** streszczenie, rozdziały z czasami, tagi, kluczowe momenty i quiz
  z wyjaśnieniami. Odpowiedź modelu jest walidowana i przycinana do długości filmu.
- **Odtwarzacz:** hls.js z własnymi kontrolkami:
  - rozdziały jako segmenty paska z podglądem klatki;
  - wybór jakości (Auto/ręcznie), napisy, prędkość, pełny ekran, skróty klawiszowe;
  - transkrypcja zsynchronizowana z obrazem (kliknięcie zdania przewija film), z filtrem.
- **Wyszukiwanie semantyczne** w jednym filmie i we wszystkich: pgvector (HNSW, kosinus) na
  oknach całych zdań. Wynik to moment z klatką i linkiem do tej sekundy. Przełącznik
  `CLIPMIND_SEARCH_MODE=hybrid` dokłada pełny tekst PostgreSQL (`tsvector`, GIN) łączony
  z wektorami przez Reciprocal Rank Fusion. Domyślny tryb wybrała ewaluacja (niżej).
- **Czat o filmie:** strumień tokenów (SSE), RAG po transkrypcji i źródła jako znaczniki czasu.
  Znacznik w odpowiedzi staje się linkiem tylko wtedy, gdy mieści się w pobranym fragmencie.
  **Ochrona przed prompt injection** z treści filmu: separacja danych, neutralizacja,
  oznaczanie podejrzanych fragmentów, usuwanie linków z odpowiedzi.
  **Próg trafności:** gdy żaden fragment nie jest dość podobny do pytania, czat od razu mówi,
  że w tym filmie nie ma o tym mowy, zamiast odpowiadać z przypadkowych fragmentów. Próg
  zmierzono w ewaluacji. Bez modelu językowego (albo gdy model zawiedzie przed odpowiedzią)
  czat pokazuje krótki wstęp i listę najbliższych fragmentów z klikalnymi znacznikami.
- **Tryb agenta w czacie (LangGraph):** model sam wybiera narzędzia przez function calling:
  `search_transcripts` (wyszukiwanie w transkrypcji), `get_segment` (fragment po znaczniku
  czasu) i `generate_quiz` (quiz filmu albo przedziału). Kolejne kroki widać w czacie na żywo.
  Agent ma limit kroków i budżet czasu; po ich wyczerpaniu albo przy błędzie modelu odpowiada
  na podstawie tego, co już zebrał, a gdy nie zebrał nic, wraca do zwykłego RAG. Odpowiedź
  powstaje tą samą drogą co w zwykłym czacie: strumień SSE, ochrona przed linkami i weryfikacja
  znaczników. Domyślnym trybem pozostaje zwykły czat RAG.
- **Biblioteka i udostępnianie:** statusy przetwarzania odświeżane na żywo, link do
  udostępnienia (token) z możliwością wyłączenia, usuwanie filmu z plikami.
- **Interfejs:** HTMX + Tailwind, bez SPA, tryb jasny i ciemny, wersja mobilna, CSP bez
  `unsafe-inline`.

| Czat z RAG: odpowiedź strumieniowa i źródła | Wyszukiwanie momentów we wszystkich filmach |
|---|---|
| ![Czat](docs/screenshots/chat.gif) | ![Wyszukiwanie](docs/screenshots/search.png) |

| Postęp potoku na żywo | Tryb ciemny |
|---|---|
| ![Przetwarzanie](docs/screenshots/processing.png) | ![Ciemny](docs/screenshots/dark.png) |

## Potok przetwarzania

```mermaid
flowchart LR
    U[Przeglądarka<br/>S3 multipart, części po 5 MB] -->|podpisane URL-e| M[(MinIO<br/>prywatny bucket)]
    U -->|complete| API[FastAPI]
    API -->|create_steps + advance| P

    subgraph P[Potok: zadania arq, status i postęp w pipeline_steps]
        direction LR
        probe[probe<br/>sygnatura + ffprobe, limity] --> transcode[transcode<br/>ffmpeg → HLS 360/720/1080p<br/>miniatura, sprite]
        probe --> audio[audio<br/>Opus 16 kHz mono]
        audio --> transcribe[transcribe<br/>Gemini / Whisper]
        transcribe --> analyze[analyze<br/>LLM: streszczenie, rozdziały,<br/>momenty, quiz]
        transcribe --> embed[embed<br/>okna zdań → pgvector]
    end

    P -->|Redis pub/sub| SSE[SSE: postęp na żywo]
    transcode --> HLS[Playlisty przepisywane przez API<br/>segmenty: presigned GET 2 h]
    embed --> RAG[Wyszukiwanie i czat RAG]

    classDef heavy fill:#fde7d7,stroke:#c2410c,color:#7c2d12
    class transcode,transcribe heavy
```

Na pomarańczowo zaznaczone są etapy kolejki ciężkiej (Whisper tylko przy transkrypcji lokalnej).
Transkod i ścieżka AI biegną równolegle: film można oglądać, gdy skończy się `transcode`, a błąd
etapu AI nie ukrywa filmu. Ten sam diagram z opisem każdego etapu jest w aplikacji na stronie
„Jak to działa”.

## Decyzje techniczne

**HLS zamiast progresywnego MP4.** Progresywne MP4 to jeden plik w jednej jakości: telefon na
słabym łączu pobiera 1080p albo nie dostaje nic, a skok do 12. minuty wymaga range requestów
i dobrze ułożonego `moov`. HLS daje:
- adaptację jakości w trakcie oglądania;
- start po pierwszym 6-sekundowym segmencie;
- tanie przeskoki, kluczowe tutaj, bo cała aplikacja polega na skakaniu do momentów
  (rozdziały, wyniki wyszukiwania, źródła w czacie).

Koszt to transkod i wiele małych plików. Rozwiązuje go kolejka ciężka z limitem zasobów,
a jedno wywołanie ffmpeg koduje wszystkie warianty ze wspólnymi klatkami kluczowymi co 2 s.

**Gemini czy Whisper: oba, za abstrakcją.**

| | Gemini | faster-whisper (CPU) |
|---|---|---|
| Koszt | płatny za token | darmowy |
| Prywatność | dźwięk trafia do Google; strona prywatności o tym informuje | dźwięk nie opuszcza serwera |
| Szybkość | ok. 1 min na 15-minutowy film, niezależnie od CPU | kilka minut na 2 CPU; zajmuje kolejkę ciężką |
| Jakość | lepsza interpunkcja i nazwy własne | wystarczająca (model `base`) |
| Zależność | limity API | brak |

Tryb `auto` wybiera Gemini, gdy jest klucz, a bez klucza Whisper. Demo działa więc w pełni
także bez zewnętrznego API. Testy zawsze używają dostawcy `fake`, bez sieci.

**SSE zamiast WebSocketu.** Zarówno postęp potoku, jak i odpowiedź czatu płyną w jedną stronę:
z serwera do przeglądarki. SSE to zwykłe HTTP:
- przechodzi przez Traefika bez konfiguracji;
- korzysta z ciasteczka sesji i nagłówka CSRF jak reszta API;
- `EventSource` sam się wznawia po zerwaniu.

Pytanie w czacie to zwykły `POST`, którego odpowiedź jest strumieniem SSE czytanym przez
`fetch`. WebSocket dodałby stan połączenia, własny protokół i osobną ścieżkę uwierzytelnienia,
a dwukierunkowość nic by tu nie dała.

**Wyszukiwanie hybrydowe za przełącznikiem, domyślnie same wektory.** Hybryda działa jak w
JobRadarze: pełny tekst PostgreSQL plus pgvector, połączone przez RRF w jednym zapytaniu SQL.
Do pełnego tekstu trafiają tylko słowa rzadkie w przeszukiwanych fragmentach, bo
`ts_rank_cd` nie zna IDF. Mimo to ewaluacja nie pokazała przewagi hybrydy nad samymi
embeddingami Gemini. Domyślny tryb wynika z pomiaru, nie z intuicji, a szczegóły są w
[docs/evaluation.md](docs/evaluation.md).

**Agent jako graf LangGraph, odpowiedź poza pętlą narzędzi.** Graf ma trzy węzły:
`plan` (krok modelu z narzędziami), `tools` (wykonanie wywołań) i `respond` (strumień
odpowiedzi). Pętla `plan ⇄ tools` tylko zbiera materiał, a odpowiedź pisze ostatni węzeł z tym
samym promptem i tymi samymi zabezpieczeniami co zwykły czat. Dzięki temu znaczniki czasu w
odpowiedzi agenta da się zweryfikować dokładnie tak samo, a tryb agenta nie wymaga drugiej
ścieżki bezpieczeństwa. Narzędzia działają na wywołaniach funkcji Gemini przez REST, bez
LangChaina: z LangGrapha biorę tylko graf stanów i strumień zdarzeń. Odpowiedzi modelu wracają
do niego w niezmienionej postaci, bo Gemini 3 wymaga odesłania sygnatur myślenia.

**S3 multipart zamiast tus.** tus wymaga serwera przyjmującego bajty. Przy multipart bajty idą
od razu do MinIO, a API tylko podpisuje URL-e i składa plik z listy części, którą samo pobiera
z magazynu.

**Osobny host dla MinIO.** Podpis SigV4 obejmuje host i ścieżkę, więc proxy pod ścieżką
aplikacji psułoby podpisy. Linki są podpisywane dla `clipmind-media.…`, a Traefik przekazuje je
bez zmian.

**Własne ponowienia zamiast ponowień arq.** Stan etapu (próba, błąd, postęp) musi być w bazie,
widoczny w UI i odporny na restart workera. Zmiany stanu idą pod blokadą wiersza filmu, a
zadania trafiają do kolejki dopiero po commicie.

## Ewaluacja RAG

48 pytań testowych do czterech filmów demo, każde z oczekiwanym filmem i momentem odpowiedzi
([`eval/questions.json`](eval/questions.json)). Wyszukiwanie przeszukuje wszystkie filmy
naraz. Wierność odpowiedzi czatu ocenia LLM jako sędzia (`gemini-3.6-flash`) teza po tezie
względem pobranych fragmentów. Metodyka, wyniki po języku pytania, wrażliwość na próg i
wnioski są w [docs/evaluation.md](docs/evaluation.md).

<!-- eval-table:start -->
| Wyszukiwanie | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| Wektorowe (pgvector, kosinus) | 75,0% | 93,8% | 95,8% | 0,838 |
| Hybrydowe: pełny tekst + wektory, RRF, słowa z ≤ 20% fragmentów | 77,1% | 87,5% | 93,8% | 0,838 |
| Hybrydowe bez filtra słów (wszystkie słowa pytania) | 72,9% | 85,4% | 91,7% | 0,806 |
<!-- eval-table:end -->

Lekki wariant (samo wyszukiwanie z zapisanych embeddingów, bez sieci i bez LLM) działa w CI
jako osobne zadanie. Liczby z tej tabeli muszą się w nim odtworzyć co do pytania.

## Uruchomienie

Wymagania: Python 3.12+, Node 20+, Docker, ffmpeg (do testów transkodu i pracy bez Dockera).

```bash
docker compose up -d --build                 # cała aplikacja: http://localhost:8095
docker compose exec api clipmind seed-demo   # opcjonalnie: 4 wykłady FOSDEM (~1,3 GB pobierania)
```

Praca nad kodem (infrastruktura w Dockerze, aplikacja lokalnie):

```bash
python -m venv .venv && source .venv/Scripts/activate   # Git Bash na Windows; Linux: bin/activate
pip install -e ".[dev]"                                 # + ".[whisper]" dla lokalnej transkrypcji
npm install && npm run build
docker compose up -d db redis minio
clipmind migrate
uvicorn clipmind.main:app --reload --port 8095
arq clipmind.worker.LightWorker                         # i w drugim terminalu: HeavyWorker
```

Konfiguracja przez zmienne `CLIPMIND_*` (`.env.example`). Bez klucza Gemini wszystko działa na
dostawcach lokalnych (`fake`, opcjonalnie Whisper).

## Testy

```bash
pytest                       # integracyjne uruchamiają Postgres+pgvector, Redis i MinIO (testcontainers)
pytest -m "not integration"  # tylko szybkie testy
ruff check . && ruff format --check . && mypy src tests
```

- **Jednostkowe:** graf etapów i backoff, dzielenie transkrypcji i WebVTT, plan wariantów
  i sprite’a, polecenia ffmpeg, ochrona przed prompt injection, dostawcy AI (respx zamiast
  sieci).
- **Integracyjne:**
  - maszyna stanów potoku na prawdziwej bazie: duplikaty, równoległe zakończenia, ponowienia,
    reaper;
  - storage (multipart, podpisy, wygasanie);
  - API: upload, limity, udostępnianie, wyszukiwanie;
  - strumień SSE czatu, strony HTML.
- **ffmpeg** na wygenerowanym klipie: HLS, sprite, audio, dekodowanie dla Whispera.

CI (GitHub Actions) uruchamia wszystko bez pomijania testów integracyjnych, sprawdza chart Helm
(lint + kubeconform), buduje obraz i publikuje go w GHCR.

## Wdrożenie

k3s + Helm (`deploy/helm/clipmind`):
- API i dwa workery: lekki i ciężki z twardym limitem CPU/RAM;
- Job migracji;
- MinIO z trwałym wolumenem;
- Ingress z dwoma hostami (aplikacja i media).

Postgres i Redis są wspólne z innymi projektami na serwerze. Opis krok po kroku, budżet zasobów
i sekrety: [docs/deploy.md](docs/deploy.md).

## Struktura

```
src/clipmind/
  ai/            dostawcy (Gemini, Whisper, fake), transkrypcja i WebVTT, prompty, safety
  pipeline/      graf etapów, orkiestrator (blokady, ponowienia), runner, etapy, zdarzenia
  services/      uploady i dostęp, playlisty HLS, wyszukiwanie, czat, sprzątanie, limity
  web/           FastAPI: API, media (HLS, SSE), strony Jinja2 + HTMX, statyczne JS/CSS
  demo/          lista filmów demo (CC BY, oficjalne archiwum FOSDEM)
  media.py       ffprobe/ffmpeg: walidacja, HLS, miniatury, sprite, audio
  storage.py     MinIO/S3: multipart, podpisane linki
  worker.py      workery arq (light, heavy) i crony
deploy/          chart Helm i skrypty wdrożenia
docs/            wdrożenie, pytania rekrutacyjne, zadania dla właściciela
```

## Dane i prywatność

- Pliki gości i ich dane są usuwane po 24 h, konta demo po 72 h.
- Bez klucza Gemini nic nie opuszcza serwera. Z kluczem dźwięk i fragmenty transkrypcji trafiają
  do Google Gemini, o czym informują strona uploadu i strona „Dane i prywatność”.
- Filmy demo pochodzą wyłącznie z oficjalnego archiwum FOSDEM (CC BY 2.0 BE). Aplikacja nie
  pobiera niczego z YouTube ani innych serwisów wideo.
