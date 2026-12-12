# CLAUDE.md — zasady pracy w projekcie ClipMind

## Cel projektu
ClipMind to projekt portfolio: platforma wideo z AI. Wgrany film jest transkodowany do HLS,
transkrybowany ze znacznikami czasu i analizowany przez LLM; można go oglądać z rozdziałami
i przewijaną transkrypcją, przeszukiwać semantycznie i rozmawiać o nim (czat z RAG).

- **Upload:** S3 multipart z podpisanymi URL-ami części, prosto z przeglądarki do MinIO
  (wznawialny: lista wysłanych części w `localStorage` + `ListParts`). Aplikacja nigdy nie
  przepuszcza bajtów filmu przez siebie. Walidacja: deklarowany rozmiar i typ przed startem,
  rzeczywisty rozmiar po złożeniu, format i długość przez `ffprobe` w potoku.
- **Limity:** gość max 5 min i 200 MB, konto demo max 15 min; dane gości usuwane po 24 h
  (cron w workerze); limity zapytań LLM i uploadów na IP (Redis).
- **Potok:** każdy etap to osobne zadanie arq ze statusem, licznikiem prób i postępem w tabeli
  `pipeline_steps`; postęp idzie na żywo do UI (Redis pub/sub → SSE). Dwie kolejki: `light`
  (sondowanie, audio, Gemini, embeddingi) i `heavy` (ffmpeg HLS, Whisper; max 1 zadanie naraz).
  Graf: `probe` → (`transcode` ‖ `audio` → `transcribe` → `analyze` → `embed`).
- **Dostawcy AI za abstrakcją:** transkrypcja `gemini` | `whisper` (faster-whisper, CPU) |
  `fake`; LLM i embeddingi `gemini` | `fake`. Testy zawsze na `fake` (bez sieci).
- **Pliki:** prywatny bucket; przeglądarka dostaje wyłącznie podpisane, wygasające linki
  (playlisty HLS przepisywane przez API, segmenty jako presigned GET).
- **Bezpieczeństwo LLM:** transkrypcja to dane, nie polecenia — przed wysłaniem do modelu
  jest neutralizowana (`clipmind.ai.safety`), a znaczniki czasu w odpowiedzi są weryfikowane
  względem pobranych fragmentów.
- **Licencje:** tylko filmy CC lub własne. Nigdy nie pobieramy filmów z YouTube ani innych
  serwisów wideo. Przy każdym filmie demo widoczne źródło i licencja.

## Stack
- Python 3.12+, FastAPI (async), Pydantic v2 + pydantic-settings
- SQLAlchemy 2 (async, asyncpg) + Alembic, PostgreSQL 17 + pgvector
- Redis + arq (kolejki `clipmind:light` i `clipmind:heavy`), MinIO (aiobotocore), ffmpeg
- Jinja2 + HTMX + Tailwind CSS 4 + hls.js (bez SPA), tryb jasny/ciemny
- pytest (+ pytest-asyncio, respx, testcontainers), ruff, mypy (strict)
- Docker Compose lokalnie; Helm na k3s (wspólny Postgres i Redis z innymi projektami, MinIO
  w chartcie)
- Środowisko dewelopera: Windows + Git Bash + Docker Desktop

## Zasady pracy
1. **Samodzielność.** Rozsądne decyzje podejmujesz sam i zapisujesz je (z uzasadnieniem)
   w podsumowaniu kroku. Rzeczy wymagające akcji właściciela (klucz Gemini, widoczność pakietu
   GHCR, hasło sudo) trafiają do `docs/todo-owner.md` z instrukcją krok po kroku; praca idzie
   dalej z fallbackiem.
2. **Małe kroki.** Jedna zmiana = jedna spójna rzecz.
3. **Testy do każdej funkcji.** Przed zakończeniem kroku:
   `pytest`, `ruff check .`, `ruff format --check .`, `mypy src tests`.
4. **Commity i push** po każdym kroku: Conventional Commits po angielsku
   (`type(scope): description`), potem `git push`. **Bez linii atrybucji** (`Co-Authored-By`,
   `Generated with Claude Code`). Nigdy nie commituj `.env` ani kluczy.
5. **Podsumowanie po kroku:** co i dlaczego, decyzje, wynik testów, otwarte kwestie.
6. **Wdrożenie na serwer tylko po zgodzie właściciela.** Sudo z hasłem: właściciel wpisuje je sam.

## Konwencje kodu
- Layout `src/`, typowanie wszędzie (mypy strict), I/O asynchroniczne. Wywołania ffmpeg
  przez `asyncio.create_subprocess_exec` (bez powłoki, argumenty jako lista).
- Konfiguracja wyłącznie przez zmienne środowiskowe (`CLIPMIND_*`), bez sekretów w repo.
- Logi przez `logging` (formatter JSON w `clipmind.logging_setup`); nigdy `print` (poza CLI).
- Teksty interfejsu po polsku; kod, komentarze i commity po angielsku.
- Ścieżki i komendy muszą działać w Git Bash na Windows oraz w kontenerach Linux.
- Klucze obiektów w S3: `videos/<video_id>/source`, `videos/<video_id>/hls/...`,
  `videos/<video_id>/thumbs/...`, `videos/<video_id>/audio.ogg`.

## Przydatne komendy
```bash
source .venv/Scripts/activate                    # Git Bash na Windows
pip install -e ".[dev]"                          # + ".[whisper]" dla lokalnej transkrypcji
npm install && npm run build                     # Tailwind, htmx, hls.js
docker compose up -d db redis minio              # infrastruktura (porty w docker-compose.yml)
clipmind migrate && clipmind seed-demo           # schemat + filmy demo
uvicorn clipmind.main:app --reload --port 8095
arq clipmind.worker.LightWorker                  # i w drugim terminalu: HeavyWorker
pytest                                           # integracyjne wymagają Dockera
pytest -m "not integration"                      # tylko szybkie testy
ruff check . && ruff format --check . && mypy src tests
```
