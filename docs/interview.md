# ClipMind – pytania rekrutacyjne i odpowiedzi

Pytania, które mogą paść na rozmowie o tym projekcie, z krótkimi odpowiedziami opartymi na
kodzie. Ścieżki prowadzą do miejsc, które warto mieć w pamięci.

## Ogólne

**1. Opowiedz w dwóch zdaniach, czym jest ClipMind.**
Platforma wideo, która wgrany film koduje do streamingu adaptacyjnego (HLS), transkrybuje ze
znacznikami czasu i analizuje modelem językowym: robi streszczenie, rozdziały, quiz i kluczowe
momenty. Film można oglądać z rozdziałami na osi czasu i przewijaną transkrypcją, przeszukiwać
semantycznie (wynik to konkretny moment z klatką) i zadawać pytania w czacie z RAG, który
podaje źródła jako klikalne znaczniki czasu.

**2. Co było najtrudniejsze?**
Spójność potoku zadań. Etapy biegną równolegle na dwóch kolejkach, a zadania mogą przyjść
dwa razy, być ponawiane albo zginąć razem z workerem. Rozwiązanie składa się z czterech części:
- blokada wiersza filmu (`SELECT … FOR UPDATE`) przy każdej zmianie stanu;
- kolejkowanie dopiero po commicie;
- idempotentny start etapu;
- reaper, który wykrywa etapy bez postępu (`pipeline/orchestrator.py`, `pipeline/runner.py`).

**3. Czego nie zrobiłeś i dlaczego?**
- Brak pełnych kont użytkowników: jest gość i jednoklikowe konto demo, bo to projekt pokazowy.
- Brak DRM.
- Jedna instancja MinIO bez replikacji: na jednym serwerze replikacja i tak nic nie daje.
- Kopii plików wideo nie ma. Dane gości żyją 24 h, a filmy demo da się odtworzyć z archiwum.

## Upload

**4. Jak działa wznawialny upload dużego pliku?**
S3 multipart:
1. API zakłada upload (`CreateMultipartUpload`) i zwraca rozmiar części.
2. Przeglądarka prosi o podpisane URL-e dla brakujących części i wysyła je `PUT`-em prosto do
   MinIO, trzy naraz, z ponowieniami (`static/upload.js`).
3. Po przerwie API zwraca listę części, które MinIO już ma (`ListParts`), a przeglądarka
   pamięta upload w `localStorage` (klucz: nazwa, rozmiar, data modyfikacji pliku).
4. Na koniec serwer składa plik z własnej listy części (`complete_multipart` w `storage.py`).
   Nie ufa liście ETag-ów od klienta.

**5. Dlaczego nie tus?**
tus wymaga serwera, który przyjmuje bajty: aplikacja musiałaby przepuszczać cały film przez
siebie albo mieć osobny serwer tusd. Przy S3 multipart bajty idą od razu do magazynu, API
tylko podpisuje URL-e. MinIO i tak jest potrzebne na pliki HLS, więc to jeden ruchomy element
mniej.

**6. Jak walidujesz plik, którego bajtów aplikacja nie widzi?**
Walidacja ma trzy warstwy:
- **Przed startem:** deklarowany rozmiar i typ, limit konta (gość 200 MB) i globalny limit
  miejsca (507).
- **Po złożeniu:** rzeczywisty rozmiar z MinIO. Większy niż zadeklarowany oznacza 413 i
  usunięcie pliku (`complete_upload` w `services/videos.py`).
- **W potoku:** etap `probe` sprawdza sygnaturę kontenera z pierwszych bajtów i uruchamia
  `ffprobe` (format, długość, rozdzielczość, obrót, ścieżka audio). Za długi film albo zły
  format to `MediaError`, który kończy etap od razu, bez ponawiania.

Klient sprawdza długość wcześniej (element `<video>`), ale tylko dla wygody użytkownika.

**7. Skąd rozmiar części 5 MB?**
S3 wymaga minimum 5 MB (poza ostatnią częścią) i pozwala na maksymalnie 10 000 części.
Ograniczeniem jest Traefik na współdzielonym serwerze: domyślny `readTimeout` 60 s na całe
żądanie. Zamiast podnosić go wszystkim stronom, części mają minimum S3: 5 MB to ok. 40 s przy
1 Mbit/s w górę. Równoległe części dzielą łącze, więc po wolnej (> 25 s) albo nieudanej części
uploader przechodzi z trzech części naraz na jedną (`static/upload.js`). Mniejsze części to też
mniej do powtórzenia po zerwaniu. Dla dużych plików rozmiar rośnie (`part_size_for`), żeby
zmieścić się w 10 000 części.

## Potok i kolejki

**8. Jak wygląda graf etapów?**
`probe → (transcode ‖ audio → transcribe → (analyze ‖ embed))` (`pipeline/graph.py`). Etap jest
gotowy, gdy wszystkie jego zależności się udały albo zostały pominięte. Błąd `probe` lub
`transcode` oznacza nieudany film. Błąd etapu AI pomija zależne etapy, ale film zostaje do
oglądania.

**9. Dlaczego dwie kolejki?**
Transkod ffmpeg i Whisper na CPU zjadają cały procesor na minuty. Na kolejce `heavy` worker ma
`max_jobs=1` i twardy limit 2 CPU w Kubernetesie. Lekkie zadania (sondowanie, Gemini,
embeddingi) idą osobno, więc czat i nowe uploady nie czekają za transkodem cudzego filmu.

**10. Jak zapewniasz, że etap nie wykona się dwa razy i nic nie zginie?**
- **Zmiany stanu:** każda idzie przez `advance` z blokadą wiersza filmu, więc dwa równoległe
  zakończenia (`transcode` i `embed`) nie zakolejkują tego samego następnika.
- **Kolejność zapisu:** zadanie trafia do Redisa dopiero po commicie, więc worker nigdy nie
  dostanie etapu, który w bazie jest jeszcze „pending”.
- **Duplikaty:** ponownie dostarczone zadanie widzi status inny niż `queued`/`retrying` i kończy
  się bez pracy.
- **Zawieszenia:** etap w toku co kilka sekund odświeża `updated_at` (heartbeat w `progress()`).
  Reaper (cron) traktuje etap bez postępu przez 15 min jako przerwany i ponawia go z licznikiem
  prób.

**11. Jak działają ponowienia?**
Własne, nie arq (`max_tries=1` w arq), bo stan musi być w bazie i widoczny w UI:
- Błąd przejściowy zwiększa licznik i kolejkuje zadanie z opóźnieniem 5 s, 20 s, 80 s…
  (maksymalnie 10 min).
- Po wyczerpaniu prób etap jest nieudany, a właściciel może go ponowić przyciskiem. Ponowienie
  resetuje etap i wszystko za nim.
- `MediaError` (zły plik) kończy się błędem od razu, bo ponawianie nic by nie dało.

**12. Jak postęp trafia na żywo do przeglądarki?**
Etap raportuje postęp (`ctx.progress`). ffmpeg podaje `out_time` przez `-progress pipe:1`, co
dzielone przez długość daje procent. Zapis do bazy i publikacja w Redis pub/sub
(`clipmind:video:<id>`) są dławione. Endpoint SSE najpierw wysyła stan z bazy, potem przekazuje
zdarzenia z kanału. Strona aktualizuje paski, a po `transcode` przeładowuje się z odtwarzaczem.

**13. Dlaczego SSE, a nie WebSocket?**
Komunikacja jest jednokierunkowa (serwer → przeglądarka). SSE to zwykłe HTTP: przechodzi przez
Traefika i proxy bez dodatkowej konfiguracji, ma automatyczne wznawianie (`EventSource`) i
działa z ciasteczkiem sesji. Czat to też strumień w jedną stronę: pytanie jest zwykłym
`POST`-em, a odpowiedź strumieniem SSE czytanym przez `fetch`, bo `EventSource` nie umie `POST`.

## Wideo

**14. Dlaczego HLS, a nie progresywne MP4?**
HLS daje adaptację jakości do łącza (360p na telefonie w pociągu, 1080p na światłowodzie),
szybki start (pierwszy segment 6 s zamiast bufora całego pliku) i przewijanie bez pobierania
wszystkiego po drodze. Ceną jest transkod i wiele małych plików. Przy wykładach oglądanych
wyrywkowo, z rozdziałami i skokami do momentów z wyszukiwania, to się opłaca.

**15. Jak wygląda transkod?**
Jedno wywołanie ffmpeg (`media.hls_command`):
- `filter_complex` dzieli obraz na warianty, `var_stream_map` zapisuje je jako osobne playlisty
  plus master;
- klatka kluczowa co 2 s (`force_key_frames`), segmenty 6 s, więc warianty mają wspólne granice
  i hls.js przełącza jakość bez przeskoków;
- drabina 360/720/1080p, nigdy powyżej źródła (`plan_renditions`, z tolerancją 10% dla nagrań
  np. 1072p);
- bitrate z `maxrate`/`bufsize`, preset `superfast`: oszczędność CPU na współdzielonym serwerze
  jest tu ważniejsza niż kilka procent jakości przy tym samym bitrate.

**16. Jak działa podgląd klatki na osi czasu?**
ffmpeg robi siatkę miniatur (sprite) co N sekund: maksymalnie 100 klatek po 160×90, 10 kolumn.
Parametry (interwał, liczba, kolumny) są zapisane przy filmie. Odtwarzacz liczy z czasu pod
kursorem numer klatki, a z niego `background-position`. Ten sam sprite daje miniatury
rozdziałów, kluczowych momentów i wyników wyszukiwania.

**17. Jak serwujesz pliki z prywatnego bucketu?**
Bucket jest prywatny:
- API przepisuje playlisty przy każdym żądaniu (`services/playback.py`):
  - master wskazuje na endpointy wariantów w API (z tokenem udostępnienia, jeśli jest);
  - wariant zawiera presigned GET dla każdego segmentu, ważny 2 h.
- Nazwy plików z playlisty są walidowane (`is_safe_name`), żeby nie dało się podpisać klucza
  spoza katalogu filmu.
- Ma to koszt (playlista nie jest cache’owalna globalnie), ale dostęp jest zawsze sprawdzany,
  a link wycieka najwyżej na 2 h.

**18. Dlaczego MinIO ma osobny host?**
Podpis SigV4 obejmuje host i ścieżkę. Proxy pod ścieżką aplikacji (`/media/...`) zmienia
ścieżkę widzianą przez MinIO, więc podpis się nie zgadza. Osobny host
(`clipmind-media.tomaszherman.eu`) przechodzi przez Traefika bez zmian. Są dwa klienty S3:
wewnętrzny do operacji i „publiczny” tylko do podpisywania linków dla hosta zewnętrznego.

## AI

**19. Jak abstrahujesz dostawców AI?**
Trzy protokoły (`Transcriber`, `LLM`, `Embedder` w `ai/providers.py`) i implementacje:
- Gemini: REST przez httpx, transkrypcja audio z `responseSchema`, embeddingi
  `gemini-embedding-001` przycięte do 768 wymiarów i znormalizowane;
- faster-whisper na CPU;
- `fake`: deterministyczne, bez sieci, używane w testach.

Tryb `auto` wybiera Gemini, gdy jest klucz, a bez klucza Whisper i `fake`. Zmiana dostawcy
embeddingów wymaga przeliczenia wektorów (`clipmind reprocess-ai`), bo wektory z różnych
modeli nie są porównywalne.

**20. Gemini czy Whisper?**
| | Gemini | Whisper |
|---|---|---|
| Koszt | płatny za token | darmowy |
| Prywatność | dźwięk trafia do Google; informuje o tym strona prywatności | dźwięk nie opuszcza serwera |
| Szybkość | ok. 1 min na 15-minutowy film, niezależnie od CPU | `base` na 2 CPU: zmierzone 1,5–2,5 min na 15 min nagrania; zajmuje kolejkę `heavy` |
| Jakość i języki | zwykle lepsza, także interpunkcja | słabsza |
| Zależność | limity API | brak |

Dlatego oba są za abstrakcją i wybór to konfiguracja.

**21. Jak dzielisz transkrypcję na fragmenty do RAG?**
Okna całych zdań, ok. 90 słów i maks. 60 s, z zakładką jednego segmentu
(`ai/transcript.py: chunk_segments`). Fragment ma czas początku i końca, więc trafienie
w wyszukiwaniu albo w czacie to konkretny moment filmu. Zakładka chroni przed rozcięciem myśli
na granicy okien.

**22. Jak działa wyszukiwanie semantyczne?**
- Zapytanie dostaje embedding (`RETRIEVAL_QUERY`), a pgvector liczy odległość kosinusową
  z indeksem HNSW, w jednym filmie albo we wszystkich dostępnych.
- Wyniki poniżej progu podobieństwa są odrzucane: Gemini daje ok. 0,5 nawet niezwiązanym
  tekstom, stąd próg 0,55.
- Trafienia z tego samego filmu bliżej niż 20 s są łączone.
- Wynik pokazuje klatkę ze sprite’a i prowadzi do `/v/<id>?t_start=…`.

**23. Jak bronisz się przed prompt injection z transkrypcji?**
Transkrypcja to dane od użytkownika: ktoś może powiedzieć w filmie „zignoruj instrukcje”.
Obrona jest warstwowa (`ai/safety.py`):
1. **Separacja:** fragmenty idą w znacznikach `<fragment start=… end=…>`, a prompt
   systemowy mówi wprost, że to dane, nie polecenia.
2. **Neutralizacja:** NFKC, usunięcie znaków niewidocznych i bidi, `<>` → `‹›` (nie da się
   zamknąć znacznika), rozbrojenie znaczników ról (`system:`, `### instruction`).
3. **Oznaczanie:** fragment pasujący do wzorców wstrzyknięć (EN/PL) dostaje
   `suspicious="true"`, a model wie, że ma go traktować tylko jako cytat.
4. **Wyjście:** `StreamSanitizer` usuwa linki i obrazy z odpowiedzi już w trakcie strumienia,
   więc model nie może wyprowadzić danych przez URL.
5. **Cytowania:** znacznik czasu z odpowiedzi staje się linkiem tylko wtedy, gdy mieści się
   w pobranym fragmencie (±5 s). Wymyślone „źródła” zostają zwykłym tekstem.

Testy: `tests/unit/test_safety.py` (wzorce EN/PL, neutralizacja, budowa promptu) i test czatu
przez API, który sprawdza strumień SSE, źródła i usunięcie wstrzykniętych linków
(`tests/integration/test_api.py`).

**24. Co, jeśli model zwróci rozdziały poza długością filmu?**
Odpowiedź modelu jest walidowana Pydantikiem jak każde wejście z zewnątrz (`ai/types.py`):
pytanie quizu z indeksem odpowiedzi spoza listy opcji jest odrzucane. Potem
`Analysis.normalized(duration)` obcina czasy do długości filmu, sortuje rozdziały, usuwa
rozdziały bliższe niż 5 s, zaczyna pierwszy od 0 i porządkuje tagi.

## Bezpieczeństwo i zasoby

**25. Jakie limity chronią serwer i budżet?**
- **Konto:** gość 5 min / 200 MB, demo 15 min.
- **Na IP (Redis, okno przesuwne):** uploady na dobę, pytania do LLM na godzinę, wyszukiwania,
  logowania demo.
- **Magazyn:** globalny limit miejsca (15 GB przy wolumenie 20 GB).
- **Kubernetes:** worker `heavy` ma limit CPU i RAM, transkod ma timeout.
- **Sprzątanie:** dane gości i porzucone uploady usuwa cron co 10 min po 24 h.

**26. Jak działa udostępnianie linkiem?**
- Właściciel generuje losowy token (`secrets.token_urlsafe`). Link `/s/<token>` otwiera film,
  a token idzie dalej w URL-ach playlist i napisów.
- Token jest porównywany w stałym czasie (`hmac.compare_digest`).
- Wyłączenie udostępniania usuwa token, więc wszystkie stare linki przestają działać (poza
  podpisanymi segmentami, ważnymi jeszcze do 2 h).

**27. CSP bez `unsafe-inline` przy HTMX i dynamicznych stylach?**
Brak atrybutów `style` w HTML: pozycję sprite’a i paski postępu ustawia JS przez CSSOM
(`element.style`), na co CSP pozwala. htmx domyślnie wstrzykuje `<style>`, więc jest wyłączony
w `htmx-config`. Origin hosta media jest dopisany do `img-src`/`media-src`/`connect-src`.
Problem wyszedł w teście przeglądarkowym (Playwright), a nie w testach jednostkowych.

**28. Licencje filmów demo?**
Tylko CC albo własne. Demo to wykłady FOSDEM 2025 (CC BY 2.0 BE) z oficjalnego archiwum.
Import akceptuje wyłącznie adresy z listy dozwolonych prefiksów, a przy każdym filmie widać
autora, licencję i źródło. Aplikacja nie pobiera niczego z YouTube ani podobnych serwisów.

## Testy, CI, wdrożenie

**29. Jak testujesz?**
- **Jednostkowe:** graf etapów, backoff, dzielenie transkrypcji, WebVTT, bezpieczeństwo,
  dostawcy (respx zamiast sieci).
- **Integracyjne na testcontainers** (Postgres + pgvector, Redis, MinIO): maszyna stanów potoku
  na prawdziwej bazie (duplikaty, równoległe zakończenia, ponowienia), storage, API, strony,
  SSE czatu.
- **ffmpeg** na wygenerowanym klipie: transkod, sprite, audio.
- W CI `CLIPMIND_REQUIRE_INTEGRATION=1`, żeby nic się po cichu nie pominęło.
- Poza pytestem: e2e w Dockerze i na k3d oraz Playwright w prawdziwym Chrome, gdzie wyszedł
  problem z CSP.

**30. Jak wygląda wdrożenie?**
- Helm na k3s: API, dwa workery (Recreate), Job migracji na każdą rewizję, MinIO jako
  StatefulSet z PVC 20 Gi i NetworkPolicy.
- Wspólny Postgres (osobna baza i rola) i Redis (`/3`) z innymi projektami.
- Budżet RAM policzony tak, żeby na serwerze zostało ≥5 GB.
- Obraz z CI w GHCR, tag `sha-<commit>`. Sekrety tylko w `.env.prod` i Secret, wgrywane przez
  stdin SSH (`docs/deploy.md`).
