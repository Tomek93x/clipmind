# Wdrożenie

ClipMind działa na współdzielonym serwerze k3s (`clipmind.tomaszherman.eu`) obok innych
projektów: korzysta ze **wspólnego Postgresa** (osobna baza i rola) i **wspólnego Redisa**
(baza `/3`), a własny **MinIO** z trwałym wolumenem ma w chartcie. Opis wspólnej infrastruktury
(Traefik, cert-manager, `create-app-db`, kopie zapasowe) jest w repozytorium JobRadar:
`docs/deploy.md`, sekcja „Wdrożenie produkcyjne: tomaszherman.eu”.

## Lokalnie: Docker Compose

```bash
npm install && npm run build                 # CSS i biblioteki JS (tylko do pracy bez Dockera)
docker compose up -d --build                 # db, redis, minio, api, worker-light, worker-heavy
docker compose exec api clipmind seed-demo   # opcjonalnie: 4 wykłady FOSDEM (ok. 1,3 GB pobierania)
```

| Usługa | Adres |
|---|---|
| Aplikacja | http://localhost:8095 |
| MinIO (S3, podpisane linki) | http://localhost:9010 |
| Postgres | `localhost:5436` (clipmind/clipmind) |
| Redis | `localhost:6383` |

Bez `.env` wszystko działa na dostawcach `fake`. Lokalną transkrypcję Whisperem włącza
`CLIPMIND_TRANSCRIPTION_PROVIDER=whisper` w `.env`; model (`base`, ok. 150 MB) pobiera się przy
pierwszym starcie workera do wolumenu `models`.

## Co trafia do klastra

| Komponent | Zasób | Uwagi |
|---|---|---|
| API (FastAPI) | Deployment + Service | uvicorn `--proxy-headers`; `/healthz` (liveness), `/readyz` (baza, Redis; bez MinIO, żeby jego restart nie zdejmował całej strony) |
| `worker-light` | Deployment, Recreate | kolejka `clipmind:light`: probe, audio, Gemini, embeddingi, import filmów demo; crony (sprzątanie gości co 10 min, reaper zawieszonych etapów) |
| `worker-heavy` | Deployment, Recreate | kolejka `clipmind:heavy`: ffmpeg HLS i Whisper, **max 1 zadanie**, twardy limit 2 CPU / 1,5 GiB |
| Migracje | Job na każdą rewizję | `clipmind migrate && clipmind seed-demo`; API i workery czekają w init container (`wait-for-db --migrated`) |
| MinIO | StatefulSet + PVC 20 Gi | obraz Chainguard przypięty digestem; prywatny bucket; dostęp tylko z podów wydania i z Traefika (NetworkPolicy) |
| Ingress | Traefik | dwa hosty z jednym certyfikatem: aplikacja i `clipmind-media.…` (MinIO) |

**Dlaczego osobny host dla MinIO:** podpis SigV4 obejmuje host i ścieżkę. Przeglądarka dostaje
linki podpisane dla `https://clipmind-media.tomaszherman.eu/...` i Traefik przekazuje je do MinIO
bez zmian. Proxy pod ścieżką aplikacji (`/media/...`) zmieniałoby ścieżkę i psuło podpis.
Rekord DNS `*` już wskazuje na serwer, więc nowy host nie wymaga zmian w DNS.

### Budżet zasobów

Pomiar przed wdrożeniem (12.12.2026): serwer 11,7 GiB RAM, dostępne 8,7 GB, użycie CPU 8%.
Limity pamięci ClipMind (najgorszy przypadek, wszystko naraz na limicie):

| Pod | Request | Limit |
|---|---|---|
| api | 160 Mi | 384 Mi |
| worker-light | 160 Mi | 512 Mi (CPU 1) |
| worker-heavy | 512 Mi | 1536 Mi (CPU 2) |
| minio | 192 Mi | 512 Mi |
| **razem** | **~1 GiB** | **~2,9 GiB** |

Po wdrożeniu zostaje co najmniej ~5,6 GB wolnej pamięci. Job migracji (256 Mi) działa tylko przed
startem aplikacji. Dysk: `local-path` nie egzekwuje rozmiaru PVC, dlatego aplikacja sama odmawia
nowych uploadów powyżej `CLIPMIND_STORAGE_CAP_GB` (15 GB). Na serwerze jest 185 GB wolnego.

### Traefik: limit czasu dla uploadów

Traefik 3 ma domyślnie `readTimeout` 60 s na odczyt całego żądania i nie ma limitu rozmiaru
body. Limit czasu ustawia się dla całego entrypointu, czyli dla wszystkich stron na serwerze,
więc **zostaje domyślny**, a do niego dopasowany jest uploader:
- części mają 5 MB (minimum S3): jedna część to ok. 40 s przy 1 Mbit/s w górę;
- trzy części idą naraz, ale po wolnej (> 25 s) albo nieudanej części uploader przechodzi na
  jedną część naraz, żeby każda zmieściła się w 60 s;
- nieudana część jest ponawiana (do 5 prób z odstępem), a przerwany upload można wznowić.

Dopiero przy łączu poniżej ok. 0,7 Mbit/s w górę część przestaje się mieścić w limicie. Wtedy
rozwiązaniem byłoby podniesienie `ports.websecure.transport.respondingTimeouts.readTimeout`
w `HelmChartConfig` Traefika (repozytorium JobRadar, `deploy/infra/traefik-config.yaml`).

## Sekrety

Sekrety są tylko w lokalnym, ignorowanym przez git pliku `.env.prod` i w Secret
`clipmind-secrets` w klastrze. Nigdy w repozytorium, values ani logach.

| Klucz w Secret | Skąd |
|---|---|
| `CLIPMIND_DATABASE_URL` | `postgresql+asyncpg://clipmind:<DB_PASSWORD>@postgres.infra.svc.cluster.local:5432/clipmind` |
| `CLIPMIND_REDIS_URL` | składany na serwerze z sekretu `infra-redis`, baza `/3` |
| `CLIPMIND_SESSION_SECRET` | `openssl rand -hex 32` |
| `CLIPMIND_S3_ACCESS_KEY`, `CLIPMIND_S3_SECRET_KEY` | klucze aplikacji i zarazem konto root MinIO |
| `CLIPMIND_GEMINI_API_KEY` (opcja) | Google AI Studio (niżej) |

Skrypt `deploy/scripts/prod-secrets.sh` robi wszystko za jednym razem:
1. przy pierwszym uruchomieniu generuje hasła do `.env.prod` (uprawnienia 600);
2. zakłada bazę i rolę (`sudo create-app-db clipmind`, hasło przez stdin);
3. tworzy albo aktualizuje Secret.

Hasło Redisa nie opuszcza klastra, a skrypt niczego nie wypisuje. Można go uruchamiać wielokrotnie.

### Klucz Gemini

Bez klucza produkcja działa w pełni, ale skromniej:
- transkrypcja lokalnie na CPU (faster-whisper `base`, w `worker-heavy`);
- streszczenia, rozdziały, quiz, embeddingi i czat w trybie pokazowym (`fake`).

Dostawcy są ustawieni na `auto` (`values.yaml`), więc sam klucz w sekrecie przełącza wszystko na
Gemini; nie trzeba zmieniać chartu.

1. Utwórz **osobny** klucz dla ClipMind: https://aistudio.google.com/apikey.
2. Dopisz go do `.env.prod` w katalogu repo (plik powstaje w kroku 2 pierwszego wdrożenia):
   ```bash
   read -rs KEY && printf 'CLIPMIND_GEMINI_API_KEY=%s\n' "$KEY" >> .env.prod && unset KEY
   ```
   Albo otwórz `.env.prod` w edytorze i zamień linię `# CLIPMIND_GEMINI_API_KEY=...` na
   `CLIPMIND_GEMINI_API_KEY=<klucz>` (bez cudzysłowów i spacji).
3. Wgraj sekret i zrestartuj pody:
   ```bash
   deploy/scripts/prod-secrets.sh
   ssh admin@tomaszherman.eu 'kubectl -n clipmind rollout restart deploy'
   ```
4. Przelicz AI dla filmów, które już są. Embeddingi z różnych modeli nie są porównywalne, więc
   wyszukiwanie wymaga tego kroku. `--transcribe` dodatkowo transkrybuje od nowa przez Gemini:
   ```bash
   ssh admin@tomaszherman.eu 'kubectl -n clipmind exec deploy/clipmind-api -- clipmind reprocess-ai --transcribe'
   ```
5. Sprawdzenie: strona „Dane i prywatność” pokazuje Google Gemini jako dostawcę, a w logach
   `kubectl -n clipmind logs deploy/clipmind-worker-light | grep -i gemini` nie ma błędów.

Model jest przypięty (`CLIPMIND_GEMINI_MODEL=gemini-3.5-flash-lite`), z tego samego powodu co
w KSeF Hub: alias „latest” zmieniał model bez zmiany w kodzie. Limity kosztów po stronie
aplikacji: `CLIPMIND_LLM_REQUESTS_PER_IP_HOUR` (czat) i `CLIPMIND_UPLOADS_PER_IP_DAY`.

## Pierwsze wdrożenie na tomaszherman.eu

1. **Obraz:** CI publikuje `ghcr.io/tomek93x/clipmind:sha-<commit>` przy każdym pushu do `main`.
   Pakiet musi być publiczny (GitHub → Packages → `clipmind` → Package settings → Change
   visibility → Public). Sprawdzenie bez logowania:
   `docker manifest inspect ghcr.io/tomek93x/clipmind:latest`.
2. **Baza, rola i Secret:** `deploy/scripts/prod-secrets.sh`.
3. **Chart:** `deploy/scripts/deploy-prod.sh sha-<commit>`.
4. **Sprawdzenie:**
   ```bash
   ssh admin@tomaszherman.eu 'kubectl -n clipmind get pods,pvc,certificate'
   curl -sI https://clipmind.tomaszherman.eu/healthz
   curl -s https://clipmind.tomaszherman.eu/readyz
   ssh admin@tomaszherman.eu 'kubectl -n clipmind logs deploy/clipmind-worker-light -f'   # import demo
   ```
   Job migracji kolejkuje import czterech wykładów FOSDEM. Worker pobiera je z
   `video.fosdem.org` (lista dozwolonych adresów w `clipmind.demo.samples`) i przetwarza.
   Filmy idą po kolei (`max_jobs=1`).

**Stan z 12.12.2026:** wdrożone (`sha-9fa4b13`), cztery wykłady demo przetworzone za pierwszym
podejściem. Zmierzone na serwerze (limit 2 CPU):
- transkod 1080p → 360/720/1080p, preset `superfast`: 13–17,5 min na wykład 13–16 min, czyli
  ok. 1× czas filmu;
- Whisper `base` (int8, 2 wątki): 1,5–2,5 min na wykład;
- szczyt pamięci workera ciężkiego ok. 700 Mi (limit 1,5 Gi). Przy trwającym transkodzie
  serwer miał 7,4 GB dostępnej pamięci.

## Aktualizacja i rollback

```bash
deploy/scripts/deploy-prod.sh sha-<nowy commit>
ssh admin@tomaszherman.eu 'helm history clipmind -n clipmind'
ssh admin@tomaszherman.eu 'helm rollback clipmind <rewizja> -n clipmind'
```

- Każda rewizja dostaje nowy Job migracji. `seed-demo` jest idempotentny: tworzy tylko
  brakujące filmy demo.
- Workery mają strategię `Recreate`. Transkod przerwany restartem wykrywa reaper (brak postępu
  przez 15 min) i ponawia go z licznikiem prób.
- Rollback nie cofa migracji bazy.

## Kopie zapasowe

- **Baza** `clipmind` jest objęta codziennym `pg-backup` na serwerze, jak każda baza we wspólnym
  Postgresie.
- **Pliki w MinIO** (filmy, HLS) nie mają kopii. Filmy demo da się odtworzyć poleceniem
  `clipmind seed-demo` po usunięciu ich rekordów, a pliki gości i tak żyją 24 h.

## Rozwiązywanie problemów

| Objaw | Przyczyna i rozwiązanie |
|---|---|
| Upload stoi na 0% i w konsoli jest błąd CORS | Strona otwarta pod innym adresem niż `ingress.host` (MinIO przyjmuje tylko ten origin): `kubectl -n clipmind get sts clipmind-minio -o yaml \| grep -A1 CORS`. |
| Części uploadu kończą się błędem po ~60 s | Łącze poniżej ok. 0,7 Mbit/s w górę (sekcja „Traefik” wyżej). |
| `SignatureDoesNotMatch` przy odtwarzaniu | Ruch do MinIO nie idzie przez host media albo coś po drodze zmienia nagłówek `Host` lub ścieżkę. |
| Etap `transcode` w kółko „ponawianie” | `kubectl -n clipmind describe pod -l app.kubernetes.io/component=worker-heavy`: `OOMKilled` oznacza za mały limit pamięci (`workerHeavy.resources`). |
| `worker-heavy` w CrashLoopBackOff przy starcie | Brak dostępu do Hugging Face przy pobieraniu modelu Whisper (pierwszy start) albo pełny `emptyDir` `/models`. |
| Filmy demo „Wgrywanie” bez końca | Import w `worker-light`: `kubectl -n clipmind logs deploy/clipmind-worker-light \| grep sample`. Ponowienie: `kubectl -n clipmind exec deploy/clipmind-api -- clipmind seed-demo`. |
| `507` przy starcie uploadu | Przekroczony `CLIPMIND_STORAGE_CAP_GB`. Sprzątanie gości uruchamia `clipmind cleanup`. |

## Test lokalny na k3d

Chart przetestowano 12.12.2026 na k3d (k3s w Dockerze) z Traefikiem, cert-managerem
(certyfikat self-signed) i zastępczym Postgresem oraz Redisem w przestrzeni `infra`:

```bash
docker build -t clipmind:dev .
k3d cluster create clipmind -p "8082:80@loadbalancer" -p "8444:443@loadbalancer" \
  --kubeconfig-update-default=false --kubeconfig-switch-context=false --wait
k3d image import clipmind:dev -c clipmind
# cert-manager, ClusterIssuer "selfsigned", Postgres (pgvector) i Redis w namespace infra
helm install clipmind deploy/helm/clipmind -n clipmind -f values-k3d.yaml --wait
```

`values-k3d.yaml`: `image: {repository: clipmind, tag: dev, pullPolicy: Never}`, hosty
`clipmind.localhost` / `clipmind-media.localhost`, `tls.clusterIssuer: selfsigned`,
`migrations.seedDemo: false`.

**Wynik:**
- wszystkie pody Ready (także MinIO z `readOnlyRootFilesystem`), PVC 20 Gi podpięty,
  certyfikat wydany;
- e2e przez Ingress (HTTPS, oba hosty):
  - upload częściami na podpisane URL-e prosto do MinIO, z poprawnym preflightem CORS;
  - złożenie pliku i potok do statusu „gotowy” (ok. 3 min dla klipu 40 s 1080p, z transkodem
    na zajętej maszynie);
  - master playlist z wariantami 360p, 720p i 1080p;
  - segment i plakat pobrane z hosta media (200);
- ciasteczko sesji ma flagę `Secure`, a CSP zawiera origin hosta media.
