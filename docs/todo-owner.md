# Do zrobienia przez właściciela

Rzeczy, których nie da się (albo nie wolno) zrobić automatycznie. Do czasu ich wykonania
projekt działa z fallbackiem opisanym przy każdym punkcie.

## 1. Klucz Gemini API
**Bez klucza:** transkrypcja działa lokalnie na CPU (faster-whisper, model `base`), a
streszczenia, rozdziały, embeddingi i czat działają na dostawcy `fake` (deterministyczne,
pokazowe odpowiedzi; wyszukiwanie jest wtedy tylko leksykalne „na niby”).
**Z kluczem:** audio wgranych filmów i fragmenty transkrypcji trafiają do Google Gemini —
strona informuje o tym gości.

1. Wejdź na https://aistudio.google.com/apikey i utwórz **osobny** klucz dla ClipMind
   (łatwiej wtedy śledzić zużycie i ewentualnie go unieważnić).
2. **Produkcja:** dopisz klucz do `.env.prod` w katalogu repo (nie trafia do gita):
   ```bash
   read -rs KEY && printf 'CLIPMIND_GEMINI_API_KEY=%s\n' "$KEY" >> .env.prod && unset KEY
   ```
   Potem wgraj sekret, zrestartuj pody i przelicz AI dla istniejących filmów:
   ```bash
   deploy/scripts/prod-secrets.sh
   ssh admin@tomaszherman.eu 'kubectl -n clipmind rollout restart deploy'
   ssh admin@tomaszherman.eu 'kubectl -n clipmind exec deploy/clipmind-api -- clipmind reprocess-ai --transcribe'
   ```
   Szczegóły i sprawdzenie: `docs/deploy.md`, sekcja „Klucz Gemini”. Dostawcy są ustawieni
   na `auto`, więc nic więcej nie trzeba zmieniać.
3. **Lokalnie (opcjonalnie):** w `.env` wystarczy:
   ```
   CLIPMIND_GEMINI_API_KEY=<klucz>
   CLIPMIND_TRANSCRIPTION_PROVIDER=auto
   CLIPMIND_LLM_PROVIDER=auto
   CLIPMIND_EMBEDDING_PROVIDER=auto
   ```

## 2. Filmy demo (do akceptacji)
Wybrałem cztery 15-minutowe wykłady z FOSDEM 2025 (sala lightning talks) z oficjalnego
archiwum `video.fosdem.org`, na licencji **CC BY 2.0 BE** (stopka archiwum). Autor, tytuł,
licencja i link do strony wykładu są widoczne przy każdym filmie:

- „Typed HTML in my Python?” – Athena Wolfskämpf;
- „How to Write a Killer README” – Emily Omier;
- „Bamboozling badly behaving bots” – Ryan Lee;
- „Poppler – the PDF rendering library” – Albert Astals Cid.

Jeśli wolisz inne nagrania, zmień listę w `src/clipmind/demo/samples.py`. Importowane są
wyłącznie adresy z `ALLOWED_PREFIXES`; nigdy z YouTube ani innych serwisów wideo. Nowe
pozycje doda `clipmind seed-demo`. Filmy demo należą do konta systemowego, więc nie da się ich
usunąć z interfejsu; jeśli trzeba któryś wycofać, dopiszę do tego komendę.
