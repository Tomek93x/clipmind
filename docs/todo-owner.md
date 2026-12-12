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
2. Lokalnie (opcjonalnie) dopisz do `.env`:
   ```
   CLIPMIND_GEMINI_API_KEY=<klucz>
   CLIPMIND_LLM_PROVIDER=gemini
   CLIPMIND_EMBEDDING_PROVIDER=gemini
   CLIPMIND_TRANSCRIPTION_PROVIDER=gemini
   ```
3. Produkcja: instrukcja w `docs/deploy.md`, sekcja „Klucz Gemini” (dopisanie do `.env.prod`
   i wgranie sekretu jednym poleceniem).
