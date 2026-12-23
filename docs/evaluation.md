# Ewaluacja RAG

Jak dobrze ClipMind znajduje właściwy moment filmu i czy odpowiedzi czatu trzymają się
transkrypcji. Liczone poleceniem `clipmind eval` na kopii produkcyjnej bazy z czterema
filmami demo (prelekcje z FOSDEM 2025, CC BY 2.0 BE), z transkrypcjami z Gemini.

## Wyniki

<!-- eval-table:start -->
| Wyszukiwanie | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| Wektorowe (pgvector, kosinus) | 75,0% | 93,8% | 95,8% | 0,838 |
| Hybrydowe: pełny tekst + wektory, RRF, słowa z ≤ 20% fragmentów | 77,1% | 87,5% | 93,8% | 0,838 |
| Hybrydowe bez filtra słów (wszystkie słowa pytania) | 72,9% | 85,4% | 91,7% | 0,806 |
<!-- eval-table:end -->

Wynik po języku pytania (transkrypcje są po angielsku):

<!-- eval-lang:start -->
| Wyszukiwanie | Hit@5, pytania po angielsku | Hit@5, pytania po polsku | MRR@5, pytania po angielsku | MRR@5, pytania po polsku |
|---|---|---|---|---|
| Wektorowe (pgvector, kosinus) | 95,0% (n=40) | 100,0% (n=8) | 0,818 | 0,938 |
| Hybrydowe: pełny tekst + wektory, RRF, słowa z ≤ 20% fragmentów | 92,5% (n=40) | 100,0% (n=8) | 0,818 | 0,938 |
| Hybrydowe bez filtra słów (wszystkie słowa pytania) | 90,0% (n=40) | 100,0% (n=8) | 0,780 | 0,938 |
<!-- eval-lang:end -->

## Zestaw testowy

`eval/questions.json`: 48 pytań, po 12 na film, w tym po 2 na film po polsku. Każde pytanie
ma oczekiwany film i przedziały czasu (w sekundach), w których pada odpowiedź. Pytania są
sformułowane tak, jak zadałby je widz, a nie skopiowane z transkrypcji. Nazwy własne mają
prawdziwą pisownię (Poppler, htpy), nawet tam, gdzie transkrypcja je przekręciła („popular”,
„HD Pi”). To celowe, bo właśnie z takimi pytaniami system musi sobie radzić.

## Metryki

**Wyszukiwanie** działa we wszystkich czterech filmach naraz. Pytanie musi więc trafić we
właściwy film i we właściwy moment, tą samą funkcją `retrieve_chunks`, której używają czat
i agent. Fragment jest trafny, gdy pochodzi z oczekiwanego filmu i nachodzi na jeden z
przedziałów odpowiedzi.

- **Hit@k**: odsetek pytań, dla których wśród k pierwszych fragmentów jest trafny.
- **MRR@5**: średnia z 1/pozycja pierwszego trafnego fragmentu (0, gdy nie ma go w top 5).

**Wierność odpowiedzi** (LLM jako sędzia) liczona jest na samym czacie, nie na
wyszukiwaniu:

1. Pobieram 5 fragmentów z filmu, którego dotyczy pytanie.
2. Odpowiedź generuje ten sam prompt czatu i ten sam model co w aplikacji
   (`gemini-3.5-flash-lite`).
3. Sędzia (`gemini-3.6-flash`, mocniejszy model niż generator, żeby ograniczyć ocenianie
   samego siebie) dzieli odpowiedź na pojedyncze tezy i dla każdej ocenia, czy wynika z
   fragmentów.

Wierność odpowiedzi to tezy poparte podzielone przez wszystkie tezy, a w tabeli jest
średnia po pytaniach. Wiedza spoza fragmentów liczy się jako teza niepoparta, nawet jeśli
jest prawdziwa. Odpowiedź „fragmenty tego nie zawierają” nie ma tez i liczy się jako wierna.

Wierność mierzy co innego niż poprawność. Odpowiedź może być wierna fragmentom, które nie
odpowiadają na pytanie. Tę stronę mierzy Hit@k.

## Warianty wyszukiwania

- **Wektorowe**: odległość kosinusowa embeddingów (`gemini-embedding-001`, 768 wymiarów,
  pgvector).
- **Hybrydowe**: ranking wektorowy połączony z pełnotekstowym PostgreSQL (`tsvector`
  z angielskim stemmingiem, indeks GIN, `ts_rank_cd`) przez Reciprocal Rank Fusion:
  score = Σ 1/(60 + pozycja). Wszystko w jednym zapytaniu SQL, tak jak w JobRadarze.
- **Hybrydowe bez filtra słów**: do zapytania pełnotekstowego trafiają wszystkie słowa
  pytania.

Pierwsza wersja hybrydy (bez filtra) wypadła gorzej niż same wektory. Analiza pytań, które
straciły, pokazała przyczynę: `ts_rank_cd` nie zna rzadkości słów (nie ma IDF).

- **Problem:** słowo obecne w prawie każdym fragmencie („readme” w prelekcji o README,
  „bot”, „project”) waży tyle samo co rzadka nazwa („Argilla”, „xpdf”). Ranking tekstowy
  wypycha wtedy przypadkowe fragmenty.
- **Poprawka:** wariant domyślny wysyła do pełnego tekstu tylko słowa, które występują
  w co najwyżej 20% przeszukiwanych fragmentów (odpowiednik `max_df` z klasycznego
  wyszukiwania).
- **Próg ustalony z góry:** poniższa tabela pokazuje wrażliwość wyniku na próg. Wybieranie
  progu pod ten zestaw pytań byłoby dopasowaniem do zbioru testowego.

<!-- eval-ablation:start -->
| Wyszukiwanie | Hit@1 | Hit@3 | Hit@5 | MRR@5 |
|---|---|---|---|---|
| Hybrydowe, słowa z ≤ 5% fragmentów | 68,8% | 87,5% | 95,8% | 0,787 |
| Hybrydowe, słowa z ≤ 10% fragmentów | 77,1% | 89,6% | 95,8% | 0,842 |
| Hybrydowe, słowa z ≤ 20% fragmentów | 77,1% | 87,5% | 93,8% | 0,838 |
| Hybrydowe, słowa z ≤ 30% fragmentów | 75,0% | 85,4% | 91,7% | 0,817 |
| Hybrydowe, słowa z ≤ 50% fragmentów | 72,9% | 85,4% | 91,7% | 0,806 |
<!-- eval-ablation:end -->

## Próg trafności czatu

Czat i agent nie odpowiadają z przypadkowych fragmentów: jeśli najlepszy fragment filmu jest
mniej podobny do pytania niż próg (i pełny tekst nie znalazł rzadkiego słowa z pytania), czat
od razu odpowiada, że w tym filmie nie ma o tym mowy, bez wywołania modelu
(`search.relevance_floor`, `CLIPMIND_CHAT_MIN_SIMILARITY`). Dla przypadków powyżej progu,
w których fragmenty jednak nie dotyczą pytania, prompt każe modelowi powiedzieć to samo.

Pomiar: każde z 48 pytań porównane z najlepszym fragmentem swojego filmu (powinno przejść)
i każdego z trzech pozostałych filmów demo (powinno zostać odrzucone; 144 pary). To trudny
przypadek: wszystkie prelekcje dotyczą oprogramowania, więc pytanie spoza tematyki (np.
o gotowanie) ma podobieństwo jeszcze niższe.

<!-- eval-gate:start -->
| Próg podobieństwa | Pytania o ten film: przepuszczone | Pytania o inny film: odrzucone |
|---|---|---|
| 0,55 | 48 z 48 | 12 z 144 (8,3%) |
| 0,58 | 48 z 48 | 39 z 144 (27,1%) |
| 0,60 | 48 z 48 | 65 z 144 (45,1%) |
| **0,62** (domyślny) | 48 z 48 | 96 z 144 (66,7%) |
| 0,65 | 48 z 48 | 126 z 144 (87,5%) |
| 0,68 | 45 z 48 | 142 z 144 (98,6%) |
| 0,70 | 42 z 48 | 144 z 144 (100,0%) |
<!-- eval-gate:end -->

Próg 0,62 to najwyższy, który przepuszcza wszystkie pytania o dany film z zapasem około 0,03
(najniższe takie podobieństwo to około 0,65). Wybrany na tym samym zbiorze, więc jest
dopasowany do niego; przy nowych filmach warto go sprawdzić tym samym poleceniem. Dla
embeddingów `fake` (demo bez klucza) próg wynosi 0,08.

## Wnioski

- **Hybryda z filtrem słów remisuje z samymi wektorami w MRR@5 (0,838 i 0,838), ale ma
  inny profil.**
  - Częściej trafia od razu na pierwszym miejscu: Hit@1 77,1% wobec 75,0%.
  - Rzadziej ma trafny fragment w top 5: Hit@5 93,8% wobec 95,8%.
  - Czat podaje modelowi 5 fragmentów, więc dla odpowiedzi liczy się Hit@5. Dlatego domyślnym
    trybem są wektory (`CLIPMIND_SEARCH_MODE=vector`), a hybryda zostaje do włączenia
    przełącznikiem.
- **Hybryda pomaga przy charakterystycznych słowach i szkodzi przy pytaniach ogólnych.**
  - W wariancie domyślnym hybryda podniosła pierwsze trafienie w 6 pytaniach: 2 o
    Popplera, 3 o htpy, 1 o botach. Obniżyła je w 7 pytaniach: 5 o README, 2 o botach.
    W jednym („Which project's README is shown as a good example?”) trafny fragment
    wypadł z top 5.
  - Zyski są przy słowach, które padają w filmie dosłownie i rzadko: „fork”, „templating”,
    „production”, „typed HTML”.
  - Straty są przy pytaniach ogólnych w filmie, w którym jedno słowo występuje wszędzie
    („readme”, „bot”).
  - Pozycje dla każdego pytania są w `eval/results.json`.
- **Przewaga pełnego tekstu słabnie tu z dwóch powodów.**
  - Embeddingi `gemini-embedding-001` dobrze radzą sobie same z nazwami własnymi.
  - Transkrypcja przekręca dokładnie te nazwy, w których pełny tekst miałby przewagę:
    „Poppler” zapisała jako „popular”, „htpy” jako „HD Pi”.
  - Poprawa transkrypcji, np. przez model `gemini-3.5-transcribe` albo podanie tytułu
    filmu jako podpowiedzi, mogłaby zmienić wynik.
- **Filtr rzadkich słów to warunek, żeby hybryda w ogóle nie przegrywała:** bez niego
  MRR@5 wynosi 0,806, z progiem ustalonym z góry (20%) 0,838.
  - Próg 10% daje MRR@5 0,842, minimalnie więcej niż same wektory.
  - Wybranie go po obejrzeniu wyników byłoby jednak dopasowaniem do zbioru testowego.
  - Przy 48 pytaniach to różnica jednego pytania.
- **Pytania po polsku do angielskich transkrypcji działają** (Hit@5 100%, n=8). Robią to
  embeddingi wielojęzyczne. Pełny tekst z angielskim stemmingiem nic tu nie wnosi, ale też
  nie szkodzi.
- **Wierność odpowiedzi:** pomiar jest niedokończony z powodu dziennego limitu darmowego
  planu Gemini (`docs/todo-owner.md`, punkt 3).
  - Wstępnie: 19 ocenionych odpowiedzi (filmy o botach i README, wyszukiwanie wektorowe),
    39 tez, wszystkie poparte fragmentami.
  - Po dokończeniu przebiegu kolumna wierności pojawi się w tabeli powyżej.

## Uruchomienie

```bash
# pełna ewaluacja (wymaga klucza Gemini i bazy z filmami demo); wywołania modeli idą przez
# cache w eval/cache.json, więc ponowne uruchomienie nic nie kosztuje
CLIPMIND_DATABASE_URL=postgresql+asyncpg://clipmind:clipmind@localhost:5436/clipmind_eval \
CLIPMIND_LLM_PROVIDER=gemini CLIPMIND_EMBEDDING_PROVIDER=gemini \
  clipmind eval --write-docs

# lekki wariant: samo wyszukiwanie z zapisanych embeddingów zapytań, bez sieci i bez LLM,
# porównany z eval/results.json (w CI: zadanie "RAG evaluation", pytest -m eval; tests/integration/test_evaluation_offline.py)
clipmind eval --retrieval-only --offline --check

# zrzut fragmentów demo do eval/snapshot.json.gz (dla wariantu offline)
clipmind eval --export-snapshot eval/snapshot.json.gz
```

**Pliki:**

- `eval/questions.json`: pytania.
- `eval/results.json`: wyniki z pozycją pierwszego trafienia dla każdego pytania.
- `eval/cache.json`: embeddingi zapytań, odpowiedzi i oceny sędziego. Kluczem jest hash
  wszystkich wejść, więc zmiana promptu, modelu albo pobranych fragmentów daje nowe
  wywołanie.
- `eval/snapshot.json.gz`: fragmenty transkrypcji z embeddingami oraz autorstwo i licencja
  filmów.

**Ograniczenia:**

- 48 pytań to mały zbiór: jedno pytanie to około 2 punkty procentowe Hit@k.
- Przedziały odpowiedzi wyznaczył jeden autor.
- Sędzia jest modelem tej samej rodziny co generator.
