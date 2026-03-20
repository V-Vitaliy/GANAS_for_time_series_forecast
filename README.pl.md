# Evolving Neural Networks for Stock Market Prediction (NVDA)

- [English](README.md)
- Polski (obecny)

Ten projekt poświęcony jest poszukiwaniu optymalnej strategii handlowej dla akcji NVIDIA (NVDA) z wykorzystaniem Algorytmu Genetycznego (GA). Algorytm automatycznie dobiera architekturę sieci neuronowych, hiperparametry oraz optymalny zestaw cech (Feature Selection) do prognozowania szeregu czasowego.

---

## 1. Eksploracyjna Analiza Danych (EDA) i Przygotowanie Danych

Każdy projekt uczenia maszynowego zaczyna się od zrozumienia danych. Do badania pobrano historyczne notowania akcji NVDA za okres od stycznia 2016 do marca 2026 roku (2559 dni handlowych).

Analiza była przeprowadzana etapami, aby określić, jakie dane podawać na wejście Algorytmu Genetycznego i sieci neuronowych.

### 1.1 Analiza Stacjonarności (Test ADF)

**Problem cen absolutnych:** Analiza wizualna wykazała wyraźny wykładniczy wzrost ceny (Close). Rozszerzony Test Dickeya-Fullera (ADF) potwierdził niestacjonarność cen (p-value ≈ 0.997). Trenowanie sieci neuronowych na takich danych jest niemożliwe, ponieważ nie będą w stanie uogólniać trendu.

**Przejście do logarytmicznej stopy zwrotu:** Ceny zostały przekształcone na Log_Returns (logarytmiczną stopę zwrotu). Test ADF dla tej zmiennej wykazał p-value < 0.001, co potwierdza pełną stacjonarność szeregu. To właśnie Log_Returns stała się naszą zmienną docelową.

### 1.2 Rozkład Stóp Zwrotu

Histogram stóp zwrotu oraz wykres gęstości (KDE) wykazały, że rozkład nie jest idealnie normalny.

Kurtoza wyniosła **6.639** (rozkład leptokurtyczny), co oznacza obecność „grubych ogonów" — na rynku NVDA często zdarzają się anomalne skoki i krachy, z którymi proste modele liniowe sobie nie poradzą.

### 1.3 Autokorelacja (ACF i PACF)

Wykresy autokorelacji (ACF) i cząstkowej autokorelacji (PACF) dla log-zwrotów wykazały, że istotne autokorelacje są nieobecne już od 1. opóźnienia — szereg zachowuje się blisko „białego szumu" (white noise).

Istotnych autokorelacji po 10. opóźnieniu nie stwierdzono. Oznacza to, że dla modelu nie ma sensu sięgać w przeszłość dalej niż 10 dni.

### 1.4 Analiza Zmienności (ACF kwadratowych stóp zwrotu)

ACF kwadratów log-zwrotów wykazuje istotne dodatnie autokorelacje na wielu opóźnieniach — klasyczny objaw **klasteryzacji zmienności** (efekt GARCH). Oznacza to, że okresy wysokiej zmienności grupują się razem. Obserwacja ta bezpośrednio uzasadnia włączenie cechy `Volatility` do puli kandydatów GA: zmienność niesie informację o bieżącym reżimie rynkowym.

### 1.5 Zależności Między Cechami i Przyczynowość (Granger Causality & Heatmap)

**Korelacje:** Obserwuje się słabą korelację między Log_Returns a innymi wskaźnikami. Wykryto silną multikolinearność między wskaźnikami trendu (SMA_10 i SMA_50: r = 1.00). Zdecydowano się dać GA możliwość wyboru między nimi — z hipotezą, że SMA_50 będzie preferowane jako mniej zaszumiony wskaźnik trendu długoterminowego.

**Przyczynowość Grangera:** Testy wykazały bardzo niskie p-value (istotna przyczynowość) dla cech RSI (opóźnienia 1–10), Volatility (1–10) i Daily_Range (1–10), co czyni je silnymi kandydatami do modelu.

### 1.6 Analiza Sezonowości (Seasonal Decompose)

Przeprowadzono dekompozycję sezonową z okresem 21 dni oraz dodatkowy test cykliczny: średnia stopa zwrotu dla każdej z 21 pozycji cyklu okazała się bliska zeru i pozbawiona wyraźnego wzorca.

Łącznie — mała amplituda komponentu sezonowego i brak wsparcia ze strony ACF/PACF — pozwala stwierdzić, że **sezonowość akcji NVDA jest słabo wyrażona** i nie należy się na niej wyłącznie opierać przy prognozowaniu.

### Wnioski z EDA

- Używać `Log_Returns` jako zmiennej docelowej ze względu na jej stacjonarność.
- Zbudować pulę „efektywnych cech" dla GA: `['Log_Returns', 'Volume_Change', 'RSI', 'SMA_50', 'Volatility', 'Momentum', 'Log_Intraday_Return', 'Daily_Range']`.
- Dać GA wybór między SMA_10 a SMA_50, oczekując preferencji dla SMA_50 *(hipoteza potwierdzona: SMA_50 — 32% vs SMA_10 — 26% w końcowym Feature Survival Rate)*.
- Pierwotnie surowe ceny OHLC zostały wykluczone z przestrzeni poszukiwań (decyzja zrewidowana w Fazie 2.0).

---

##  2. Decyzje Architektoniczne i Ewolucja Projektu

Podczas tworzenia systemu hybrydowego (GA + Deep Learning) przeszliśmy drogę od podstawowych metryk do poziomu badań naukowych, napotykając szereg klasycznych „pułapek" algorytmicznego tradingu.

### Problem 1: Niefinansowa Metryka (RMSE)

**Objawy:** Początkowo GA oceniał osobniki na podstawie własnej funkcji fitness:

$Fitness = \frac{1}{RMSE} + 0.2 \cdot \left(1 - \frac{num\_features}{total\_features}\right)$

**Przyczyna:** Sieci doskonale minimalizowały RMSE, ale „mniejszy błąd" nie zawsze oznacza „większy zysk". Model mógł pomylić się raz przy ogromnym spadku i stracić cały depozyt.

**Rozwiązanie:** Całkowita rezygnacja z RMSE na rzecz **Sharpe Ratio** (zwrot skorygowany o ryzyko). Fitness obliczany jest teraz przez symulację realnego handlu (Backtesting).

### Problem 2: Wymieranie Populacji (Monokultura)

**Objawy:** Populacja degenerowała katastrofalnie szybko — GA natychmiast wpadał w lokalne minimum z dominacją architektury MLP.

**Rozwiązanie:**
1. **Speciacja** (MLP, LSTM, RNN, LNN ewoluują w osobnych „plemionach") i **Novelty Search** (nagradzanie za unikalny zestaw cech).
2. Przywrócenie surowych cech OHLC — ewolucja samodzielnie odkrywa ich niereleWantność i odfiltruje je naturalnie.

### Problem 3: Iluzja „Świętego Graala" (Data Leakage)

**Objawy:** Modele z anomalnym Sharpe Ratio > 130.

**Przyczyna:** MinMaxScaler zastosowany do całego zbioru danych (w tym Log_Returns) kompresował wartości do zakresu [0, 1]. Sieci „grały" metrykę: zawsze wystawiając wartość > 0, permanentnie zajmowały pozycję LONG na byczy rynek i nigdy nie ponosiły strat.

**Rozwiązanie:** Ścisła architektoniczna izolacja zmiennej docelowej od skalera.

### Problem 4: Katastrofalne Przeuczenie (Memorization)

**Objawy:** Sieci do 83 000 parametrów dosłownie zapamiętywały cały wykres historyczny.

**Rozwiązanie:** „Mikro-architektury" — max. 2 warstwy po 4–32 neurony. Brak pojemności do zapamiętywania wymusił szukanie rzeczywistych prawidłowości.

### Problem 5: Wąskie Gardło Obliczeniowe

**Objawy:** Trenowanie tysięcy sieci zajmowało wiele godzin na CPU.

**Rozwiązanie:** Migracja na **GPU (CUDA)** — dane ładowane do VRAM jednorazowo; równoległe trenowanie przez `ThreadPoolExecutor` (z pominięciem GIL Pythona). Przyspieszenie kilkudziesięciokrotne.

---

## 3. Wyniki Końcowe i Analiza

Po przeprowadzeniu walidacji krzyżowej i stabilnej zmianie 100 pokoleń na GPU algorytm genetyczny zademonstrował wyniki posiadające ścisłą logikę finansową. Raport końcowy potwierdza hipotezy sformułowane na etapie EDA.

### 3.1 Współczynnik Przeżycia Cech (Feature Survival Rate)

>  **Rysunek 1.** *Feature Survival Rate: częstotliwość występowania cech w genomach elitarnych osobników (Top 10%).*
> ![final_research_report_pages-to-jpg-0004](https://github.com/user-attachments/assets/93347b7d-9b4b-4532-b32c-789d5683f8a2)


**Tabela 1.** *Współczynnik przeżycia cech w genomach elitarnych modeli (Top 10%).*

| Cecha | Przeżywalność | Opis |
|---|---|---|
| RSI | 84.0% | Wskaźnik wykupienia/wyprzedania |
| Volume_Change | 80.0% | Zmiana wolumenu obrotu |
| Daily_Range | 77.0% | Intraday volatility (High − Low) |
| High | 67.0% | Maksymalna cena dnia |
| Log_Returns | 57.5% | Logarytmiczne stopy zwrotu |
| Volume | 51.5% | Bezwzględny wolumen obrotu |
| Open | 49.5% | Cena otwarcia |
| Volatility | 47.5% | Krocząca zmienność |
| Log_Intraday | 37.0% | Logarytm zakresu intraday |
| Close | 36.0% | Cena zamknięcia |
| Low | 33.5% | Minimalna cena dnia |
| SMA_50 | 32.0% | Średnia krocząca (50 dni) |
| SMA_10 | 26.0% | Średnia krocząca (10 dni) |
| Momentum | 22.0% | Momentum ceny |

**RSI (84.0%)** — bezwzględny lider selekcji, co jest zgodne z wynikami testu Grangera (istotna przyczynowość na wszystkich opóźnieniach 1–10).

**Volume_Change (80.0%)** — systematyczne wykorzystanie skoków wolumenu do potwierdzania impulsów cenowych.

**Daily_Range (77.0%)** — kluczowy wskaźnik reżimu rynkowego.

Surowe ceny (Open, Close, Low) przeżywały jedynie w 33–49% genomów. Globalny optimum całkowicie je wykluczył, potwierdzając przewagę wskaźników stacjonarnych. Hipoteza EDA o preferencji SMA_50 nad SMA_10 również się potwierdziła (32% vs 26%).

### 3.2 Porównanie Architektur (MLP vs RNN vs LSTM vs LNN)

> **Rysunek 2.** *Ewolucja architektur: przeżywalność typów modeli w elicie populacji (Top 25%) według pokoleń.*
> ![final_research_report_pages-to-jpg-0002](https://github.com/user-attachments/assets/6e1fe101-5223-4712-9884-037462f4611c)

**MLP** — wysoka szybkość uczenia, lecz brak zdolności do uchwycenia zależności czasowych.

**LSTM** — tendencja do przeuczenia z powodu nadmiernej pojemności mechanizmu bramkowania.

**RNN (zwycięzca)** — optymalny kompromis: pamięć kontekstowa przy ograniczonej pojemności parametrycznej, co zapobiega memorizacji szumu NVDA.

### 3.3 Wpływ Okna Pamięci i Horyzontu Prognozy (seq_len vs horizon)

>  **Rysunek 3.** *Mapa gęstości: rozkład zyskownych strategii w przestrzeni (seq_len, horizon). Czerwonymi punktami — Top-10 modeli.*
> ![final_research_report_pages-to-jpg-0003](https://github.com/user-attachments/assets/fa66d9eb-f9bd-4a76-84a0-33386c95ac9e)


Najwyższe zagęszczenie udanych modeli obserwuje się w strefie `seq_len ≈ 10–15 dni` przy `horizon = 4–5 dni` — zgodnie z wnioskiem EDA o braku istotnych autokorelacji po 10. opóźnieniu.

Globalny optimum (`seq_len = 29`, `horizon = 4`) leży na peryferiach głównego klastra, co świadczy o tym, że jest to nietrywialny ekstremum lokalny odkryty dzięki zdolności GA do eksploracji rzadkich obszarów przestrzeni poszukiwań.

Rynek NVDA okazał się zbyt nieregularny dla wiarygodnego prognozowania jednodniowego (`horizon = 1`). Większość zyskownych strategii odpowiada paradygmatowi swing-tradingu: głębokie okno historyczne (20–30 dni) i prognoza na 2–5 dni do przodu.

### 3.4 Globalny Optimum: Charakterystyka Najlepszego Modelu

**Tabela 2.** *Charakterystyka modelu globalnego optimum.*

| Parametr | Wartość |
|---|---|
| Typ modelu | RNN |
| Liczba warstw | 1 (ukryta) |
| Neurony w warstwie | 32 |
| Łączna liczba parametrów | 1 281 |
| Learning Rate | 0.001840 |
| Epoki (Walk-Forward) | 23 |
| Okno pamięci (seq_len) | 29 dni |
| Horyzont prognozy | t + 4 dni |
| **Sharpe Ratio** | **11.8969** |
| **RMSE** | **0.027556** |

Mikro-architektura (1281 parametrów) fizycznie uniemożliwia memorizację szumu, zmuszając sieć do wydobywania trwałych zależności. **DNA cech:** `Log_Returns`, `Volatility`, `Momentum`, `Log_Intraday`, `Daily_Range` — wyłącznie metryki stacjonarne, zgodne z wnioskami EDA.

>  **Rysunek 4.** *Postęp ewolucji: dynamika Sharpe Ratio (Max, Mean, Median) przez 100 pokoleń.*
>![final_research_report_pages-to-jpg-0001](https://github.com/user-attachments/assets/354052d4-eda0-4b88-a784-267874462b35)
 

---

## Podsumowanie

Przeprowadzone badanie demonstruje skuteczność algorytmu genetycznego nie tylko jako narzędzia do strojenia hiperparametrów, ale również jako niezależnego selektora cech w zadaniach prognozowania finansowego.

Wprowadzenie twardych ograniczeń pojemności modeli oraz ścisła temporalna izolacja zbiorów treningowych i testowych pozwoliły wyeliminować przeuczenie i uzyskać trwałą mikro-sieć z współczynnikiem Sharpe'a 11.8969. Zidentyfikowany zestaw cech — RSI, Volume_Change, Daily_Range i pochodne logarytmicznych stóp zwrotu — stanowi empirycznie uzasadnioną bazę sygnałową dla systemów transakcyjnych na aktywach o analogicznym profilu zmienności.

