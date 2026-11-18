# rPPG – tabele i liczby

Stan na 2026-11-18. Teoria + pomiary na danych z tego repo (UBFC z cache i `nagranie.avi`).

---

## 1. Liczba klatek a zakres tętna (Nyquist)

Z próbkowania `fps` razy na sekundę da się odtworzyć rytmy do `fps / 2` Hz (częstotliwość Nyquista).

**Maks. tętno [BPM] = fps / 2 × 60 = 30 × fps**

Fala tętna ma też 2. harmoniczną (2 × tętno). Żeby ona też się nie „zawinęła” do pasma i nie udawała
tętna: **maks. tętno = 15 × fps**.

| kl./s | odstęp między klatkami | Nyquist | maks. tętno (teoria) | maks. tętno, harmoniczna też czysta | uwagi |
|---:|---:|---:|---:|---:|---|
| 30 | 33 ms | 15 Hz | 900 BPM | 450 BPM | normalna praca kamerki |
| 25 | 40 ms | 12,5 Hz | 750 | 375 | uwaga na migotanie lamp (tabela 5) |
| 20 | 50 ms | 10 Hz | 600 | 300 | uwaga na migotanie lamp |
| 15 | 67 ms | 7,5 Hz | 450 | 225 | typowe przy słabym świetle; `nagranie.avi` |
| 12 | 83 ms | 6 Hz | 360 | **180** | próg `FPS_MIN` w demie (czerwony poniżej) |
| 10 | 100 ms | 5 Hz | 300 | 150 | każda przerwa = `MAX_GAP_S` → próbki liczone jako „dorysowane” |
| 6 | 167 ms | 3 Hz | **180** | 90 | teoretyczne minimum dla pasma 42–180 BPM |
| 5 | 200 ms | 2,5 Hz | 150 | 75 | |
| 2 | 500 ms | 1 Hz | 60 | 30 | tyle by było, gdyby matplotlib rysował w pętli głównej |

- **Pasmo demo: 42–180 BPM = 0,7–3 Hz.** Teoretycznie wystarcza 6 kl./s, z zapasem na harmoniczną 12 kl./s.
- **W praktyce granicę wyznaczają przerwy, nie Nyquist.** Poniżej 10 kl./s każda przerwa przekracza 100 ms
  (`MAX_GAP_S`), więc prawie żadna próbka nie liczy się jako zmierzona.
- **Przeliczanie na równe 30 Hz (spline) nie dodaje informacji.** Kamerka 10 kl./s dalej niesie najwyżej 5 Hz.
- **Dolna granica tętna nie zależy od fps**, tylko od długości okna (tabela 2).
- **Dlaczego w słabym świetle spada fps:** kamerka wydłuża czas naświetlania, a klatka nie może trwać krócej
  niż jej naświetlanie (np. 66 ms naświetlania → max 15 kl./s).

---

## 2. Długość okna a rozdzielczość

**Rozdzielczość [BPM] = 60 / długość okna [s]**

Intuicja: w 8 s przy 60 BPM mieści się 8 uderzeń, przy 67,5 BPM – 9. Nic pomiędzy: dwa rytmy, które
przez całe okno rozjadą się o mniej niż jedno uderzenie, wyglądają tak samo. Każde dodatkowe
uderzenie w oknie to +60/T BPM.

| okno | rozdzielczość (1/T) | rozdzielenie dwóch rytmów naraz (okno Hanna ≈ 2/T) | uderzeń w oknie przy 42 / 60 / 120 BPM | pierwszy wynik po |
|---:|---:|---:|---:|---:|
| 6 s | 10 BPM | ~20 BPM | 4,2 / 6 / 12 | 6 s |
| **8 s** (obecnie) | **7,5 BPM** | ~15 BPM | 5,6 / 8 / 16 | 8 s |
| 10 s | 6 BPM | ~12 BPM | 7 / 10 / 20 | 10 s |
| 12 s | 5 BPM | ~10 BPM | 8,4 / 12 / 24 | 12 s |
| 15 s | 4 BPM | ~8 BPM | 10,5 / 15 / 30 | 15 s |
| 20 s | 3 BPM | ~6 BPM | 14 / 20 / 40 | 20 s |

Dwie różne rzeczy:
- **Rozdzielenie dwóch rytmów obecnych naraz** (tętno + szczyt od oddechu): ok. 2/T, bo okno Hanna
  poszerza szczyty. To cena za brak sztucznych rytmów na brzegach okna.
- **Odczyt położenia jednego czystego szczytu:** dokładniej niż 1/T. Dopełnienie zerami (FFT na
  16384 próbkach) próbkuje widmo co ~0,1 BPM, więc wierzchołek da się odczytać precyzyjnie. Szum
  przesuwa go jednak o ułamek szerokości szczytu. Dlatego zgodne obszary różnią się zwykle o 2–5 BPM.

**Skutek w kodzie:** `AGREE_BPM = 60 / WINDOW_S` (= 7,5 BPM przy 8 s). Szczytów bliższych niż
rozdzielczość okna nie da się uznać za różne rytmy.

**Koszt dłuższego okna:**
- dłużej czekasz na pierwszy wynik,
- wynik to średnia z całego okna, więc wolniej reaguje na zmianę tętna,
- tętno zmienia się w oknie samo (oddech: kilka BPM), więc powyżej ~15 s szczyt i tak się rozmywa.

---

## 3. Długość okna a błąd – pomiar na UBFC

Skrypt: `scripts/window_length_experiment.py --cache-dir <folder z subjectN.npz>`

**Dane i metoda:**
- Nagrania: UBFC subject1, 3, 4, 5, 8 (46–68 s każde), okna co 1 s.
- Odniesienie: tętno z PPG pulsoksymetru w tym samym oknie.
- Pominięte okna, w których samo odniesienie było niepewne (wynik z widma i wynik z liczenia
  uderzeń różnią się o > 5 BPM) albo zmierzonych było < 90 % próbek. To te same zasady co w pipeline.
- GREEN = dokładnie metoda z `live_demo.py`. POS = `rppg.methods.pos`.

| okno | okien | GREEN: średni błąd | GREEN: błędy > 10 BPM | GREEN: wynik ×2 lub ×½ (harmoniczna) | POS: średni błąd | POS: błędy > 10 BPM |
|---:|---:|---:|---:|---:|---:|---:|
| 6 s | 234 | 3,6 BPM | 7 % | 1 | 1,2 BPM | 0 % |
| **8 s** | 214 | **3,2 BPM** | 7 % | 4 | **0,8 BPM** | 0 % |
| 10 s | 192 | 2,4 BPM | 4 % | 4 | 1,0 BPM | 2 % |
| 12 s | 177 | 2,1 BPM | 4 % | 3 | 0,9 BPM | 2 % |
| 15 s | 156 | 0,9 BPM | 3 % | 0 | 0,7 BPM | 3 % |
| 20 s | 142 | 1,1 BPM | 4 % | 0 | 0,8 BPM | 4 % |

**Wnioski:**
- **8 → 10 s** dla GREEN: błąd −25 % (3,2 → 2,4 BPM), duże pomyłki 7 % → 4 %. Koszt: wynik 2 s
  później i wolniejsza reakcja na zmianę tętna. W UBFC ludzie siedzą spokojnie, więc tego kosztu
  tabela nie pokazuje.
- **Powyżej ~15 s** zysk się kończy.
- **Metoda daje więcej niż okno:** POS przy 8 s (0,8 BPM) jest lepszy niż GREEN przy 20 s. GREEN
  reaguje na każdą zmianę jasności (ruch, światło). POS usuwa zmiany wspólne dla R, G, B.
- **Podwojenie wyniku przez harmoniczną się zdarza:** 4 z 214 okien przy 8 s (GREEN).

**Zastrzeżenia:**
- To tylko 5 osób po ok. minutę, a okna na siebie zachodzą (nie są niezależne). Liczby są
  orientacyjne: np. 15 s vs 20 s to już szum.
- `config.py` mówi, że zasady okien ustala się przed patrzeniem na wyniki. Jeśli `window_s` w Config
  zostanie zmienione na podstawie tej tabeli, trzeba napisać w pracy, że wybrano je na tych 5 osobach.

---

## 4. Zgodność obszarów i 2. harmoniczna – `nagranie.avi`

**Nagranie:** 45 s, 15 kl./s, 640×480, bezstratne FFV1. Tętno wg dema 58–67 BPM. Analiza co 4 klatki
(138 okien po 8 s).

**Rozrzut szczytów 3 obszarów** (max − min): mediana 2,5 BPM, 75 % okien ≤ 5,1 BPM,
90 % okien ≤ 22,8 BPM, maksimum 69 BPM. Rozkład jest dwubiegunowy: obszary albo się zgadzają
(kilka BPM), albo któryś złapał zupełnie inny szczyt (> 20 BPM).

| próg `AGREE_BPM` | okien „NIEZGODNE” |
|---:|---:|
| 5 BPM (stary) | 26 % |
| **7,5 BPM (= 60 / 8 s, obecny)** | **18 %** |
| 10 BPM | 17 % |
| 15 BPM | 14 % |

**2. harmoniczna** (szczyt przy 2 × tętno względem głównego szczytu): mediana 35 %,
90 % okien ≤ 43 %, maksimum 65 %. Na tym nagraniu nigdy nie przebiła głównego szczytu.

---

## 5. Migotanie lamp (100 Hz) a liczba klatek

Lampy zasilane z sieci 50 Hz migoczą 100 razy na sekundę. Przy próbkowaniu `fps` widać to jako rytm
o częstotliwości „odległość 100 Hz od najbliższej wielokrotności fps” (aliasing). Jeśli ta odległość
wypada w 0,7–3 Hz, migotanie udaje puls 42–180 BPM.

| środek strefy (100 / k) | niebezpieczne kl./s (migotanie trafia w 42–180 BPM) |
|---:|---|
| 25 | 24,25–24,82 i 25,18–25,75 |
| 20 | 19,40–19,86 i 20,14–20,60 |
| 16,67 | 16,17–16,54 i 16,79–17,16 |
| 14,29 | 13,86–14,18 i 14,39–14,71 |
| 12,5 | 12,13–12,41 i 12,59–12,87 |
| 11,11 | 10,78–11,03 i 11,19–11,44 |
| 10 | 10,07–10,30 (i analogicznie poniżej 10) |

- **Dokładnie przy 100/k** migotanie ląduje w 0 Hz i usuwa je detrend. Groźne jest **otoczenie
  ±0,2–0,75 kl./s**.
- **To dokładnie te wartości, do których spada kamerka w słabym świetle** (15, 12,5, 10…).
- **Ratunek:**
  - tryb 50 Hz kamerki (`power_line_frequency=1`) – naświetlanie trwa wielokrotność 10 ms, więc
    migotanie się uśrednia,
  - światło dzienne albo lampa bez migotania.

---

## 6. Druga harmoniczna – skąd i kiedy groźna

**Skąd:** fala tętna nie jest sinusoidą (szybki wzrost przy wyrzucie krwi, wolny spadek, ząbek od
zamknięcia zastawki aorty). FFT rozkłada ją na szczyty przy 1×, 2×, 3× tętna, podobnie jak
alikwoty struny gitary.

**Groźna, gdy harmoniczna przebije główny szczyt** – wtedy wynik wychodzi podwojony (np. 120 zamiast
60). Dwa przypadki:
- ruch albo szum osłabi główny szczyt,
- tętno jest blisko dolnej granicy pasma (np. 45 BPM): filtr przycina główny szczyt, a harmoniczna
  przy 90 BPM przechodzi w całości.

**Dotyczy tylko tętna ≤ 90 BPM.** Dla wyższego harmoniczna leży powyżej 180 BPM, poza pasmem, i
szukanie szczytu jej nie widzi.

**Zabezpieczenie (niezaimplementowane):** po znalezieniu najwyższego szczytu f sprawdzić f/2. Jeśli
f/2 ≥ 42 BPM i jest tam wyraźny szczyt (np. ≥ 50 % wysokości), wybrać f/2.

---

## 7. Pułapki – lista kontrolna

1. **Automatyka kamerki:**
   - auto-ekspozycja w ciemności obniża fps,
   - auto balans bieli i wzmocnienie zmieniają kolor w trakcie pomiaru (skoki w sygnale),
   - sprawdzenie i ręczne ustawienie: `v4l2-ctl -d /dev/video0 --list-ctrls`, ustawienia
     `exposure_dynamic_framerate`, `white_balance_automatic`, `power_line_frequency`.
2. **Mało światła:** niższy fps, więcej szumu, strefy migotania (tabela 5).
3. **Puls to ~0,1–0,5 poziomu na 255.** Widać go tylko dzięki uśrednianiu ~1000 pikseli. Twarz
   daleko = mniej pikseli = gorzej. Siedzieć ~50–70 cm od kamery.
4. **Kompresja nagrań (H.264, MJPEG) zjada puls.** Nagrywać bezstratnie (FFV1, jak `nagranie.avi`).
5. **Ruch, mówienie, uśmiech** to największe źródło błędów. GREEN nie ma przed nimi obrony, POS/CHROM
   częściowo tak.
6. **Wynik na żywo nie jest walidacją.** Na prezentacji obok kamery: pulsoksymetr na palcu albo zegarek.
