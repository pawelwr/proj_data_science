# Etap 2 — Eksploracja i analiza danych (Voice of Customer w e-commerce)

**Przedmiot:** Zastosowania języka Python w Data Science i Artificial Intelligence  
**Grupa:** 2 (`ecommerce`)  
**Skład zespołu:**
- Bartłomiej Marcinkiewicz
- Paweł Wroński
- Darya Sosnouskaya
- Damian Grzeszczuk

**Repozytorium GitHub:** https://github.com/pawelwr/proj_data_science

---

## Opis projektu

Celem całego projektu (Etapy 2–4) jest zbudowanie systemu analitycznego **Voice of Customer** dla sklepu odzieżowego e-commerce na bazie zbioru recenzji klientek:
- **Etap 2 (bieżący):** audyt jakości danych, eksploracyjna analiza danych (EDA) metodami omawianymi na zajęciach (statystyki opisowe, wykresy pudełkowe, histogramy z KDE, macierz korelacji, szacowanie prawdopodobieństw warunkowych, analiza tekstu TF-IDF) oraz przygotowanie wniosków pod modelowanie LLM.
- **Etap 3:** wybór i podstawowe uruchomienie gotowego modelu LLM z biblioteki HuggingFace Transformers na analizowanym zbiorze.
- **Etap 4:** fine-tuning wybranego modelu LLM (predykcja `Recommended IND` / analiza opinii), ewaluacja wyników oraz finalna prezentacja.

### Pytania badawcze (Etap 2)
1. **PB1:** Na ile ocena gwiazdkowa (`Rating`) pokrywa się z decyzją o rekomendacji (`Recommended IND`) oraz co charakteryzuje strefę graniczną (`Rating = 3`) i przypadki sprzeczne (`Rating >= 4` bez rekomendacji, `Rating <= 2` z rekomendacją)?
2. **PB2:** Które działy (`Department Name`), linie (`General` vs `General Petite`), kategorie (`Class Name`) oraz grupy wiekowe (`Age`) generują najniższe oceny i odsetek rekomendacji?
3. **PB3:** Jakie cechy recenzji (ocena, długość tekstu, obecność tekstu) wiążą się z jej pomocnością (`Positive Feedback Count`) i jakie słowa/frazy (TF-IDF) najsilniej odróżniają recenzje rekomendowane od nierekomendowanych?

---

## Źródło danych

- **Zbiór:** *Women's E-Commerce Clothing Reviews* (Kaggle)
- **URL:** https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
- **Rozmiar:** `23 486` wierszy, `11` kolumn (`10` cech właściwych + kolumna indeksowa `Unnamed: 0`)

---

## Struktura repozytorium

```text
P2_2_ecommerce/
├── README.md                 # Dokumentacja projektu dla GitHub
├── .gitignore                # Reguły wykluczeń (venv, __pycache__, itp.)
├── requirements.txt          # Wymagane biblioteki Python
├── main.py                   # Skrypt uruchomieniowy reprodukujący całe EDA
├── raport.pdf                # Raport końcowy Etapu 2
├── src/
│   ├── eda.py                # Moduł EDA: audyt, statystyki opisowe, korelacje, TF-IDF i wykresy
│   └── eda.ipynb             # Notatnik Jupyter z prezentacją wyników EDA
├── data/
│   └── Womens Clothing E-Commerce Reviews.csv
└── outputs/
    ├── 01_audit_missing.csv
    ├── 02_audit_summary.csv
    ├── 03_descriptive_stats.csv
    ├── 04_correlation_matrix.csv
    ├── 05_rating_vs_recommended.csv
    ├── 06_department_stats.csv
    ├── 07_age_group_stats.csv
    ├── 08_tfidf_top_terms.csv
    ├── 01_distributions_and_outliers.png
    ├── 02_correlation_heatmap.png
    ├── 03_rating_and_recommended.png
    ├── 04_department_and_age.png
    ├── 05_feedback_and_missing_text.png
    └── 06_tfidf_and_text_length.png
```

---

## Reprodukcja wyników

1. Utwórz lokalne środowisko wirtualne i zainstaluj zależności:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt
   ```
2. Uruchom pełny pipeline EDA:
   ```bash
   python main.py
   ```
Wszystkie tabele (`.csv`) i wykresy (`.png`) zostaną automatycznie wygenerowane w katalogu `outputs/`.
