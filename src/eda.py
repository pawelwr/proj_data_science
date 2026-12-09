from pathlib import Path
import html
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer


AGE_BINS = [17, 29, 39, 49, 59, 69, 100]
AGE_LABELS = ["18–29", "30–39", "40–49", "50–59", "60–69", "70+"]

PALETTE = {
    "primary": "#1f4e79",
    "secondary": "#4f81bd",
    "accent": "#c0504d",
    "gray": "#7f7f7f",
    "warn": "#d97706",
}


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def clean_text(text: str) -> str:
    text = html.unescape(str(text)).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_and_prepare(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(data_path)
    df = raw.drop(columns=["Unnamed: 0"], errors="ignore").copy()

    df["Division Name Clean"] = df["Division Name"].replace({"Initmates": "Intimates"})
    df["Has Text"] = df["Review Text"].notna()
    df["Has Title"] = df["Title"].notna()
    df["Char Length"] = df["Review Text"].fillna("").str.len()
    df["Word Count"] = df["Review Text"].fillna("").str.split().str.len()
    df["Is Truncated 500"] = df["Char Length"] >= 500
    df["Has HTML Entity"] = df["Review Text"].fillna("").str.contains(r"&[a-zA-Z0-9#]+;", regex=True)
    df["Age Group"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    return raw, df


def build_audit_tables(raw: pd.DataFrame, df: pd.DataFrame, output_dir: Path) -> None:
    missing_df = pd.DataFrame({
        "column": raw.columns,
        "dtype": raw.dtypes.astype(str).values,
        "missing_count": raw.isnull().sum().values,
        "missing_pct": (raw.isnull().mean() * 100).round(2).values,
        "nunique": raw.nunique(dropna=True).values,
    })
    missing_df.to_csv(output_dir / "01_audit_missing.csv", index=False)

    exact_dups = int(df.duplicated(subset=raw.columns.drop("Unnamed: 0", errors="ignore")).sum())
    text_dups = int(df.loc[df["Has Text"], "Review Text"].duplicated().sum())
    paradox_high = int(((df["Rating"] >= 4) & (df["Recommended IND"] == 0)).sum())
    paradox_low = int(((df["Rating"] <= 2) & (df["Recommended IND"] == 1)).sum())
    rating3_n = int((df["Rating"] == 3).sum())

    summary_rows = [
        ("Liczba wierszy", len(df)),
        ("Liczba kolumn (po usunięciu Unnamed: 0)", len(raw.columns) - 1),
        ("Dokładne duplikaty wierszy", exact_dups),
        ("Zduplikowane teksty recenzji (non-null)", text_dups),
        ("Unikalne produkty (Clothing ID)", int(df["Clothing ID"].nunique())),
        ("Produkty z dokładnie 1 recenzją", int((df["Clothing ID"].value_counts() == 1).sum())),
        ("Braki Review Text (n / %)", f"{int((~df['Has Text']).sum())} ({(~df['Has Text']).mean()*100:.2f}%)"),
        ("Braki Title (n / %)", f"{int((~df['Has Title']).sum())} ({(~df['Has Title']).mean()*100:.2f}%)"),
        ("Braki kategorii (Division/Dept/Class)", int(df["Department Name"].isnull().sum())),
        ("Literówka Division Name = 'Initmates'", int((df["Division Name"] == "Initmates").sum())),
        ("Recenzje z tekstem >= 500 znaków (ucięte w źródle)", f"{int(df['Is Truncated 500'].sum())} ({df.loc[df['Has Text'], 'Is Truncated 500'].mean()*100:.2f}%)"),
        ("Recenzje zawierające encje HTML", int(df["Has HTML Entity"].sum())),
        ("P(Recommended IND = 1)", f"{df['Recommended IND'].mean():.4f} ({df['Recommended IND'].mean()*100:.2f}%)"),
        ("Strefa graniczna Rating = 3", f"{rating3_n} ({rating3_n/len(df)*100:.2f}%)"),
        ("Sprzeczne: Rating >= 4 i Recommended = 0", paradox_high),
        ("Sprzeczne: Rating <= 2 i Recommended = 1", paradox_low),
        ("Recenzje z Positive Feedback = 0", f"{int((df['Positive Feedback Count'] == 0).sum())} ({(df['Positive Feedback Count'] == 0).mean()*100:.2f}%)"),
    ]
    pd.DataFrame(summary_rows, columns=["metric", "value"]).to_csv(output_dir / "02_audit_summary.csv", index=False)


def build_descriptive_and_corr_tables(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    num_cols = ["Age", "Rating", "Recommended IND", "Positive Feedback Count", "Char Length", "Word Count"]
    num_df = df[num_cols]

    desc = pd.DataFrame({
        "mean": num_df.mean(),
        "median": num_df.median(),
        "mode": num_df.mode().iloc[0],
        "std": num_df.std(),
        "var": num_df.var(),
        "range": num_df.max() - num_df.min(),
        "skew": num_df.skew(),
        "kurtosis": num_df.kurt(),
        "min": num_df.min(),
        "Q1_25%": num_df.quantile(0.25),
        "Q3_75%": num_df.quantile(0.75),
        "max": num_df.max(),
    }).round(2)
    desc.index.name = "feature"
    desc.reset_index().to_csv(output_dir / "03_descriptive_stats.csv", index=False)

    corr = num_df.corr().round(3)
    corr.index.name = "feature"
    corr.reset_index().to_csv(output_dir / "04_correlation_matrix.csv", index=False)
    return corr


def build_group_tables(df: pd.DataFrame, output_dir: Path) -> None:
    ct = pd.crosstab(df["Rating"], df["Recommended IND"])
    ct_out = pd.DataFrame({
        "Rating": ct.index,
        "Not_Recommended_0": ct[0].values,
        "Recommended_1": ct[1].values,
        "Total": ct.sum(axis=1).values,
        "P_Recommended_given_Rating": (ct[1] / ct.sum(axis=1)).round(4).values,
        "Share_Of_Dataset_Pct": (ct.sum(axis=1) / len(df) * 100).round(2).values,
    })
    ct_out.to_csv(output_dir / "05_rating_vs_recommended.csv", index=False)

    dept = (
        df.dropna(subset=["Department Name"])
        .groupby("Department Name")
        .agg(
            n=("Rating", "count"),
            share_pct=("Rating", lambda s: len(s) / len(df) * 100),
            rating_mean=("Rating", "mean"),
            rating_median=("Rating", "median"),
            rating_std=("Rating", "std"),
            p_recommended=("Recommended IND", "mean"),
            feedback_mean=("Positive Feedback Count", "mean"),
            age_mean=("Age", "mean"),
        )
        .sort_values("p_recommended")
        .round(3)
        .reset_index()
    )
    dept.to_csv(output_dir / "06_department_stats.csv", index=False)

    age_tbl = (
        df.groupby("Age Group", observed=False)
        .agg(
            n=("Rating", "count"),
            share_pct=("Rating", lambda s: len(s) / len(df) * 100),
            rating_mean=("Rating", "mean"),
            p_recommended=("Recommended IND", "mean"),
            feedback_mean=("Positive Feedback Count", "mean"),
            word_count_mean=("Word Count", "mean"),
        )
        .round(3)
        .reset_index()
    )
    age_tbl.to_csv(output_dir / "07_age_group_stats.csv", index=False)


def build_tfidf_table(df: pd.DataFrame, output_dir: Path, top_n: int = 12) -> pd.DataFrame:
    texts = df.loc[df["Has Text"], ["Review Text", "Recommended IND"]].copy()
    texts["clean"] = texts["Review Text"].map(clean_text)

    extra_stops = {"dress", "top", "shirt", "pants", "sweater", "skirt", "jeans", "im", "ive", "dont", "didnt"}
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=3000,
        min_df=10,
    )
    tfidf_matrix = vectorizer.fit_transform(texts["clean"])
    vocab = np.array(vectorizer.get_feature_names_out())

    mask_rec = (texts["Recommended IND"] == 1).to_numpy()
    mean_rec = np.asarray(tfidf_matrix[mask_rec].mean(axis=0)).ravel()
    mean_not = np.asarray(tfidf_matrix[~mask_rec].mean(axis=0)).ravel()

    valid = np.array([w not in extra_stops for w in vocab])
    diff = mean_not - mean_rec

    idx_not = np.argsort(np.where(valid, diff, -np.inf))[::-1][:top_n]
    idx_rec = np.argsort(np.where(valid, -diff, -np.inf))[::-1][:top_n]

    rows = []
    for i in idx_not:
        rows.append({
            "segment": "Nierekomendowane (0)",
            "term": vocab[i],
            "tfidf_not_rec": round(float(mean_not[i]), 4),
            "tfidf_rec": round(float(mean_rec[i]), 4),
            "diff": round(float(diff[i]), 4),
        })
    for i in idx_rec:
        rows.append({
            "segment": "Rekomendowane (1)",
            "term": vocab[i],
            "tfidf_not_rec": round(float(mean_not[i]), 4),
            "tfidf_rec": round(float(mean_rec[i]), 4),
            "diff": round(float(diff[i]), 4),
        })

    tfidf_df = pd.DataFrame(rows)
    tfidf_df.to_csv(output_dir / "08_tfidf_top_terms.csv", index=False)
    return tfidf_df


def plot_distributions_and_outliers(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    x = df["Age"]
    sns.histplot(x, bins=25, kde=True, color=PALETTE["secondary"], ax=axes[0])
    axes[0].axvline(x.mean(), color=PALETTE["accent"], linewidth=1.6, label=f"Średnia: {x.mean():.1f}")
    axes[0].axvline(x.median(), color=PALETTE["primary"], linestyle="-.", linewidth=1.6, label=f"Mediana: {x.median():.0f}")
    axes[0].axvline(x.mean() + x.std(), color=PALETTE["gray"], linestyle="--", linewidth=1.2, label=f"±1 std ({x.std():.1f})")
    axes[0].axvline(x.mean() - x.std(), color=PALETTE["gray"], linestyle="--", linewidth=1.2)
    axes[0].set_xlabel("Wiek klientki (Age)")
    axes[0].set_ylabel("Liczba recenzji")
    axes[0].set_title("Rozkład wieku (histogram + KDE, średnia, mediana, ±1 std)")
    axes[0].legend(frameon=False, fontsize=8.5)

    box_df = df[["Age", "Word Count", "Positive Feedback Count"]].rename(columns={
        "Age": "Age\n(lata)",
        "Word Count": "Word Count\n(słowa)",
        "Positive Feedback Count": "Positive Feedback\n(głosy)",
    })
    sns.boxplot(data=box_df, orient="h", palette="crest", ax=axes[1], fliersize=2.5)
    axes[1].set_xlabel("Wartość cechy")
    axes[1].set_title("Wykresy pudełkowe (boxplot) — kwartyle i wartości odstające")

    fig.tight_layout()
    fig.savefig(output_dir / "01_distributions_and_outliers.png", bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(corr: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        square=True,
        ax=ax,
    )
    ax.set_title("Macierz korelacji cech numerycznych (df.corr())")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "02_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_rating_and_recommended(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    ct = pd.crosstab(df["Rating"], df["Recommended IND"])
    x = np.arange(len(ct.index))

    axes[0].bar(x, ct[1], color=PALETTE["primary"], label="Rekomendowane (1)")
    axes[0].bar(x, ct[0], bottom=ct[1], color=PALETTE["accent"], label="Nierekomendowane (0)")
    for i, r in enumerate(ct.index):
        total = ct.loc[r].sum()
        p_rec = ct.loc[r, 1] / total
        axes[0].text(i, total + 250, f"{total:,}\n(P={p_rec:.2f})".replace(",", " "),
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(ct.index.astype(str))
    axes[0].set_xlabel("Ocena gwiazdkowa (Rating)")
    axes[0].set_ylabel("Liczba recenzji")
    axes[0].set_ylim(0, ct.sum(axis=1).max() * 1.18)
    axes[0].set_title("Rozkład Rating oraz P(Recommended=1 | Rating)")
    axes[0].legend(frameon=False, loc="upper left")

    seg_counts = pd.Series({
        "Spójne pozytywne\n(Rating 4–5, Rek=1)": int(((df["Rating"] >= 4) & (df["Recommended IND"] == 1)).sum()),
        "Spójne negatywne\n(Rating 1–2, Rek=0)": int(((df["Rating"] <= 2) & (df["Recommended IND"] == 0)).sum()),
        "Strefa graniczna\n(Rating = 3)": int((df["Rating"] == 3).sum()),
        "Sprzeczne\n(Rating≥4 & Rek=0\nlub Rating≤2 & Rek=1)": int(
            (((df["Rating"] >= 4) & (df["Recommended IND"] == 0)) | ((df["Rating"] <= 2) & (df["Recommended IND"] == 1))).sum()
        ),
    })
    colors = [PALETTE["primary"], PALETTE["secondary"], PALETTE["warn"], PALETTE["accent"]]
    bars = axes[1].barh(seg_counts.index[::-1], seg_counts.values[::-1], color=colors[::-1])
    for bar, val in zip(bars, seg_counts.values[::-1]):
        pct = val / len(df) * 100
        axes[1].text(val + 250, bar.get_y() + bar.get_height() / 2,
                     f"{val:,} ({pct:.1f}%)".replace(",", " "), va="center", fontsize=9, fontweight="bold")
    axes[1].set_xlim(0, seg_counts.max() * 1.28)
    axes[1].set_xlabel("Liczba recenzji")
    axes[1].set_title("Spójność etykiet Rating vs Recommended IND")

    fig.tight_layout()
    fig.savefig(output_dir / "03_rating_and_recommended.png", bbox_inches="tight")
    plt.close(fig)


def plot_department_and_age(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    dept = (
        df.dropna(subset=["Department Name"])
        .groupby("Department Name")
        .agg(n=("Rating", "count"), rec_pct=("Recommended IND", lambda s: s.mean() * 100))
        .sort_values("rec_pct")
    )
    global_rec = df["Recommended IND"].mean() * 100
    colors_d = [PALETTE["accent"] if v < global_rec else PALETTE["primary"] for v in dept["rec_pct"]]
    bars = axes[0].barh(dept.index, dept["rec_pct"], color=colors_d)
    axes[0].axvline(global_rec, color=PALETTE["gray"], linestyle="--", linewidth=1.2, label=f"Średnia globalna ({global_rec:.1f}%)")
    for bar, (_, row) in zip(bars, dept.iterrows()):
        axes[0].text(row["rec_pct"] + 0.6, bar.get_y() + bar.get_height() / 2,
                     f"{row['rec_pct']:.1f}% (n={int(row['n']):,})".replace(",", " "), va="center", fontsize=8.5)
    axes[0].set_xlim(65, 96)
    axes[0].set_xlabel("Odsetek rekomendacji (%)")
    axes[0].set_title("Rekomendacje wg działu (Department Name)")
    axes[0].legend(frameon=False, loc="lower right")

    age_stats = df.groupby("Age Group", observed=False).agg(
        rec_pct=("Recommended IND", lambda s: s.mean() * 100),
        fb_mean=("Positive Feedback Count", "mean"),
    )
    x = np.arange(len(age_stats))
    bars_a = axes[1].bar(x, age_stats["rec_pct"], color=PALETTE["primary"], width=0.55, label="Rekomendacje (%)")
    for bar, v in zip(bars_a, age_stats["rec_pct"]):
        axes[1].text(bar.get_x() + bar.get_width() / 2, 75.6, f"{v:.1f}%", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold", color="white")
    axes[1].set_ylim(75, 90)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(age_stats.index)
    axes[1].set_xlabel("Grupa wiekowa")
    axes[1].set_ylabel("Odsetek rekomendacji (%)", color=PALETTE["primary"])

    ax2 = axes[1].twinx()
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, age_stats["fb_mean"], color=PALETTE["accent"], marker="o", linewidth=2, label="Śr. Positive Feedback")
    ax2.set_ylabel("Średni Positive Feedback Count", color=PALETTE["accent"])
    ax2.set_ylim(1.5, 3.5)
    axes[1].set_title("Rekomendacje i pomocność recenzji wg wieku")

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, frameon=False, loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_dir / "04_department_and_age.png", bbox_inches="tight")
    plt.close(fig)


def plot_feedback_and_missing_text(df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    fb_by_rating = df.groupby("Rating")["Positive Feedback Count"].mean()
    colors = [PALETTE["accent"], PALETTE["accent"], PALETTE["warn"], PALETTE["secondary"], PALETTE["primary"]]
    bars = axes[0].bar(fb_by_rating.index.astype(str), fb_by_rating.values, color=colors, width=0.58)
    for bar, val in zip(bars, fb_by_rating.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0, 4.0)
    axes[0].set_xlabel("Ocena gwiazdkowa (Rating)")
    axes[0].set_ylabel("Średni Positive Feedback Count")
    axes[0].set_title("Efekt negativity bias: pomocność recenzji wg Rating")

    mnar = df.groupby("Has Text").agg(
        rating_mean=("Rating", "mean"),
        rec_pct=("Recommended IND", lambda s: s.mean() * 100),
    )
    labels = ["Brak tekstu\n(n = 845)", "Z tekstem\n(n = 22 641)"]
    x = np.arange(2)
    w = 0.35
    b1 = axes[1].bar(x - w / 2, mnar["rec_pct"].values, width=w, color=PALETTE["primary"], label="Rekomendacje (%)")
    axes[1].set_ylim(70, 100)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Odsetek rekomendacji (%)", color=PALETTE["primary"])
    for bar, v in zip(b1, mnar["rec_pct"].values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    ax2 = axes[1].twinx()
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    b2 = ax2.bar(x + w / 2, mnar["rating_mean"].values, width=w, color=PALETTE["warn"], label="Średni Rating")
    ax2.set_ylim(3.5, 5.0)
    ax2.set_ylabel("Średnia ocena Rating", color=PALETTE["warn"])
    for bar, v in zip(b2, mnar["rating_mean"].values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, 71, "", ha="center")
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.04, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, frameon=False, loc="upper right", fontsize=8.5)
    axes[1].set_title("Braki tekstu (MNAR): recenzje z tekstem vs bez tekstu")

    fig.tight_layout()
    fig.savefig(output_dir / "05_feedback_and_missing_text.png", bbox_inches="tight")
    plt.close(fig)


def plot_tfidf_and_text_length(df: pd.DataFrame, tfidf_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    texts = df.loc[df["Has Text"]]

    sns.histplot(texts["Char Length"], bins=35, kde=True, color=PALETTE["secondary"], ax=axes[0])
    axes[0].axvline(500, color=PALETTE["accent"], linestyle="--", linewidth=1.6, label="Limit formularza: 500 znaków\n(16,2% tekstów uciętych)")
    axes[0].set_xlabel("Długość recenzji (liczba znaków)")
    axes[0].set_ylabel("Liczba recenzji")
    axes[0].set_title("Rozkład długości Review Text (gotowość pod LLM)")
    axes[0].legend(frameon=False, loc="upper left")

    top_not = tfidf_df[tfidf_df["segment"] == "Nierekomendowane (0)"].head(8)
    top_rec = tfidf_df[tfidf_df["segment"] == "Rekomendowane (1)"].head(8)
    combined = pd.concat([top_not, top_rec], ignore_index=True).sort_values("diff")
    colors = [PALETTE["primary"] if d < 0 else PALETTE["accent"] for d in combined["diff"]]
    axes[1].barh(combined["term"], combined["diff"], color=colors)
    axes[1].axvline(0, color=PALETTE["gray"], linewidth=1.0)
    axes[1].set_xlabel("Różnica średniej wagi TF-IDF (← Rekomendowane | Nierekomendowane →)")
    axes[1].set_title("Analiza tekstu TF-IDF: słowa odróżniające klasy (L4)")

    fig.tight_layout()
    fig.savefig(output_dir / "06_tfidf_and_text_length.png", bbox_inches="tight")
    plt.close(fig)


def run_eda(data_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    raw, df = load_and_prepare(data_path)
    build_audit_tables(raw, df, output_dir)
    corr = build_descriptive_and_corr_tables(df, output_dir)
    build_group_tables(df, output_dir)
    tfidf_df = build_tfidf_table(df, output_dir)

    plot_distributions_and_outliers(df, output_dir)
    plot_correlation_heatmap(corr, output_dir)
    plot_rating_and_recommended(df, output_dir)
    plot_department_and_age(df, output_dir)
    plot_feedback_and_missing_text(df, output_dir)
    plot_tfidf_and_text_length(df, tfidf_df, output_dir)

    print(f"EDA zakończone. Zapisano 8 tabel CSV i 6 wykresów PNG w: {output_dir}")
