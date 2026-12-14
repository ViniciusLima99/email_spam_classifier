"""Treina o classificador de spam a partir de um CSV com texto e rótulo.

Uso:
    python train.py data/spam.csv --text-col text --label-col label

O rótulo pode ser "spam"/"ham" ou 1/0. Os arquivos treinados são salvos em models/.
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

MODELS_DIR = Path(__file__).parent / "models"


def load_dataset(path, text_col, label_col):
    df = pd.read_csv(path, encoding_errors="ignore")
    df = df[[text_col, label_col]].dropna()
    labels = df[label_col].astype(str).str.strip().str.lower()
    y = labels.map({"spam": 1, "1": 1, "ham": 0, "0": 0})
    mask = y.notna()
    return df.loc[mask, text_col].astype(str), y[mask].astype(int)


def train(texts, labels, test_size=0.2, seed=42):
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )
    vectorizer = TfidfVectorizer(stop_words="english", max_features=10_000)
    model = MultinomialNB()
    model.fit(vectorizer.fit_transform(x_train), y_train)

    preds = model.predict(vectorizer.transform(x_test))
    print(classification_report(y_test, preds, target_names=["normal", "spam"], digits=3))
    print("Matriz de confusão (linhas = real, colunas = previsto):")
    print(confusion_matrix(y_test, preds))
    return model, vectorizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    args = parser.parse_args()

    texts, labels = load_dataset(args.csv, args.text_col, args.label_col)
    print(f"{len(texts)} exemplos, {labels.mean():.1%} de spam")
    model, vectorizer = train(texts, labels)

    MODELS_DIR.mkdir(exist_ok=True)
    with open(MODELS_DIR / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(MODELS_DIR / "vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Modelo salvo em {MODELS_DIR}")


if __name__ == "__main__":
    main()
