import os
import json
import random
import joblib
import numpy as np

from datasets import load_dataset
from razdel import sentenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.pipeline import FeatureUnion, Pipeline


# =========================
# НАСТРОЙКИ
# =========================

LLMTRACE_DATASET = "iitolstykh/LLMTrace_classification"
COAT_DATASET = "RussianNLP/coat"

# Лимиты документов (чтобы обучение не занимало слишком много памяти и времени)
LLMTRACE_TRAIN_DOCS = 80_000
LLMTRACE_TEST_DOCS = 15_000

COAT_TRAIN_DOCS = 80_000
COAT_TEST_DOCS = 15_000

# Ограничение на итоговое число предложений (0 = без лимита)
MAX_TRAIN_SENTENCES = 350_000
MAX_TEST_SENTENCES = 80_000

MAX_WORD_FEATURES = 200_000
MAX_CHAR_FEATURES = 120_000
WORD_NGRAM_RANGE = (1, 2)
CHAR_NGRAM_RANGE = (3, 5)

RANDOM_SEED = 42
MODEL_PATH = "logreg_sentence_detector.joblib"
THRESHOLD = 0.5

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# =========================
# ПОДГОТОВКА ДАННЫХ
# =========================

def normalize_label(value):
    """Приводит метки к бинарному виду: human -> 0, ai/machine -> 1."""
    if isinstance(value, (int, np.integer, float, np.floating)):
        return 1 if int(value) != 0 else 0

    norm = str(value).strip().lower()
    if norm in ("human", "0", "false", "no"):
        return 0
    if norm in ("ai", "machine", "generated", "llm", "1", "true", "yes"):
        return 1

    raise ValueError(f"Неизвестная метка класса: {value!r}")


def detect_text_and_label_columns(split_ds):
    """Автоматически определяет колонки текста и метки в датасете."""
    cols = split_ds.column_names

    text_candidates = ("text", "content", "body", "sentence", "document")
    label_candidates = ("label", "labels", "is_ai", "class", "target", "category")

    text_col = next((c for c in text_candidates if c in cols), None)
    label_col = next((c for c in label_candidates if c in cols), None)

    if text_col is None or label_col is None:
        raise ValueError(
            f"Не удалось определить колонки текста/метки. Доступные колонки: {cols}"
        )

    return text_col, label_col


def filter_supported_languages(split_ds, allowed_langs=("ru", "rus", "russian", "en", "eng", "english")):
    """Оставляет записи на поддерживаемых языках (русский и английский), если есть колонка языка."""
    for lang_col in ("lang", "language"):
        if lang_col in split_ds.column_names:
            try:
                filtered = split_ds.filter(
                    lambda x: str(x.get(lang_col, "")).strip().lower() in allowed_langs
                )
                if len(filtered) > 0:
                    print(f"  Оставлены языки RU + EN по колонке '{lang_col}': {len(filtered):,} строк.")
                    return filtered
            except Exception as err:
                print(f"  [WARN] Не удалось отфильтровать по '{lang_col}': {err}")
    return split_ds


def split_into_sentences(text):
    """Разбивает текст на предложения и отсекает слишком короткие фрагменты."""
    if not isinstance(text, str):
        return []

    text = text.strip()
    if not text:
        return []

    sentences = [
        item.text.strip()
        for item in sentenize(text)
        if item.text.strip()
    ]

    return [s for s in sentences if len(s) >= 10]


def dataset_to_sentences(split_ds, max_docs=None, dataset_label=""):
    """Преобразует сплит датасета в пары (предложение, метка 0/1)."""
    if split_ds is None or len(split_ds) == 0:
        return [], np.asarray([], dtype=np.int32)

    split_ds = filter_supported_languages(split_ds)

    if max_docs is not None and len(split_ds) > max_docs:
        indices = np.random.choice(len(split_ds), size=max_docs, replace=False)
        split_ds = split_ds.select(sorted(indices.tolist()))

    text_col, label_col = detect_text_and_label_columns(split_ds)

    texts = []
    labels = []
    skipped = 0

    for row in split_ds:
        try:
            label = normalize_label(row[label_col])
        except ValueError:
            skipped += 1
            continue

        text = row[text_col]
        for sentence in split_into_sentences(text):
            texts.append(sentence)
            labels.append(label)

    if skipped:
        print(f"  [{dataset_label}] Пропущено строк с неизвестной меткой: {skipped}")

    print(f"  [{dataset_label}] Получено предложений: {len(texts):,}")
    return texts, np.asarray(labels, dtype=np.int32)


def load_coat_splits(coat_dataset_name):
    """
    Загружает RussianNLP/coat и возвращает (train_split, test_split).
    Учитывает возможные названия сплитов или конфигураций.
    """
    print(f"\nЗагружаем датасет {coat_dataset_name}...")
    try:
        ds = load_dataset(coat_dataset_name)
    except ValueError:
        # Если у датасета есть именованные конфигурации, пробуем стандартные/первую доступную
        from datasets import get_dataset_config_names
        configs = get_dataset_config_names(coat_dataset_name)
        print("  Доступные конфигурации CoAT:", configs)
        preferred = next(
            (c for c in configs if "detection" in c.lower() or "binary" in c.lower()),
            configs[0]
        )
        print(f"  Используем конфигурацию: {preferred}")
        ds = load_dataset(coat_dataset_name, preferred)

    print("  Сплиты CoAT:", list(ds.keys()))

    train_split = ds.get("train")
    test_split = ds.get("test") or ds.get("validation") or ds.get("val")

    if train_split is not None and test_split is None:
        split_ratio = ds["train"].train_test_split(test_size=0.15, seed=RANDOM_SEED)
        train_split = split_ratio["train"]
        test_split = split_ratio["test"]

    return train_split, test_split


def cap_sentences(texts, labels, max_sentences, seed=RANDOM_SEED):
    """При необходимости ограничивает размер выборки со стратификацией/перемешиванием."""
    if not max_sentences or len(texts) <= max_sentences:
        return texts, labels

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(texts), size=max_sentences, replace=False)
    idx = np.sort(idx)
    capped_texts = [texts[i] for i in idx]
    capped_labels = labels[idx]
    return capped_texts, capped_labels


# =========================
# ОБУЧЕНИЕ
# =========================

def main():
    X_train_all, y_train_parts = [], []
    X_test_all, y_test_parts = [], []

    # 1. LLMTrace_classification
    print(f"Загружаем датасет {LLMTRACE_DATASET}...")
    llmtrace_ds = load_dataset(LLMTRACE_DATASET)
    print("  Сплиты LLMTrace:", list(llmtrace_ds.keys()))

    if "train" in llmtrace_ds:
        t_texts, t_labels = dataset_to_sentences(
            llmtrace_ds["train"],
            max_docs=LLMTRACE_TRAIN_DOCS,
            dataset_label="LLMTrace train",
        )
        X_train_all.extend(t_texts)
        y_train_parts.append(t_labels)

    llmtrace_test_split = (
        llmtrace_ds.get("test")
        or llmtrace_ds.get("validation")
        or llmtrace_ds.get("val")
    )
    if llmtrace_test_split is not None:
        te_texts, te_labels = dataset_to_sentences(
            llmtrace_test_split,
            max_docs=LLMTRACE_TEST_DOCS,
            dataset_label="LLMTrace test",
        )
        X_test_all.extend(te_texts)
        y_test_parts.append(te_labels)

    # 2. RussianNLP/coat
    coat_train, coat_test = load_coat_splits(COAT_DATASET)

    if coat_train is not None:
        ct_texts, ct_labels = dataset_to_sentences(
            coat_train,
            max_docs=COAT_TRAIN_DOCS,
            dataset_label="CoAT train",
        )
        X_train_all.extend(ct_texts)
        y_train_parts.append(ct_labels)

    if coat_test is not None:
        cte_texts, cte_labels = dataset_to_sentences(
            coat_test,
            max_docs=COAT_TEST_DOCS,
            dataset_label="CoAT test",
        )
        X_test_all.extend(cte_texts)
        y_test_parts.append(cte_labels)

    y_train = np.concatenate(y_train_parts) if y_train_parts else np.asarray([], dtype=np.int32)
    y_test = np.concatenate(y_test_parts) if y_test_parts else np.asarray([], dtype=np.int32)

    if len(X_train_all) == 0 or len(X_test_all) == 0:
        raise ValueError("После подготовки данных обучающая или тестовая выборка пуста.")

    # Ограничение объёма и перемешивание
    X_train_all, y_train = cap_sentences(X_train_all, y_train, MAX_TRAIN_SENTENCES, RANDOM_SEED)
    X_test_all, y_test = cap_sentences(X_test_all, y_test, MAX_TEST_SENTENCES, RANDOM_SEED + 1)

    train_perm = np.random.permutation(len(X_train_all))
    X_train = [X_train_all[i] for i in train_perm]
    y_train = y_train[train_perm]

    test_perm = np.random.permutation(len(X_test_all))
    X_test = [X_test_all[i] for i in test_perm]
    y_test = y_test[test_perm]

    print("\nИтоговые размеры выборок:")
    print(f"Train: {len(X_train):,}")
    print(f"Test:  {len(X_test):,}")

    print("\nРаспределение классов в Train (0=Human, 1=AI):")
    print(dict(zip(*np.unique(y_train, return_counts=True))))

    print("\nРаспределение классов в Test (0=Human, 1=AI):")
    print(dict(zip(*np.unique(y_test, return_counts=True))))

    # =========================
    # TF-IDF (WORD + CHAR_WB) + LOGISTIC REGRESSION
    # =========================

    print("\nОбучаем TF-IDF (word + char_wb) + Logistic Regression...")

    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                max_features=MAX_WORD_FEATURES,
                ngram_range=WORD_NGRAM_RANGE,
                sublinear_tf=True,
                min_df=2,
                max_df=0.98,
                dtype=np.float32,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                max_features=MAX_CHAR_FEATURES,
                ngram_range=CHAR_NGRAM_RANGE,
                sublinear_tf=True,
                min_df=3,
                max_df=0.98,
                dtype=np.float32,
            ),
        ),
    ])

    model = Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                C=4.0,
                max_iter=1000,
                class_weight="balanced",
                solver="liblinear",
                random_state=RANDOM_SEED,
            ),
        ),
    ])

    model.fit(X_train, y_train)

    # =========================
    # ОЦЕНКА
    # =========================

    print("\nОцениваем модель на объединённом test split...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_ai": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall_ai": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_ai": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    print("\n=== TEST METRICS ===")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\n=== Classification report ===")
    print(classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["human", "ai"],
        zero_division=0,
    ))

    print("=== Confusion matrix ===")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    # =========================
    # СОХРАНЕНИЕ
    # =========================

    with open("logreg_metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    joblib.dump(model, MODEL_PATH)

    print(f"\nМодель сохранена: {MODEL_PATH}")
    print("Метрики сохранены: logreg_metrics.json")


# =========================
# ПРОГНОЗ ДЛЯ НОВОГО ТЕКСТА
# =========================

def predict_text(text, model_path=MODEL_PATH, threshold=THRESHOLD):
    model = joblib.load(model_path)
    sentences = split_into_sentences(text)

    if not sentences:
        return {
            "error": "Текст пустой или не содержит подходящих предложений."
        }

    probabilities = model.predict_proba(sentences)[:, 1]
    lengths = np.array([len(s) for s in sentences], dtype=np.float64)

    sentence_results = []
    for sentence, probability in zip(sentences, probabilities):
        prediction = "AI" if probability >= threshold else "Human"
        sentence_results.append({
            "text": sentence,
            "ai_probability": round(float(probability), 4),
            "prediction": prediction,
        })

    weighted_probability = float(np.average(probabilities, weights=lengths))
    mean_probability = float(np.mean(probabilities))
    ai_sentence_ratio = float(np.mean(probabilities >= threshold))

    overall_prediction = "AI" if weighted_probability >= threshold else "Human"

    return {
        "text": text,
        "ai_probability": round(weighted_probability, 4),
        "mean_ai_probability": round(mean_probability, 4),
        "ai_sentence_ratio": round(ai_sentence_ratio, 4),
        "sentence_count": len(sentences),
        "char_count": len(text),
        "prediction": overall_prediction,
        "sentences": sentence_results,
    }


if __name__ == "__main__":
    main()
