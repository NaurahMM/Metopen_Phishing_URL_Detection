from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from common import compute_metrics, get_splits, measure_fn, save_result


def build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            ("char_wb", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=10000)),
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=5000)),
        ]
    )


def main() -> None:
    print("Memuat dan membagi dataset...")
    X_train, y_train, _, _, X_test, y_test = get_splits(seed=42)
    print(f"Data siap -> Train: {len(X_train)} baris | Test: {len(X_test)} baris")

    print("Melatih TF-IDF + LogisticRegression...")
    lr_model = Pipeline([
        ("vec", build_vectorizer()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    lr_model.fit(X_train, y_train)
    lr_probs, lr_ms = measure_fn(lambda x: lr_model.predict_proba(x)[:, 1], X_test)
    save_result("tfidf_lr.json", compute_metrics("TF-IDF + LogisticRegression", y_test, lr_probs, lr_ms))
    print("TF-IDF + LogisticRegression selesai disimpan.")

    print("Melatih TF-IDF + LinearSVC (calibrated)...")
    svm_model = Pipeline([
        ("vec", build_vectorizer()),
        ("clf", CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=42), cv=2)),
    ])
    svm_model.fit(X_train, y_train)
    svm_probs, svm_ms = measure_fn(lambda x: svm_model.predict_proba(x)[:, 1], X_test)
    save_result("tfidf_svm.json", compute_metrics("TF-IDF + LinearSVC", y_test, svm_probs, svm_ms))
    print("TF-IDF + LinearSVC selesai disimpan.")

    print("Selesai menyimpan hasil TF-IDF + Linear/SVM.")


if __name__ == "__main__":
    main()