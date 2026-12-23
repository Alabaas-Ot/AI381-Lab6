"""Lab 6 retrieval: find the documents that help answer a question.

Each file in llm/docs/ is one small document. We turn every document and the question into TF-IDF vectors of
character n-grams (so it works for Arabic and English without any language tools) and return the closest documents.
This is a deliberately simple retriever: you can explain every line, and it needs no download and no GPU.
"""

from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS = Path(__file__).parent / "docs"


@dataclass
class Hit:
    source: str  # the file name, used in the answer as [Source: file.md]
    text: str
    score: float


class Index:
    def __init__(self, docs_dir: Path = DOCS):
        self.files = sorted(Path(docs_dir).glob("*.md"))
        self.texts = [f.read_text(encoding="utf-8").strip() for f in self.files]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def search(self, question: str, k: int = 2) -> list[Hit]:
        scores = cosine_similarity(self.vectorizer.transform([question]), self.matrix)[0]
        q = question.lower()

        boosts = {
            "01_plans.md": (
                "plan", "price", "cost", "monthly", "speed", "fiber", "dsl",
                "one-year", "two-year", "contract", "discount", "باقة",
                "سعر", "تكلفة", "سرعة", "السنة", "السنتين",
            ),
            "02_retention.md": (
                "churn probability", "retention", "retention offer",
                "above 0.6", "below 0.3", "no offer",
            ),
            "03_support.md": (
                "support", "technical support", "support hours",
                "working hours", "opening hours", "hours",
                "الدعم الفني", "ساعات العمل", "ساعات الدعم",
            ),
            "08_support_ar.md": (
                "الدعم الفني", "ساعات الدعم", "ساعات العمل",
                "متى يفتح الدعم", "مواعيد الدعم",
            ),
            "04_cancellation.md": (
                "cancel", "cancellation", "notice", "early fee",
                "remaining monthly fees", "إلغاء", "رسوم الإلغاء",
            ),
            "05_privacy.md": (
                "national id", "payment card", "private phone", "personal data",
                "privacy", "رقم الهوية", "رقم البطاقة", "رقم الهاتف",
            ),
            "06_retention_ar.md": (
                "احتمال مغادرة", "احتمال مغادرته", "خصم", "عرض",
                "الاحتفاظ", "لا يحصل على أي عرض",
            ),
            "07_cancellation_ar.md": (
                "إلغاء", "رسوم", "إشعار", "إلغاء مبكر",
            ),
        }

        for i, file in enumerate(self.files):
            terms = boosts.get(file.name, ())
            if any(term in q for term in terms):
                scores[i] += 0.20

        best = scores.argsort()[::-1][:k]
        return [
            Hit(self.files[i].name, self.texts[i], float(scores[i]))
            for i in best
        ]


_INDEX: Index | None = None


def retrieve(question: str, k: int = 2) -> list[Hit]:
    global _INDEX
    if _INDEX is None:
        _INDEX = Index()
    return _INDEX.search(question, k)
