"""База знань (runbooks, політики, постмортеми) у ChromaDB + RAG-інструмент search_knowledge.

* Документи — markdown-файли у knowledge_base/ (12 шт.). Кожен розбивається на чанки
  по заголовках `## `; до чанка додається заголовок документа, щоб чанк був самодостатнім.
* Embeddings — OpenAI text-embedding-3-small через OpenAIEmbeddingFunction ChromaDB.
  Ключ береться з env (api_key_env_var), у конфіг колекції він НЕ пишеться.
* Зберігання — chromadb.PersistentClient(path="chroma_db"), тож індекс будується один раз.
* Agentic-частина: агент сам вирішує, чи викликати search_knowledge (це звичайний tool).
  Усередині tool є grading (поріг косинусної відстані + LLM-оцінка релевантності кандидатів)
  і одна спроба rewrite запиту, якщо релевантних чанків не знайшлося.

Запуск: python knowledge.py --rebuild    (перебудувати індекс)
        python knowledge.py "запит"       (перевірити пошук)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Callable

from dotenv import load_dotenv
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field, field_validator

load_dotenv()

HERE = Path(__file__).parent
KB_DIR = HERE / "knowledge_base"
CHROMA_PATH = os.getenv("CHROMA_PATH", str(HERE / "chroma_db"))
COLLECTION = "sre_knowledge"
EMBED_MODEL = "text-embedding-3-small"

# Поріг релевантності (косинусна відстань, менше = ближче). Підібраний на прогонах
# індексі: релевантні чанки мали 0.31-0.63 (напр. "критерії rollback" -> RB-102 0.309),
# запити не з домену ("рецепт борщу", "погода в Києві") — 0.80-0.85.
RELEVANCE_MAX_DISTANCE = 0.68


# ── Чанкінг ───────────────────────────────────────────────────────────────

def load_chunks(kb_dir: Path = KB_DIR) -> list[dict]:
    """Розбити всі документи на чанки по `## `-секціях.

    source_id чанка = '<код документа>#<секція>', напр. 'RB-102#Процедура'.
    Саме ці id агент наводить у sources, тому їх неможливо «вигадати»: reporter
    приймає лише id, які реально повертав search_knowledge.
    """
    chunks = []
    for path in sorted(kb_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip()
        doc_code = title.split()[0]  # RB-102, POL-201, PM-2026-014, SVC-001
        # перша частина (до першого ##) — метадані документа (власник, дата)
        parts = re.split(r"^## ", text, flags=re.MULTILINE)
        header = parts[0].strip()
        for part in parts[1:]:
            section, _, body = part.partition("\n")
            section = section.strip()
            chunks.append({
                "id": hashlib.md5(f"{path.name}:{section}".encode()).hexdigest()[:12],
                "source_id": f"{doc_code}#{section}",
                "doc": path.name,
                "title": title,
                "section": section,
                # заголовок і метадані документа йдуть у текст чанка, щоб embedding знав контекст
                "text": f"{header}\n\n## {section}\n{body.strip()}",
            })
    return chunks


# ── ChromaDB ──────────────────────────────────────────────────────────────

def get_collection(rebuild: bool = False):
    """Відкрити (і за потреби наповнити) persistent-колекцію ChromaDB."""
    import chromadb
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    ef = OpenAIEmbeddingFunction(model_name=EMBED_MODEL, api_key_env_var="OPENAI_API_KEY")
    if rebuild:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(
        COLLECTION, embedding_function=ef, metadata={"hnsw:space": "cosine"}
    )
    if col.count() == 0:
        chunks = load_chunks()
        col.add(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{k: c[k] for k in ("source_id", "doc", "title", "section")} for c in chunks],
        )
    return col


class KnowledgeBase:
    """Обгортка над колекцією: пошук + grading + rewrite.

    query_fn і rewrite_fn можна підмінити в тестах (без мережі).
    """

    def __init__(self, query_fn: Callable[[str, int], list[dict]] | None = None,
                 rewrite_fn: Callable[[str], str] | None = None,
                 grade_fn: Callable[[str, list[dict]], list[bool]] | None = None):
        self._query_fn = query_fn
        self._rewrite_fn = rewrite_fn
        self._grade_fn = grade_fn
        self._col = None
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            from langchain_openai import ChatOpenAI
            self._llm = ChatOpenAI(model=os.getenv("AGENT_MODEL", "gpt-4.1-mini"), temperature=0, timeout=30)
        return self._llm

    def _llm_grade(self, query: str, hits: list[dict]) -> list[bool]:
        """LLM-grading: один виклик на всі кандидати. Distance сам по собі слабкий сигнал:
        слово 'runbook' у запиті «підтягує» будь-який runbook (напр. Kafka-запит -> RB-106, 0.6)."""

        class Grades(BaseModel):
            relevant: list[bool] = Field(description="Для кожного фрагмента по порядку: чи відповідає він на запит")

        listing = "\n\n".join(f"[{i}] {h['source_id']}\n{h['text'][:700]}" for i, h in enumerate(hits))
        out = self._get_llm().with_structured_output(Grades).invoke(
            "Оціни, чи кожен фрагмент бази знань містить інформацію, що ПРЯМО стосується запиту "
            "(той самий сервіс/процедура/тема). Схожі слова без відповіді = false.\n"
            f"Запит: {query}\n\nФрагменти:\n{listing}"
        )
        grades = list(out.relevant) + [False] * len(hits)
        return grades[:len(hits)]

    def _chroma_query(self, query: str, k: int) -> list[dict]:
        if self._col is None:
            self._col = get_collection()
        res = self._col.query(query_texts=[query], n_results=k)
        return [
            {**meta, "distance": round(dist, 3), "text": doc}
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def _llm_rewrite(self, query: str) -> str:
        """Переписати запит у термінах бази знань (одна спроба)."""
        msg = self._get_llm().invoke(
            "Перепиши пошуковий запит до бази знань SRE (runbooks, політики on-call, постмортеми, "
            "каталог сервісів) так, щоб він містив ключові терміни. Поверни лише новий запит.\n"
            f"Запит: {query}"
        )
        return msg.content.strip()[:300]

    def _retrieve_and_grade(self, query: str, top_k: int) -> tuple[list[dict], int]:
        """Пошук + двоступеневий grading: поріг distance (дешево), потім LLM-оцінка."""
        hits = (self._query_fn or self._chroma_query)(query, top_k)
        candidates = [h for h in hits if h["distance"] <= RELEVANCE_MAX_DISTANCE]
        if not candidates:
            return [], 0
        grades = (self._grade_fn or self._llm_grade)(query, candidates)
        return [h for h, ok in zip(candidates, grades) if ok], len(candidates)

    def search(self, query: str, top_k: int = 3) -> dict:
        relevant, n_candidates = self._retrieve_and_grade(query, top_k)
        rewritten = None
        graded_out = n_candidates - len(relevant)
        if not relevant:
            # grading не пройшов жоден чанк -> одна спроба переформулювати запит
            rewritten = (self._rewrite_fn or self._llm_rewrite)(query)
            relevant, n2 = self._retrieve_and_grade(rewritten, top_k)
            graded_out += n2 - len(relevant)
        return {
            "query": query,
            "rewritten_query": rewritten,
            "graded_out": graded_out,  # скільки кандидатів відкинув LLM-grader
            "results": [
                {"source_id": h["source_id"], "title": h["title"], "distance": h["distance"],
                 "text": h["text"]}
                for h in relevant
            ],
            "note": None if relevant else
            "У базі знань немає релевантних документів. Не вигадуй процедур — скажи, що їх немає.",
        }


_KB = KnowledgeBase()


def set_knowledge_base(kb: KnowledgeBase) -> None:
    """Підмінити глобальну базу (для тестів)."""
    global _KB
    _KB = kb


# ── Tool ──────────────────────────────────────────────────────────────────

class SearchKnowledgeInput(BaseModel):
    """Параметри пошуку в базі знань."""

    model_config = ConfigDict(str_strip_whitespace=True)

    query: str = Field(description="Пошуковий запит природною мовою (3-300 символів), "
                                   "напр. 'критерії rollback після деплою'")
    top_k: int = Field(default=3, description="Скільки фрагментів повернути (1-5)")

    @field_validator("query")
    @classmethod
    def query_len(cls, v: str) -> str:
        if not 3 <= len(v) <= 300:
            raise ValueError("query має бути довжиною 3-300 символів")
        return v

    @field_validator("top_k")
    @classmethod
    def top_k_range(cls, v: int) -> int:
        if not 1 <= v <= 5:
            raise ValueError("top_k має бути в діапазоні 1-5")
        return v


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str, top_k: int = 3) -> str:
    """Пошук у внутрішній базі знань SRE: runbooks (порядок дій при інцидентах, rollback,
    масштабування, таймаути payments, деградація fraud-scoring), політики (severity і
    ескалація, правила погодження змін, change freeze), постмортеми минулих інцидентів,
    каталог сервісів (власники, кількість реплік, SLO).

    Використовуй, коли потрібні ПРОЦЕДУРИ, ПРАВИЛА, ПОРОГИ, ВЛАСНИКИ або ДОСВІД минулих
    інцидентів. НЕ використовуй для поточних метрик, логів чи деплоїв — для живих даних
    є get_service_metrics, search_logs, get_recent_deploys, check_dependency_health.
    Повертає до top_k фрагментів з source_id (напр. 'RB-102#Процедура') для цитування.
    Приклад: search_knowledge(query="критерії rollback після невдалого деплою").
    """
    return json.dumps(_KB.search(query, top_k), ensure_ascii=False)


if __name__ == "__main__":
    if "--rebuild" in sys.argv:
        col = get_collection(rebuild=True)
        print(f"Indexed {col.count()} chunks from {len(list(KB_DIR.glob('*.md')))} documents")
    else:
        q = " ".join(sys.argv[1:]) or "що робити при деградації fraud-scoring"
        out = _KB.search(q)
        for r in out["results"]:
            print(r["distance"], r["source_id"])
        print("rewritten:", out["rewritten_query"])
