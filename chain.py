"""
Цепочка LangChain из 4 звеньев для генерации короткой статьи.

1. Анализ задачи
2. Подбор инструментов / подхода
3. Реализация (генерация черновика)
4. Проверка / ревью → финальный текст
"""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from config import get_llm


def _print_stage(name: str, text: str) -> str:
    border = "=" * 60
    print(f"\n{border}\n[{name}]\n{border}\n{text}\n")
    return text


def build_chain():
    """Собирает LCEL-пайплайн: topic → article."""
    llm = get_llm()
    parser = StrOutputParser()

    # --- 1. Анализ задачи ---
    analysis_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ты аналитик контента. Разбери задачу генерации статьи. "
                "Ответь кратко по пунктам: цель, аудитория, тон, ключевые тезисы (3–5), ограничения.",
            ),
            (
                "human",
                "Тема статьи: {topic}\nДоп. требования: {requirements}",
            ),
        ]
    )
    analysis_chain = analysis_prompt | llm | parser | RunnableLambda(
        lambda t: _print_stage("1. Анализ задачи", t)
    )

    # --- 2. Подбор инструментов / подхода ---
    tools_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ты методист. По анализу задачи предложи подход к написанию статьи. "
                "Укажи: структура (H2/H3), нужные «инструменты» "
                "(чеклист фактов, примеры кода, аналогии), объём (абзацы), критерии качества.",
            ),
            (
                "human",
                "Тема: {topic}\nАнализ задачи:\n{analysis}",
            ),
        ]
    )
    tools_chain = tools_prompt | llm | parser | RunnableLambda(
        lambda t: _print_stage("2. Подбор инструментов", t)
    )

    # --- 3. Реализация (генерация черновика) ---
    draft_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ты автор технических статей. Напиши черновик статьи на русском языке "
                "строго по выбранному подходу. Без воды, с подзаголовками.",
            ),
            (
                "human",
                "Тема: {topic}\nАнализ:\n{analysis}\nПодход/инструменты:\n{tools_plan}\n"
                "Требования: {requirements}",
            ),
        ]
    )
    draft_chain = draft_prompt | llm | parser | RunnableLambda(
        lambda t: _print_stage("3. Реализация (черновик)", t)
    )

    # --- 4. Проверка / ревью ---
    review_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Ты редактор. Проверь черновик: ясность, структура, фактические дыры, язык. "
                "Сначала короткий список замечаний (3 пункта), затем ИТОГОВАЯ версия статьи "
                "с учётом правок. Итоговую статью начни со строки: === FINAL ===",
            ),
            (
                "human",
                "Тема: {topic}\nЧерновик:\n{draft}",
            ),
        ]
    )
    review_chain = review_prompt | llm | parser | RunnableLambda(
        lambda t: _print_stage("4. Проверка / ревью", t)
    )

    def extract_final(review_text: str) -> str:
        marker = "=== FINAL ==="
        if marker in review_text:
            return review_text.split(marker, 1)[1].strip()
        return review_text.strip()

    # Пайплайн с накоплением промежуточных результатов
    pipeline = (
        RunnablePassthrough.assign(analysis=analysis_chain)
        | RunnablePassthrough.assign(tools_plan=tools_chain)
        | RunnablePassthrough.assign(draft=draft_chain)
        | RunnablePassthrough.assign(review=review_chain)
        | RunnableLambda(
            lambda d: {
                "topic": d["topic"],
                "analysis": d["analysis"],
                "tools_plan": d["tools_plan"],
                "draft": d["draft"],
                "review": d["review"],
                "final_article": extract_final(d["review"]),
            }
        )
    )
    return pipeline
