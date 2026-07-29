"""Запуск 4-звенной LangChain-цепочки генерации статьи."""

from __future__ import annotations

import argparse
from pathlib import Path

from chain import build_chain


def main() -> None:
    parser = argparse.ArgumentParser(description="LangChain: генерация статьи в 4 этапа")
    parser.add_argument(
        "--topic",
        default="Как новичкам начать работу с Docker Compose",
        help="Тема статьи",
    )
    parser.add_argument(
        "--requirements",
        default="Длина ~400–600 слов, практический тон, 1 мини-пример команд",
        help="Доп. требования",
    )
    parser.add_argument(
        "--out",
        default="output/final_article.md",
        help="Куда сохранить итоговую статью",
    )
    args = parser.parse_args()

    chain = build_chain()
    result = chain.invoke(
        {
            "topic": args.topic,
            "requirements": args.requirements,
        }
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(result["final_article"], encoding="utf-8")

    print("\nГотово.")
    print(f"Итоговая статья сохранена: {out_path.resolve()}")


if __name__ == "__main__":
    main()
