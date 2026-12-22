"""CLI for the deterministic public rubric suite."""

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from knowledge_agent import __version__

from .harness import SUITE_DIR
from .rubrics import run_all


def git_metadata() -> tuple[str | None, bool | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        return commit, bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        return None, None


def evaluate() -> dict:
    commit, dirty = git_metadata()
    result = run_all()
    result.update(
        {
            "app_version": __version__,
            "git_commit": commit,
            "worktree_dirty": dirty,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "python": platform.python_version(),
        }
    )
    return result


def _pct(value) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.1f}%"


def _bool(value) -> str:
    return "PASS" if value else "FAIL"


def _criteria_table(criteria: list[dict]) -> list[str]:
    lines = [
        "| Критерий | Описание | Результат | Детали |",
        "|---|---|---|---|",
    ]
    for item in criteria:
        detail = str(item.get("detail", "")).replace("|", "\\|")
        lines.append(
            f"| `{item['id']}` | {item['description']} | {_bool(item['passed'])} | {detail} |"
        )
    return lines


def render_markdown(result: dict) -> str:
    dirty = result.get("worktree_dirty")
    dirty_text = "неизвестно" if dirty is None else ("да" if dirty else "нет")
    lines = [
        "# Результаты детерминированных рубрик",
        "",
        f"- Версия приложения: `{result['app_version']}`",
        f"- Git commit: `{result.get('git_commit') or 'неизвестен'}`",
        f"- Незакоммиченные изменения: {dirty_text}",
        f"- Дата запуска (UTC): {result['generated_at']}",
        f"- Python: {result['python']}",
        f"- SHA-256 фикстурного корпуса: `{result['fixture_corpus_sha256']}`",
        "- Команда: `.venv/bin/python -m evals.deterministic.run --save`",
        "- Сеть и API-ключи: не используются",
        "",
        "## Сводка",
        "",
        "| Рубрика | Результат | Баллы |",
        "|---|---|---|",
    ]
    for rubric in result["rubrics"]:
        score = rubric["score"]
        lines.append(
            f"| {rubric['title']} (`{rubric['id']}`) | "
            f"{'PASS' if rubric['status'] == 'pass' else 'FAIL'} | "
            f"{score['passed']}/{score['total']} |"
        )
    overall = result["overall"]
    lines += [
        "",
        f"**Итог: {overall['status'].upper()} ({overall['passed']}/{overall['total']} рубрик).**",
        "",
    ]

    for rubric in result["rubrics"]:
        lines += [
            f"## {rubric['title']}",
            "",
            rubric["description"],
            "",
        ]
        if rubric["id"] == "retrieval_quality":
            metrics = rubric["metrics"]
            recall = metrics["recall_at_3"]
            mrr = metrics["mrr_at_3"]
            empty = metrics["empty_result_correct"]
            lines += [
                "| Метрика | Значение | Объём |",
                "|---|---|---|",
                f"| Recall@3 | {_pct(recall['value'])} | "
                f"n={recall['n']} / {recall['queries']} запросов |",
                f"| MRR@3 | {_pct(mrr['value'])} | n={mrr['n']} запросов |",
                f"| Empty-result correct | {_pct(empty['value'])} | "
                f"{empty['numerator']}/{empty['denominator']} отрицательных запросов |",
                "",
            ]
            lines += _criteria_table(rubric["criteria"])
            lines += [
                "",
                "### Запросы",
                "",
                "| ID | Запрос | Релевантные | Top-3 | Recall@3 | MRR@3 |",
                "|---|---|---|---|---|---|",
            ]
            for query in rubric["queries"]:
                ranked = ", ".join(f"`{path}`" for path in query["ranked"][:3]) or "—"
                relevant = ", ".join(f"`{path}`" for path in query["relevant"]) or "—"
                recall_value = query.get("recall_at_3")
                mrr_value = query.get("mrr_at_3")
                query_text = str(query["query"]).replace("|", "\\|")
                lines.append(
                    f"| {query['id']} | {query_text} | {relevant} | {ranked} | "
                    f"{'—' if recall_value is None else f'{recall_value:.2f}'} | "
                    f"{'—' if mrr_value is None else f'{mrr_value:.2f}'} |"
                )
            lines.append("")
        else:
            lines += _criteria_table(rubric["criteria"])
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic rubric checks")
    parser.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    parser.add_argument(
        "--save",
        action="store_true",
        help="write evals/deterministic/results/<date>-v<version>.{json,md}",
    )
    args = parser.parse_args(argv)

    result = evaluate()
    markdown = render_markdown(result)
    if args.save:
        date = datetime.now(UTC).strftime("%Y-%m-%d")
        base = SUITE_DIR / "results" / f"{date}-v{result['app_version']}"
        json_path = base.with_name(base.name + ".json")
        markdown_path = base.with_name(base.name + ".md")
        _write_text(markdown_path, markdown)
        _write_text(json_path, json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(f"Saved: {json_path}")
        print(f"Saved: {markdown_path}")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(markdown)
    return 0 if result["overall"]["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
