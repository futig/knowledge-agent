"""CLI for live evaluation: collect traces, judge Task Success/Groundedness, report.

Paid API calls are never made unless the command is explicitly invoked with
``--allow-paid`` and configured credentials.
"""

import argparse
import platform
import subprocess
import sys
from pathlib import Path

from knowledge_agent import __version__
from knowledge_agent.agent import SYSTEM_PROMPT
from knowledge_agent.config import Settings

from .harness import (
    RESULTS_DIR,
    ROOT,
    TASKS_FILE,
    corpus_digest,
    json_dump,
    json_load,
    load_tasks,
    now_iso,
    run_case,
    sha256_file,
    sha256_json,
)
from .judge import JudgeError, OpenAIJudge, score_case
from .metrics import summarize_live

HARNESS_VERSION = "live-eval/1"


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _display_path(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(Path(path).resolve())


def _base_settings() -> Settings:
    return Settings(_env_file=ROOT / ".env")


def _manifest(run: str, dataset: Path, base: Settings, task_count: int) -> dict:
    return {
        "run": run,
        "created_at": now_iso(),
        "harness": HARNESS_VERSION,
        "app_version": __version__,
        "git_commit": _git_commit(),
        "python": platform.python_version(),
        "model": base.llm_model,
        "llm_base_url": base.llm_base_url,
        "max_tool_rounds": base.max_tool_rounds,
        "prompt_sha256": sha256_json(SYSTEM_PROMPT),
        "corpus_digest": corpus_digest(),
        "dataset_file": _display_path(dataset),
        "dataset_sha256": sha256_file(dataset),
        "task_count": task_count,
    }


def _check_manifest(run_dir: Path, manifest: dict, force: bool) -> dict:
    path = run_dir / "manifest.json"
    if path.exists() and not force:
        previous = json_load(path)
        critical = (
            "model",
            "llm_base_url",
            "max_tool_rounds",
            "prompt_sha256",
            "corpus_digest",
            "dataset_sha256",
        )
        changed = [key for key in critical if previous.get(key) != manifest.get(key)]
        if changed:
            raise SystemExit(
                "Manifest changed ("
                + ", ".join(changed)
                + "); используйте новый --run или --force после подтверждения."
            )
        return previous
    json_dump(path, manifest)
    return manifest


def _pct(value) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _bool(value) -> str:
    if value is None:
        return "—"
    return "да" if value else "нет"


def _load_cases(run_dir: Path) -> list[dict]:
    return [json_load(path) for path in sorted((run_dir / "cases").glob("*.json"))]


def _render_summary(summary: dict, manifest: dict) -> str:
    task = summary["task_success_rate"]
    grounded = summary["groundedness"]
    coverage = summary["coverage"]
    lines = [
        f"# Live-оценка: {manifest.get('run', '')}",
        "",
        f"- Дата: {summary['generated_at']}",
        f"- Версия агента: `{manifest.get('app_version', 'unknown')}`",
        f"- Commit: `{manifest.get('git_commit') or 'unknown'}`",
        f"- Модель: `{manifest.get('model', 'unknown')}`",
        f"- Корпус SHA-256: `{manifest.get('corpus_digest', '')[:16]}...`",
        f"- Задач размечено: {coverage['judged_cases']}/{coverage['total_cases']} "
        f"({coverage['status']})",
        f"- Ошибок запуска: {summary['errors']}",
        "",
        "## Метрики",
        "",
        "| Метрика | Значение | Числитель / знаменатель |",
        "|---|---|---|",
        f"| Task Success Rate | {_pct(task['value'])} | "
        f"{task['numerator']} / {task['denominator']} (n={task['n']}) |",
        f"| Groundedness | {_pct(grounded['value'])} | "
        f"{grounded['numerator']} / {grounded['denominator']} "
        f"({grounded['annotated_cases']} задач) |",
        "",
        "## Задачи",
        "",
        "| ID | Семейство | Task Success | Groundedness | Ошибка |",
        "|---|---|---|---|---|",
    ]
    return lines


def _grounded_display(grounded: dict) -> str:
    if "checked" not in grounded:
        return "—"
    text = f"{grounded.get('supported', 0)}/{grounded.get('checked', 0)}"
    if grounded.get("value") is not None:
        text += f" ({_pct(grounded['value'])})"
    return text


def _write_summary(run_dir: Path, manifest: dict, cases: list[dict]) -> dict:
    total_cases = manifest.get("task_count", len(cases))
    summary = summarize_live(cases, total_cases=total_cases)
    summary.update(
        {
            "run": manifest.get("run"),
            "generated_at": now_iso(),
            "app_version": manifest.get("app_version"),
            "git_commit": manifest.get("git_commit"),
            "model": manifest.get("model"),
        }
    )
    json_dump(run_dir / "summary.json", summary)
    lines = _render_summary(summary, manifest)
    for case in cases:
        scores = case.get("scores") or {}
        task = scores.get("task_success") or {}
        grounded = scores.get("groundedness") or {}
        lines.append(
            f"| {case['id']} | {case.get('family', '')} | {_bool(task.get('value'))} | "
            f"{_grounded_display(grounded)} | "
            f"{case.get('error') or '—'} |"
        )
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _select_tasks(tasks: list[dict], case_ids: list[str], limit: int) -> list[dict]:
    selected = tasks
    if case_ids:
        wanted = set(case_ids)
        selected = [task for task in tasks if task["id"] in wanted]
        missing = wanted - {task["id"] for task in selected}
        if missing:
            raise SystemExit("Unknown task IDs: " + ", ".join(sorted(missing)))
    if limit:
        selected = selected[:limit]
    return selected


def _cmd_collect(args) -> int:
    dataset = Path(args.dataset) if args.dataset else TASKS_FILE
    tasks = load_tasks(dataset)
    selected = _select_tasks(tasks, args.case, args.limit)
    if args.dry_run:
        for task in selected:
            print(f"{task['id']}: {task['query']}")
        return 0
    if not args.allow_paid:
        raise SystemExit(
            "Live collect запускает реальную модель и тратит API-кредиты. "
            "Добавьте --allow-paid после явного разрешения владельца."
        )
    base = _base_settings()
    base.require_credentials()
    run_dir = RESULTS_DIR / args.run
    manifest = _check_manifest(run_dir, _manifest(args.run, dataset, base, len(tasks)), args.force)
    cases_dir = run_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run: {run_dir}")
    print(f"Model: {base.llm_model}")
    print(f"Tasks: {len(selected)}")
    for index, task in enumerate(selected, 1):
        output = cases_dir / f"{task['id']}.json"
        if output.exists() and not args.force:
            print(f"[{index}/{len(selected)}] {task['id']}: exists, skipped")
            continue
        print(f"[{index}/{len(selected)}] {task['id']}: running...")
        try:
            case = run_case(task, base_settings=base)
        except Exception as exc:  # noqa: BLE001 - keep the run going
            case = {
                "id": task["id"],
                "family": task.get("family"),
                "query": task.get("query"),
                "error": f"{type(exc).__name__}: {exc}",
                "started_at": now_iso(),
                "finished_at": now_iso(),
            }
        json_dump(output, case)
        status = "error" if case.get("error") else "ok"
        print(f"[{index}/{len(selected)}] {task['id']}: {status}")
    print(f"Manifest: {run_dir / 'manifest.json'} ({manifest.get('harness')})")
    return 0


def _cmd_score(args) -> int:
    if not args.allow_paid:
        raise SystemExit(
            "Judge вызывает LLM и тратит API-кредиты. "
            "Добавьте --allow-paid после явного разрешения владельца."
        )
    run_dir = RESULTS_DIR / args.run
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    manifest = json_load(manifest_path)
    dataset = Path(manifest["dataset_file"])
    if not dataset.is_absolute():
        dataset = ROOT / dataset
    if sha256_file(dataset) != manifest.get("dataset_sha256"):
        raise SystemExit("Dataset changed since collection; use the original dataset or new run")
    tasks_by_id = {task["id"]: task for task in load_tasks(dataset)}
    base = _base_settings()
    base.require_credentials()
    model = args.judge_model or base.llm_model
    judge = OpenAIJudge(
        api_key=base.llm_api_key.get_secret_value(),
        base_url=base.llm_base_url,
        model=model,
        timeout=args.timeout,
    )
    selected = ("task_success", "groundedness") if args.rubric == "all" else (args.rubric,)
    cases = _load_cases(run_dir)
    for index, case in enumerate(cases, 1):
        existing = case.get("scores") or {}
        if not args.force and all(name in existing for name in selected):
            print(f"[{index}/{len(cases)}] {case['id']}: already scored, skipped")
            continue
        task = tasks_by_id.get(case["id"])
        if task is None:
            raise SystemExit(f"Task not found in dataset: {case['id']}")
        scores = score_case(case, task, judge, rubrics=selected, existing=existing)
        case["scores"] = scores
        json_dump(run_dir / "cases" / f"{case['id']}.json", case)
        print(f"[{index}/{len(cases)}] {case['id']}: scored")
    summary = _write_summary(run_dir, manifest, cases)
    print(f"Summary: {run_dir / 'summary.md'}")
    print(f"Task Success Rate: {_pct(summary['task_success_rate']['value'])}")
    print(f"Groundedness: {_pct(summary['groundedness']['value'])}")
    return 0


def _cmd_report(args) -> int:
    run_dir = RESULTS_DIR / args.run
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Manifest not found: {manifest_path}")
    manifest = json_load(manifest_path)
    summary = _write_summary(run_dir, manifest, _load_cases(run_dir))
    print(f"Summary: {run_dir / 'summary.md'}")
    print(f"Task Success Rate: {_pct(summary['task_success_rate']['value'])}")
    print(f"Groundedness: {_pct(summary['groundedness']['value'])}")
    return 0


def _cmd_evaluate(args) -> int:
    if not args.allow_paid:
        raise SystemExit(
            "Evaluate запускает модель и судью и тратит API-кредиты. "
            "Добавьте --allow-paid после явного разрешения владельца."
        )
    args.dry_run = False
    collect_code = _cmd_collect(args)
    if collect_code:
        return collect_code
    return _cmd_score(args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Live eval harness (paid calls require --allow-paid)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", help="Run agent on live tasks (spends API credits)")
    collect.add_argument("--run", required=True)
    collect.add_argument("--dataset", default=None)
    collect.add_argument("--case", action="append", default=[])
    collect.add_argument("--limit", type=int, default=0)
    collect.add_argument("--force", action="store_true")
    collect.add_argument("--dry-run", action="store_true", help="Only validate and list tasks")
    collect.add_argument("--allow-paid", action="store_true")
    collect.set_defaults(func=_cmd_collect)

    score = sub.add_parser("score", help="Judge collected cases (spends API credits)")
    score.add_argument("--run", required=True)
    score.add_argument(
        "--rubric",
        choices=("all", "task_success", "groundedness"),
        default="all",
    )
    score.add_argument("--judge-model", default=None)
    score.add_argument("--timeout", type=float, default=120)
    score.add_argument("--force", action="store_true")
    score.add_argument("--allow-paid", action="store_true")
    score.set_defaults(func=_cmd_score)

    report = sub.add_parser("report", help="Build summary.json/md from collected cases")
    report.add_argument("--run", required=True)
    report.set_defaults(func=_cmd_report)

    evaluate = sub.add_parser(
        "evaluate",
        help="Collect + judge + report in one command (spends API credits)",
    )
    evaluate.add_argument("--run", required=True)
    evaluate.add_argument("--dataset", default=None)
    evaluate.add_argument("--case", action="append", default=[])
    evaluate.add_argument("--limit", type=int, default=0)
    evaluate.add_argument("--force", action="store_true")
    evaluate.add_argument(
        "--rubric",
        choices=("all", "task_success", "groundedness"),
        default="all",
    )
    evaluate.add_argument("--judge-model", default=None)
    evaluate.add_argument("--timeout", type=float, default=120)
    evaluate.add_argument("--allow-paid", action="store_true")
    evaluate.set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except JudgeError as exc:
        print(f"Judge error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
