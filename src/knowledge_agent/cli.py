import argparse
import logging
import os
import tempfile
from pathlib import Path

from .config import Settings
from .demo import DemoModel
from .models import AgentError
from .proposals import preview
from .service import Service


def offline_demo():
    with tempfile.TemporaryDirectory(prefix="knowledge-agent-demo-") as directory:
        root = Path(directory)
        vault = root / "vault"
        vault.mkdir()
        (vault / "RAG.md").write_text(
            "# RAG\n\nRAG использует найденные документы.\n", encoding="utf-8"
        )
        config = Settings(
            _env_file=None, vault_path=vault, state_dir=root / "state", langfuse_enabled=False
        )
        service = Service(config, DemoModel())
        try:
            result = service.ask(1, "Предложи дополнение по RAG")
            item = result["proposals"][0]
            print(result["answer"])
            print(preview(item))
            original = (vault / "RAG.md").read_bytes()
            assert b"offline" not in original and "Практика" not in original.decode()
            service.store.bind_preview(item["id"], 1, 1, 1)
            service.proposals.decide(item["id"], 1, 1, 1, True)
            undo = service.proposals.rollback(item["id"], 1)
            service.store.bind_preview(undo["id"], 1, 1, 2)
            service.proposals.decide(undo["id"], 1, 1, 2, True)
            assert (vault / "RAG.md").read_bytes() == original
            print("OK: поиск → предложение → подтверждение → применение → подтверждённый откат.")
            print("Demo использует временную папку; ваша база не изменялась.")
        finally:
            service.close()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Telegram assistant for a local Markdown vault")
    parser.add_argument("command", choices=["run", "check", "demo"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    try:
        if args.command == "demo":
            offline_demo()
            return
        settings = Settings()
        settings.require_credentials(telegram=True)
        if args.command == "check":
            print("Конфигурация корректна. Ключи и токен заданы; API-соединения не проверялись.")
            return
        from .telegram_app import build_application

        service = Service(settings)
        try:
            build_application(service).run_polling(
                allowed_updates=["message", "callback_query"],
                drop_pending_updates=False,
                bootstrap_retries=0,
            )
        finally:
            service.close()
    except (AgentError, ValueError) as exc:
        # Pydantic errors can echo input values; do not dump them (may contain secrets).
        if isinstance(exc, AgentError):
            parser.exit(1, f"Ошибка: {exc}\n")
        parser.exit(1, "Ошибка конфигурации. Проверьте .env и существование VAULT_PATH.\n")


if __name__ == "__main__":
    main()
