import argparse
import logging
import os

from . import __version__
from .config import Settings
from .logs import configure_logging
from .models import AgentError
from .service import Service


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Telegram assistant for a local Markdown vault")
    parser.add_argument("command", choices=["run", "check"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    try:
        settings = Settings()
        settings.require_credentials(telegram=True)
        configure_logging(settings.log_level)
        logging.getLogger("httpx").setLevel(logging.ERROR)
        logging.getLogger("openai").setLevel(logging.WARNING)
        if args.command == "check":
            print(
                f"Конфигурация корректна (версия {__version__}). "
                "Ключи и токен заданы; API-соединения не проверялись."
            )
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
