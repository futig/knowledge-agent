from knowledge_agent.search import normalize_term, tokenize
from knowledge_agent.vault import digest


def test_normalization_and_stemming_unify_forms():
    assert normalize_term("  ЁЛКА ") == "елка"
    assert tokenize("Инициализация пакетов") == tokenize("инициализации пакета")
    assert tokenize("вызовы") == tokenize("вызов") == ["вызов"]
    assert tokenize("строки") == tokenize("строка") == ["строк"]
    assert tokenize("interfaces") == tokenize("interface") == ["interface"]
    assert tokenize("types") == tokenize("type") == ["type"]
    assert tokenize("closures") == tokenize("closure") == ["closure"]


def test_vault_search_matches_inflected_russian_and_returns_original_snippet(env):
    service, _, vault = env
    (vault / "Init.md").write_text(
        "# Инициализация пакета\n\nПорядок инициализации пакетов и вызов init().\n",
        encoding="utf-8",
    )
    result = service.vault.search(["инициализация", "init", "порядок"])
    assert result["terms"] == ["инициализация", "init", "порядок"]
    assert result["results"][0]["path"] == "Init.md"
    item = result["results"][0]
    assert item["sha256"] == digest((vault / "Init.md").read_bytes())
    assert item["snippets"][0] == {
        "line": 1,
        "text": "# Инициализация пакета",
    }


def test_multiword_term_requires_contiguous_phrase(env):
    service, _, vault = env
    (vault / "Stack.md").write_text(
        "# Заметка\n\nКадр стека хранит адреса.\n\nГорутины планируются отдельно.\n",
        encoding="utf-8",
    )
    assert service.vault.search(["стек горутины"])["results"] == []
    (vault / "Together.md").write_text(
        "# Заметка\n\nСтек горутины ограничен размером.\n",
        encoding="utf-8",
    )
    result = service.vault.search(["стек горутины"])
    assert [item["path"] for item in result["results"]] == ["Together.md"]


def test_multiword_term_does_not_match_only_one_word(env):
    service, _, vault = env
    (vault / "Window.md").write_text("# Окно\n\nОкно открывается.\n", encoding="utf-8")
    assert service.vault.search(["контекстное окно", "Aurora"])["results"] == []


def test_bm25_prefers_short_focused_note_over_long_noisy_note(env):
    service, _, vault = env
    filler = "\n".join(f"Строка {i} без нужного слова." for i in range(300))
    (vault / "Short.md").write_text("# Тема\n\nкэш\n", encoding="utf-8")
    (vault / "Long.md").write_text("# Тема\n\nкэш\n\n" + filler + "\n", encoding="utf-8")
    paths = [item["path"] for item in service.vault.search(["кэш"])["results"]]
    assert paths.index("Short.md") < paths.index("Long.md")


def test_search_returns_top_eight_and_reports_matched_count(env):
    service, _, vault = env
    for i in range(10):
        (vault / f"Note{i}.md").write_text(f"# Общая тема\n\nуникальныйтермин {i}\n")
    result = service.vault.search(["уникальныйтермин"])
    assert len(result["results"]) == 8
    assert result["matched"] == 10
    assert result["skipped"] == 0
