import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from click.testing import CliRunner
from keepitdry.cli import main

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def test_cli_index(tmp_path, fake_embed):
    (tmp_path / "app.py").write_text("def hello():\n    pass\n")

    runner = CliRunner()

    with patch("keepitdry.embeddings.check_ollama"), \
         patch("keepitdry.indexer.embed_module.batch_embed") as mock_embed:
        mock_embed.side_effect = lambda texts: [fake_embed(t) for t in texts]
        result = runner.invoke(main, ["index", str(tmp_path)])

    assert result.exit_code == 0
    assert "indexed" in result.output.lower() or "element" in result.output.lower()


def test_cli_find(tmp_path, fake_embed):
    (tmp_path / "utils.py").write_text(
        "def parse_config(path):\n"
        "    \"\"\"Parse config.\"\"\"\n"
        "    pass\n"
    )

    runner = CliRunner()

    # First index
    with patch("keepitdry.embeddings.check_ollama"), \
         patch("keepitdry.indexer.embed_module.batch_embed") as mock_batch:
        mock_batch.side_effect = lambda texts: [fake_embed(t) for t in texts]
        runner.invoke(main, ["index", str(tmp_path)])

    # Then search
    with patch("keepitdry.embeddings.check_ollama"), \
         patch("keepitdry.searcher.embed_module.embed") as mock_embed:
        mock_embed.side_effect = lambda text: fake_embed(text)
        result = runner.invoke(main, ["find", "parse config", "--project", str(tmp_path)])
        # kid_dry_check's query for an added line that itself starts with "-",
        # run through the CLI at its subprocess boundary.
        spec = importlib.util.spec_from_file_location("kid_dry_check", SCRIPTS / "kid_dry_check.py")
        dry_check = importlib.util.module_from_spec(spec)
        with patch.dict(os.environ, {"KID_PROJECT": str(tmp_path)}), \
             patch.dict(sys.modules, {"kid_dry_check": dry_check}):
            spec.loader.exec_module(dry_check)
        def kid(argv, **_):
            r = runner.invoke(main, argv[1:])
            return subprocess.CompletedProcess(argv, r.exit_code, r.output, "")
        with patch.object(dry_check.subprocess, "run", kid):
            dash_matches = dry_check._query_kid("- parse config")

    assert result.exit_code == 0
    assert "parse_config" in result.output
    assert "parse_config" in [m["element_name"] for m in dash_matches]


def test_cli_find_no_index(tmp_path, fake_embed):
    runner = CliRunner()

    with patch("keepitdry.embeddings.check_ollama"), \
         patch("keepitdry.searcher.embed_module.embed") as mock_embed:
        mock_embed.side_effect = lambda text: fake_embed(text)
        result = runner.invoke(main, ["find", "anything", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "no results" in result.output.lower() or result.output.strip() == ""


def test_cli_stats(tmp_path, fake_embed):
    (tmp_path / "app.py").write_text("def hello():\n    pass\n")

    runner = CliRunner()

    with patch("keepitdry.embeddings.check_ollama"), \
         patch("keepitdry.indexer.embed_module.batch_embed") as mock_embed:
        mock_embed.side_effect = lambda texts: [fake_embed(t) for t in texts]
        runner.invoke(main, ["index", str(tmp_path)])

    result = runner.invoke(main, ["stats", "--project", str(tmp_path)])

    assert result.exit_code == 0
    assert "element" in result.output.lower()


def test_cli_clean(tmp_path, fake_embed):
    (tmp_path / "app.py").write_text("x = 1\n")

    runner = CliRunner()

    with patch("keepitdry.embeddings.check_ollama"), \
         patch("keepitdry.indexer.embed_module.batch_embed") as mock_embed:
        mock_embed.side_effect = lambda texts: [fake_embed(t) for t in texts]
        runner.invoke(main, ["index", str(tmp_path)])

    result = runner.invoke(main, ["clean", str(tmp_path)])

    assert result.exit_code == 0
    assert "removed" in result.output.lower() or "clean" in result.output.lower()
