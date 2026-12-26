# -*- coding: utf-8 -*-
# Author: Robert Fonod (robert.fonod@ieee.org)

"""Tests for the 'geotrax' umbrella command-line interface."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from geotrax import CFG_DIR
from geotrax.cli import COMMANDS, build_usage, main


def run_cli(*args):
    """Run 'python -m geotrax' with the given arguments and return the completed process."""
    return subprocess.run(
        [sys.executable, '-m', 'geotrax', *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_lists_all_commands():
    result = run_cli('--help')
    assert result.returncode == 0
    for command in COMMANDS:
        assert command in result.stdout


def test_no_arguments_prints_usage():
    result = run_cli()
    assert result.returncode == 0
    assert 'usage: geotrax' in result.stdout


def test_version():
    result = run_cli('--version')
    assert result.returncode == 0
    assert result.stdout.startswith('geo-trax ')


def test_unknown_command_fails():
    result = run_cli('frobnicate')
    assert result.returncode == 2
    assert "unknown command 'frobnicate'" in result.stderr


@pytest.mark.parametrize('command', list(COMMANDS))
def test_subcommand_help(command):
    result = run_cli(command, '--help')
    assert result.returncode == 0
    assert 'usage:' in result.stdout


def test_subcommand_without_required_args_fails():
    result = run_cli('visualize')
    assert result.returncode == 2
    assert 'required' in result.stderr or 'arguments' in result.stderr


def test_build_usage_contains_all_commands():
    usage = build_usage()
    assert isinstance(usage, str)
    for name in COMMANDS:
        assert name in usage


def test_an_interrupted_command_exits_130_without_a_traceback(monkeypatch, capsys):
    def interrupted():
        raise KeyboardInterrupt

    monkeypatch.setattr(sys, 'argv', ['geotrax', 'plot', 'x.csv'])
    with patch('geotrax.cli.importlib.import_module', return_value=SimpleNamespace(main=interrupted)), \
            pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 130
    assert 'geotrax plot: interrupted' in capsys.readouterr().err


def test_a_shown_preset_is_an_exact_copy_whatever_the_console_encoding(monkeypatch):
    """Redirected on Windows, stdout encodes as cp1252, which lacks the box-drawing characters."""
    monkeypatch.setenv('PYTHONIOENCODING', 'cp1252')
    result = subprocess.run([sys.executable, '-m', 'geotrax', 'config', 'show', 'default'], capture_output=True, check=True)
    printed = result.stdout.replace(b'\r\n', b'\n').rstrip(b'\n')
    assert printed == (CFG_DIR / 'default.yaml').read_bytes().replace(b'\r\n', b'\n').rstrip(b'\n')
