import os
import sys

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, '..', 'COMEBin'))

import torch_env  # noqa: E402


def _no_user():
    raise KeyError('getpwuid(): uid not found: 1001')


def test_sets_cache_dir_without_passwd_entry(monkeypatch, tmp_path):
    monkeypatch.delenv('TORCHINDUCTOR_CACHE_DIR', raising=False)
    monkeypatch.setattr(torch_env.getpass, 'getuser', _no_user)
    monkeypatch.setattr(torch_env.tempfile, 'gettempdir', lambda: str(tmp_path))
    torch_env.ensure_inductor_cache_dir()
    assert os.environ['TORCHINDUCTOR_CACHE_DIR'] == str(tmp_path / f'torchinductor_uid{os.getuid()}')


def test_keeps_user_value(monkeypatch):
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', '/some/dir')
    monkeypatch.setattr(torch_env.getpass, 'getuser', _no_user)
    torch_env.ensure_inductor_cache_dir()
    assert os.environ['TORCHINDUCTOR_CACHE_DIR'] == '/some/dir'


def test_untouched_when_user_known(monkeypatch):
    monkeypatch.delenv('TORCHINDUCTOR_CACHE_DIR', raising=False)
    monkeypatch.setattr(torch_env.getpass, 'getuser', lambda: 'alice')
    torch_env.ensure_inductor_cache_dir()
    assert 'TORCHINDUCTOR_CACHE_DIR' not in os.environ
