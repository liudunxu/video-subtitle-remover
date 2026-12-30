import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend import model_store as store
from backend.config import config
from backend.tools.constant import SubtitleDetectMode
from backend.tools.model_config import ModelConfig


def _response(body, content_range=None):
    stream = io.BytesIO(body)
    stream.status = 206 if content_range else 200
    stream.headers = {'Content-Range': content_range}
    return stream


def _cli(*args):
    parser = argparse.ArgumentParser()
    store.add_parser(parser.add_subparsers())
    params = parser.parse_args(['models', *args])
    return params.func(params)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv('VSR_MODEL_DIR', str(tmp_path / 'cache'))
    monkeypatch.delenv('VSR_OFFLINE', raising=False)
    monkeypatch.setenv('VSR_MODEL_BASE_URL', 'https://example.org/models/')
    monkeypatch.setattr(store, '_BUNDLED', tmp_path / 'bundled')
    monkeypatch.setattr(store, 'urlopen', Mock(side_effect=AssertionError('unexpected download')))
    spec = {'size': 4, 'sha256': hashlib.sha256(b'abcd').hexdigest()}
    monkeypatch.setattr(store, '_MODELS', {
        'sttn': {'directory': 'sttn-det', 'files': {'sttn.pth': spec}},
        'lama': {'directory': 'big-lama', 'files': {'big-lama.pt': {**spec, 'parts': {'a': 2, 'b': 2}}}},
    })
    return store._cache('sttn')


def test_local_only_checks_and_lazy_model_loading(cache, monkeypatch):
    monkeypatch.setenv('VSR_OFFLINE', '1')
    models = ModelConfig()
    assert store.status() == {'sttn': 'missing', 'lama': 'missing'}
    with pytest.raises(store.ModelError, match='download sttn'):
        _ = models.STTN_DET_MODEL_PATH
    assert not cache.exists()
    directory = store._BUNDLED / 'sttn-det'
    directory.mkdir(parents=True)
    path = directory / 'sttn.pth'
    path.write_bytes(b'abcd')
    assert models.STTN_DET_MODEL_PATH == str(path)
    assert store.status(verify=True)['sttn'] == 'bundled'
    new = directory / 'other'
    new.write_bytes(b'xxxx')
    new.replace(path)
    assert store.status()['sttn'] == 'bundled'
    assert _cli('list', '--verify') == 1
    with pytest.raises(store.ModelError):
        _ = models.STTN_DET_MODEL_PATH


def test_model_config_only_resolves_the_chosen_detector(monkeypatch):
    resolve = Mock(return_value=Path('model'))
    monkeypatch.setattr('backend.tools.model_config.ensure', resolve)
    for mode, name in ((SubtitleDetectMode.PP_OCRv5_MOBILE, 'ocr-fast'), (SubtitleDetectMode.PP_OCRv5_SERVER, 'ocr')):
        monkeypatch.setattr(config.subtitleDetectMode, 'value', mode)
        models = ModelConfig()
        resolve.assert_not_called()
        assert models.DET_MODEL_DIR == 'model'
        resolve.assert_called_once_with(name)
        resolve.reset_mock()


@pytest.mark.parametrize('resume', [True, False])
def test_interrupted_split_download_resumes_current_part_only(cache, resume):
    path = store._cache('lama') / 'big-lama.pt'
    store.urlopen.side_effect = [
        _response(b'ab'), _response(b'c'), _response(b'd', 'bytes 1-1/2') if resume else _response(b'cd'),
    ]
    assert _cli('download', 'lama') == 1
    assert not path.exists()
    assert path.with_suffix('.pt.part').read_bytes() == b'abc'
    assert _cli('download', 'lama') == 0
    last = store.urlopen.call_args.args[0]
    assert last.full_url == 'https://example.org/models/big-lama/b'
    assert last.get_header('Range') == 'bytes=1-'
    assert path.read_bytes() == b'abcd'
    assert sorted(p.name for p in path.parent.iterdir()) == ['.lock', 'big-lama.pt']
    assert store.status(verify=True)['lama'] == 'cached'


@pytest.mark.parametrize('data,header', [(b'xxxx', None), (b'abcde', None), (b'abcd', 'bytes 0-3/5')])
def test_bad_download_never_published(cache, data, header):
    store.urlopen.side_effect = [_response(data, header)]
    assert _cli('download', 'sttn') == 1
    assert not (cache / 'sttn.pth').exists()


def test_offline_import_and_scoped_clean(cache, tmp_path, monkeypatch):
    monkeypatch.setenv('VSR_OFFLINE', '1')
    source = tmp_path / 'source' / 'big-lama'
    source.mkdir(parents=True)
    (source / 'a').write_bytes(b'ab')
    (source / 'b').write_bytes(b'cd')
    assert _cli('download', 'lama', '--from-dir', str(source.parent)) == 0
    path = store._cache('lama') / 'big-lama.pt'
    assert path.read_bytes() == b'abcd'
    (path.parent / 'keep').touch()
    path.with_suffix('.pt.part').touch()
    with pytest.raises(SystemExit):
        _cli('clean')
    assert path.exists()
    assert _cli('clean', 'lama', '--yes') == 0
    assert sorted(p.name for p in path.parent.iterdir()) == ['.lock', 'keep']
    assert (source / 'a').read_bytes() == b'ab'


def test_immutable_bundled_parts_work_offline(cache, monkeypatch):
    monkeypatch.setenv('VSR_OFFLINE', '1')
    folder = store._BUNDLED / 'big-lama'
    folder.mkdir(parents=True)
    (folder / 'a').write_bytes(b'ab')
    (folder / 'b').write_bytes(b'cd')
    assert store.status(verify=True)['lama'] == 'bundled'
    assert (store.ensure('lama') / 'big-lama.pt').read_bytes() == b'abcd'
    assert not (folder / 'big-lama.pt').exists()


def test_concurrent_download_is_shared(cache):
    store.urlopen.side_effect = [_response(b'abcd')]
    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(store.ensure, ['sttn'] * 3)) == [cache] * 3
    store.urlopen.assert_called_once()


def test_symlink_cannot_redirect_write_or_clean(cache, tmp_path):
    cache.mkdir(parents=True)
    victim = tmp_path / 'important'
    victim.write_bytes(b'safe')
    partial = cache / 'sttn.pth.part'
    partial.symlink_to(victim)
    assert _cli('download', 'sttn') == 1
    assert victim.read_bytes() == b'safe'
    backup = cache.rename(tmp_path / 'old')
    cache.symlink_to(backup, target_is_directory=True)
    assert _cli('clean', '--yes') == 1
    assert partial.is_symlink()


def test_bad_mirror_or_network_error_does_not_log_secret(cache, monkeypatch, capsys):
    monkeypatch.setenv('VSR_MODEL_BASE_URL', 'https://token:secret@example.org/models')
    assert _cli('download', 'sttn') == 1
    store.urlopen.assert_not_called()
    monkeypatch.setenv('VSR_MODEL_BASE_URL', 'https://example.org/models')
    store.urlopen.side_effect = OSError('https://example.org/secret')
    assert _cli('download', 'sttn') == 1
    assert 'secret' not in capsys.readouterr().err
