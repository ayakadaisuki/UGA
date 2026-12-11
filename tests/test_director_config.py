import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from uga import director_config


class DirectorConfigTests(unittest.TestCase):
    def test_no_auth_local_profile_round_trips_without_dpapi_or_plaintext_secret(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'director-local.json'
            result = director_config.save_settings(
                path, base_url='http://192.168.2.19:8090/v1',
                model='Qwen4-35B-A3B-OBLITERATED', api_key=None,
                timeout_s=90, max_tokens=1600)
            self.assertEqual(result['credential_storage'], 'none')
            raw = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(raw['api_key_dpapi'], '')
            with patch('uga.director_config._crypt', side_effect=AssertionError('DPAPI must not be used')):
                settings = director_config.load_settings(path)
            self.assertEqual(settings.api_key, '')
            self.assertEqual(settings.public(), {
                'base_url': 'http://192.168.2.19:8090/v1',
                'model': 'Qwen4-35B-A3B-OBLITERATED',
                'timeout_s': 90.0,
                'max_tokens': 1600,
                'credential_storage': 'none',
            })
            self.assertEqual(director_config.set_model(path, 'Qwen4-35B-A3B-Parasyte')['model'],
                             'Qwen4-35B-A3B-Parasyte')

    def test_existing_remote_profile_stays_dpapi_encrypted(self):
        fake = SimpleNamespace(
            CryptProtectData=lambda data, *_args: b'cipher:' + data,
            CryptUnprotectData=lambda data, *_args: (None, data.removeprefix(b'cipher:')),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'director.json'
            with patch('uga.director_config._crypt', return_value=fake):
                saved = director_config.save_settings(
                    path, base_url='https://director.example', model='remote-model',
                    api_key='FAKE_TEST_TOKEN')
                settings = director_config.load_settings(path)
            self.assertEqual(saved['credential_storage'], 'Windows DPAPI CurrentUser')
            self.assertEqual(settings.api_key, 'FAKE_TEST_TOKEN')
            self.assertNotIn('FAKE_TEST_TOKEN', path.read_text(encoding='utf-8'))

    def test_empty_string_is_not_mistaken_for_explicit_no_auth(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                director_config.save_settings(
                    Path(directory) / 'bad.json', base_url='http://192.168.2.19:8090/v1',
                    model='local', api_key='')


if __name__ == '__main__':
    unittest.main()
