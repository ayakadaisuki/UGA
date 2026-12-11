"""Ownership/cancellation checks without starting a model process."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch

from uga.model_service import LocalVisionService


class ModelServiceTests(unittest.TestCase):
    def test_reused_service_is_never_owned_or_terminated(self):
        service=LocalVisionService()
        with patch.object(service,'ready',return_value=True), patch('uga.model_service.subprocess.Popen') as spawn:
            receipt=service.ensure('unused')
            service.close()
        self.assertEqual(receipt['state'],'reused')
        spawn.assert_not_called()
        self.assertIsNone(service.process)

    def test_cancelled_request_does_not_start_any_server(self):
        service=LocalVisionService()
        with patch('uga.model_service.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError,'cancelled'):
                service.ensure('unused',cancelled=lambda:True)
        spawn.assert_not_called()

    def test_service_cancellation_terminates_only_its_owned_process(self):
        service=LocalVisionService();process=Mock();process.poll.return_value=None
        with TemporaryDirectory() as tmp:
            assets=(Path(tmp)/'server.exe',Path(tmp)/'weights.gguf',Path(tmp)/'vision.gguf')
            with patch.object(service,'ready',return_value=False),patch.object(service,'assets',return_value=assets), \
                 patch('uga.model_service.subprocess.Popen',return_value=process), \
                 patch('uga.model_service.time.sleep',side_effect=AssertionError('cancel should be immediate')):
                cancel=Mock(side_effect=[False,True])
                with self.assertRaisesRegex(RuntimeError,'cancelled'):
                    service.ensure(tmp,cancelled=cancel)
        process.terminate.assert_called_once();process.wait.assert_called_once()
        self.assertIsNone(service.process);self.assertIsNone(service.log)

    def test_spawn_failure_closes_log_and_does_not_leave_owned_process(self):
        service=LocalVisionService()
        with TemporaryDirectory() as tmp:
            assets=(Path(tmp)/'server.exe',Path(tmp)/'weights.gguf',Path(tmp)/'vision.gguf')
            with patch.object(service,'ready',return_value=False),patch.object(service,'assets',return_value=assets), \
                 patch('uga.model_service.subprocess.Popen',side_effect=OSError('test cannot launch')):
                with self.assertRaisesRegex(OSError,'test cannot launch'):
                    service.ensure(tmp)
        self.assertIsNone(service.log);self.assertIsNone(service.process)

    def test_custom_unavailable_endpoint_does_not_launch_default_model(self):
        service=LocalVisionService()
        with patch.object(service,'ready',return_value=False),patch('uga.model_service.subprocess.Popen') as spawn:
            with self.assertRaisesRegex(RuntimeError,'自定义'):
                service.ensure('unused',base_url='http://127.0.0.1:6658/v1',model='another-model')
        spawn.assert_not_called()
