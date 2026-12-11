from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from uga.__main__ import main


class HarnessTests(TestCase):
    def test_gui_dispatch_never_falls_into_move(self):
        with patch('uga.harness.launch', return_value=0) as launch, patch('uga.__main__.WindowsDesktop', side_effect=AssertionError):
            self.assertEqual(main(['harness','--seed','13','--output-dir','test out']), 0)
        launch.assert_called_once_with(Path('test out'), 13)

    def test_pilot_dispatch_is_explicitly_preview_by_default(self):
        with patch('uga.story_pilot.command',return_value=0) as cmd:
            self.assertEqual(main(['pilot','--target','10:0xDEAD']), 0)
        self.assertFalse(cmd.call_args.args[0].execute)

    def test_pilot_guide_dispatch_and_preview(self):
        with patch('uga.story_pilot.command',return_value=0) as cmd:
            self.assertEqual(main(['pilot','--target','10:0xDEAD','--navigation','guide']), 0)
        self.assertEqual(cmd.call_args.args[0].navigation,'guide')
        self.assertFalse(cmd.call_args.args[0].execute)

    def test_course_cli_exit_status_and_bad_budget_before_writing(self):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                main(['course','--output-dir',d,'--max-steps','0'])
            self.assertEqual(list(Path(d).iterdir()), [])
            self.assertEqual(main(['course','--output-dir',d,'--max-steps','1']), 1)
            self.assertEqual(len(list(Path(d).glob('course-*/story_course/report.json'))), 1)

    def test_panel_live_uses_selected_budget(self):
        from uga.harness import Panel
        from threading import Event
        from queue import Queue
        with TemporaryDirectory() as d:
            panel=Panel.__new__(Panel);panel.running=False;panel.output_dir=Path(d)
            for name,value in [('nav_mode','vision'),('nav_model','bonsai-2-27b'),
                               ('nav_url','http://127.0.0.1:6657/v1'),('ending','kaeya-5'),('seconds','600')]:
                setattr(panel,name,Mock(get=Mock(return_value=value)))
            panel.cancel=Event();panel.events=Queue();panel.vision_service=Mock()
            panel._game=Mock(return_value=(Mock(), 'bound-window'));panel._begin=Mock()
            panel.live()
            with patch('uga.story_pilot.pilot',return_value={'stop_reason':'deadline'}) as run, patch('time.sleep'):
                panel._begin.call_args.args[0]()
            self.assertEqual(run.call_args.kwargs['seconds'],600)
            self.assertEqual(run.call_args.kwargs['steps'],180)

    def test_panel_cancel_during_model_start_writes_stopped_report(self):
        import json
        from uga.harness import Panel
        from threading import Event
        from queue import Queue
        with TemporaryDirectory() as d:
            panel=Panel.__new__(Panel);panel.running=False;panel.output_dir=Path(d)
            for name,value in [('nav_mode','vision'),('nav_model','bonsai-2-27b'),
                               ('nav_url','http://127.0.0.1:6657/v1'),('ending','kaeya-5'),('seconds','600')]:
                setattr(panel,name,Mock(get=Mock(return_value=value)))
            panel.cancel=Event();panel.events=Queue();panel.vision_service=Mock()
            panel.vision_service.ensure.side_effect=RuntimeError('cancelled')
            panel._game=Mock(return_value=(Mock(), 'bound-window'));panel._begin=Mock()
            panel.live()
            with patch('uga.story_pilot.pilot') as run:
                kind,report=panel._begin.call_args.args[0]()
            run.assert_not_called()
            self.assertEqual((kind,report['stop_reason'],report['inputs']),('live','cancelled',0))
            saved=json.loads((Path(report['run_dir'])/'report.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['stop_reason'],'cancelled')

    def test_panel_cancel_and_result_on_tk_main_thread(self):
        try:
            import tkinter as tk
            root = tk.Tk()
        except (ImportError, RuntimeError) as exc:
            self.skipTest(f'Tk unavailable: {exc}')
        except Exception as exc:
            if exc.__class__.__name__ == 'TclError':
                self.skipTest(f'no Tk display: {exc}')
            raise
        from uga.harness import Panel
        root.withdraw()
        try:
            with TemporaryDirectory() as d, patch('uga.windows.WindowsDesktop', side_effect=AssertionError('no desktop')):
                panel = Panel(root, d)
                self.assertFalse(panel.running)
                self.assertEqual(list(Path(d).iterdir()), [])
                panel.seed.set('not a number')
                panel.start_button.invoke()
                self.assertFalse(panel.running)
                self.assertIn('整数', panel.status.get())
                panel.seed.set('7')
                panel.start_button.invoke()
                self.assertTrue(panel.running)
                panel.stop_button.invoke()
                timer = root.after(15000, root.quit)
                def finished():
                    if panel.running: root.after(25, finished)
                    else: root.quit()
                root.after(25, finished)
                root.mainloop()
                root.after_cancel(timer)
                self.assertFalse(panel.running)
                self.assertTrue((panel.directory/'report.json').exists())
                self.assertIn('cancelled', panel.status.get())
        finally:
            root.destroy()
