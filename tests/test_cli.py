from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO, TextIOWrapper
from json import loads
from unittest import TestCase
from unittest.mock import patch

from uga.__main__ import main
from uga.windows import WindowInfo, WindowRef


class CliTests(TestCase):
    def test_execution_is_opt_in_and_uses_preview_without_windows(self):
        output = StringIO()
        with patch("uga.__main__.WindowsDesktop", side_effect=AssertionError("must not load Windows")):
            with redirect_stdout(output):
                self.assertEqual(main(["move", "right", "--layout", "arrows"]), 0)
        receipt = loads(output.getvalue())
        self.assertEqual((receipt["status"], receipt["key"], receipt["held_ms"]), ("preview", "right", None))

    def test_bad_arguments_fail_before_loading_windows(self):
        for args in (
            ["step", "--target", "1234:0xABCD", "--model", "vision", "--execute"],
            ["step", "--target", "1234:0xABCD", "--action", "wait", "--execute"],
            ["move", "forward", "--execute"],
            ["move", "forward", "--delay", "1"],
            ["move", "forward", "--duration-ms", "1001"],
            ["move", "turn"],
            ["move", "forward", "--execute", "--target", "0:0x12"],
            ["move", "forward", "--execute", "--target", "1:0x0"],
        ):
            with self.subTest(args=args), patch("uga.__main__.WindowsDesktop") as desktop:
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                    main(args)
                self.assertEqual(error.exception.code, 2)
                desktop.assert_not_called()

    def test_window_id_roundtrip(self):
        target = WindowRef.parse("1234:0xABCD")
        self.assertEqual(target, WindowRef(1234, 0xABCD))
        self.assertEqual(str(target), "1234:0xABCD")

    def test_window_titles_handle_legacy_pipe_encoding(self):
        buffer = BytesIO()
        with TextIOWrapper(buffer, encoding="gbk") as output:
            target = WindowRef(1234, 0xABCD)
            with patch("uga.__main__.WindowsDesktop") as desktop, redirect_stdout(output):
                desktop.return_value.windows.return_value = [
                    WindowInfo(target, "可读标题"), WindowInfo(target, "rare\u200btitle"),
                ]
                self.assertEqual(main(["windows"]), 0)
                output.flush()
                lines = buffer.getvalue().decode("gbk").splitlines()
        self.assertEqual([loads(line.split("\t", 1)[1]) for line in lines], ["可读标题", "rare\u200btitle"])

    def test_armed_countdown_can_be_cancelled_without_input(self):
        output = StringIO()
        with patch("uga.__main__.WindowsDesktop"), patch("uga.__main__.WindowsKeyboard") as driver:
            keyboard = driver.return_value
            keyboard.stop_requested.return_value = True
            with redirect_stdout(output), redirect_stderr(StringIO()):
                code = main(["move", "forward", "--execute", "--target", "1234:0xABCD"])
            keyboard.key_down.assert_not_called()
            keyboard.key_up.assert_not_called()
        self.assertEqual(code, 130)
        self.assertEqual(loads(output.getvalue())["status"], "cancelled")

    def test_mismatched_window_never_emits_input(self):
        output = StringIO()
        with patch("uga.__main__.WindowsDesktop"), patch("uga.__main__.WindowsKeyboard") as driver:
            keyboard = driver.return_value
            keyboard.stop_requested.return_value = False
            keyboard.is_target_active.return_value = False
            with redirect_stdout(output):
                code = main(["move", "forward", "--execute", "--target", "1234:0xABCD", "--delay", "0"])
            driver.assert_called_once()
            self.assertEqual(driver.call_args.args[0], WindowRef(1234, 0xABCD))
            keyboard.key_down.assert_not_called()
            keyboard.key_up.assert_not_called()
        self.assertEqual(code, 1)
        self.assertEqual(loads(output.getvalue())["status"], "target_inactive")
