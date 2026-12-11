import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from uga.actions import Controls
from uga.explore import crop_frame, explore
from uga.movement import InputReceipt, MoveStatus
from uga.planner import PlannerTimedOut
from uga.windows import WindowRef


class ExploreTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.backend = Mock()
        self.backend.is_target_active.return_value = True
        self.backend.stop_requested.return_value = False
        self.executor = Mock(backend=self.backend)
        self.target = WindowRef(123, 456)
        self.frame = Image.new("RGB", (640, 360), "magenta")
        ImageDraw.Draw(self.frame).rectangle((89, 57, 550, 288), fill="grey")
        ImageDraw.Draw(self.frame).rectangle((190, 110, 430, 220), fill="green")

    def run_loop(self, planner, capture=None, seconds=12):
        return explore(self.target, self.root, Controls(move_ms=165), executor=self.executor,
                       planner=planner, seconds=seconds, capture=capture or (lambda _: self.frame))

    def test_crop_discards_all_edge_pixels(self):
        result = crop_frame(self.frame)
        self.assertEqual(result.size, (461, 231))
        self.assertNotIn((255, 0, 255), result.get_flattened_data())

    def test_refuses_attack_and_validates_transmitted_png(self):
        def plan(data, candidates, budget):
            with Image.open(io.BytesIO(data)) as image:
                self.assertNotIn((255, 0, 255), image.get_flattened_data())
            self.assertEqual({it["id"] for it in candidates},
                             {"wait", "move_forward", "move_backward", "move_left", "move_right", "jump"})
            self.assertLessEqual(budget, 12)
            return {"action_id": "attack"}

        self.assertEqual(self.run_loop(plan)["stop_reason"], "planner_error")
        self.executor.execute_input.assert_not_called()

    def test_loses_focus_during_model_and_never_executes_response(self):
        def plan(*_):
            self.backend.is_target_active.return_value = False
            return {"action_id": "move_forward"}

        self.assertEqual(self.run_loop(plan)["stop_reason"], "target_inactive")
        self.executor.execute_input.assert_not_called()

    def test_valid_proposal_is_issued_once_then_stops_on_failed_verification(self):
        self.executor.execute_input.return_value = InputReceipt(MoveStatus.SENT, "w", 165, 166)
        capture = Mock(side_effect=[self.frame, self.frame, RuntimeError("display closed")])
        report = self.run_loop(lambda *_: {"action_id": "move_forward"}, capture)
        self.assertEqual(report["stop_reason"], "capture_error")
        self.assertEqual(report["inputs_sent"], 1)
        self.executor.execute_input.assert_called_once()

    def test_timeout_starts_with_a_new_capture_and_repeated_timeouts_stop(self):
        scenario = Mock(side_effect=[PlannerTimedOut(), {"action_id": "wait"}, PlannerTimedOut(), PlannerTimedOut()])
        capture = Mock(return_value=self.frame)
        with patch("uga.explore.MIN_PACE_S", 0):
            report = self.run_loop(scenario, capture)
        self.assertEqual(report["stop_reason"], "planner_timeout")
        self.assertEqual(report["timeouts"], 3)
        self.assertEqual(capture.call_count, 4)
        self.executor.execute_input.assert_not_called()

    def test_late_gs_proposal_rejected_even_if_pixels_unchanged(self):
        # Advance a fake monotonic clock inside the planner, not wall time; on
        # Windows two real monotonic reads can fall in the same clock tick.
        now = [100.0]
        def plan(*_):
            if now[0] != 100.0:
                raise RuntimeError('end test')
            now[0] += 4.0
            return {'action_id':'move_forward'}
        with patch('uga.explore.MIN_PACE_S', 0), patch('uga.explore.monotonic', lambda:now[0]):
            report = explore(self.target, self.root, Controls(move_ms=180), executor=self.executor,
                             planner=plan, seconds=15, capture=lambda _:self.frame, max_frame_age_s=3.0)
        self.assertEqual(report["discarded"], 1)
        self.assertTrue(any(r.get("reason") == "stale_frame" for r in report["events"]))
        self.executor.execute_input.assert_not_called()

    def test_near_deadline_neither_captures_nor_calls_model(self):
        report = self.run_loop(Mock(side_effect=AssertionError), Mock(side_effect=AssertionError), .02)
        self.assertEqual(report["stop_reason"], "deadline")
        self.executor.execute_input.assert_not_called()
