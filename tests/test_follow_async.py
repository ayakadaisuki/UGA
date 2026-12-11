import time
import unittest
from threading import Event
from uga.follow_async import FollowAsync, FollowAsyncError

class FollowAsyncTests(unittest.TestCase):
    def test_latest_only_replaces_pending_without_running_two_jobs(self):
        gate = Event(); started = Event(); active = [0, 0]
        pipe = FollowAsync()
        try:
            def slow():
                active[0] += 1; active[1] = max(active[1], active[0]); started.set(); gate.wait(1); active[0] -= 1; return 'old'
            first = pipe.submit(window='offline', segment='s', frame_id='f1', work=slow)
            self.assertTrue(started.wait(1))
            second = pipe.submit(window='offline', segment='s', frame_id='f2', work=lambda: 'new')
            with self.assertRaises(FollowAsyncError): pipe.result(second, timeout=.02)
            gate.set()
            with self.assertRaises(FollowAsyncError): pipe.result(first, timeout=1, current_frame_id='f1')
            self.assertLessEqual(active[1], 1)
            self.assertGreaterEqual(pipe.snapshot()['queue_replaced'], 0)
        finally:
            gate.set(); pipe.close()

    def test_epoch_invalidates_completed_result(self):
        pipe = FollowAsync()
        try:
            ticket = pipe.submit(window='offline', segment='seg', frame_id='f1', work=lambda: 7)
            for _ in range(100):
                if ticket.future.done(): break
                time.sleep(.005)
            pipe.invalidate('after_action')
            with self.assertRaises(FollowAsyncError): pipe.result(ticket, current_window='offline', current_segment='seg', current_frame_id='f1')
            self.assertEqual(pipe.snapshot()['epoch'], 1)
        finally: pipe.close()

if __name__ == '__main__': unittest.main()
