"""Kiểm tra nhịp gọi API và retry quota, mô phỏng thời gian để không cần chờ thật."""
import os
import unittest
from unittest.mock import patch

import httpx
from google.genai.errors import ClientError

from scripts.generation import gemini_generator as gemini


class GeminiRequestTests(unittest.TestCase):
    def test_daily_quota_error_stops_without_waiting_for_a_minute(self):
        error = ClientError(429, {"error": {
            "code": 429, "message": "Daily quota",
            "details": [{"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}],
        }})
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GEMINI_REQUEST_INTERVAL": "0"}),
            patch.object(gemini, "_request_ready_at", 0.0),
            patch.object(gemini.time, "sleep") as sleep,
            patch.object(gemini.genai, "Client") as factory,
        ):
            request = factory.return_value.__enter__.return_value.models.generate_content
            request.side_effect = error
            with self.assertRaises(ClientError):
                gemini.request_gemini("question", None)
            request.assert_called_once()
            sleep.assert_not_called()

    def test_quota_wait_and_client_calls_are_recorded_separately(self):
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GEMINI_REQUEST_INTERVAL": "5"}),
            patch.object(gemini, "_request_ready_at", 15.0),
            patch.object(gemini.time, "monotonic", side_effect=[11.0, 15.0]),
            patch.object(gemini.time, "perf_counter", side_effect=[100.0, 104.0]),
            patch.object(gemini.time, "sleep"),
            patch.object(gemini.genai, "Client"),
        ):
            with gemini.track_gemini_requests() as usage:
                gemini.request_gemini("question", None)
        self.assertEqual(usage["quota_wait_seconds"], 4.0)
        self.assertEqual(usage["client_calls"], 1)

    def test_all_requests_share_the_same_minimum_interval(self):
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GEMINI_REQUEST_INTERVAL": "5"}),
            patch.object(gemini, "_request_ready_at", 0.0),
            patch.object(gemini.time, "monotonic", side_effect=[10.0, 10.0, 11.0, 15.0]),
            patch.object(gemini.time, "sleep") as sleep,
            patch.object(gemini.genai, "Client") as factory,
        ):
            request = factory.return_value.__enter__.return_value.models.generate_content
            gemini.request_gemini("first", None)
            gemini.request_gemini("second", None)
            self.assertEqual(request.call_count, 2)
            sleep.assert_called_once_with(4.0)

    def test_quota_error_waits_and_retries(self):
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GEMINI_REQUEST_INTERVAL": "0"}),
            patch.object(gemini, "_request_ready_at", 0.0),
            patch.object(gemini.time, "sleep") as sleep,
            patch.object(gemini.genai, "Client") as factory,
        ):
            request = factory.return_value.__enter__.return_value.models.generate_content
            request.side_effect = [ClientError(429, {"error": {"code": 429, "message": "Quota"}}), "ok"]
            self.assertEqual(gemini.request_gemini("question", None), "ok")
            self.assertEqual(request.call_count, 2)
            sleep.assert_called_once_with(60)

    def test_transient_protocol_error_retries_with_backoff_and_raises_after_three(self):
        err = httpx.RemoteProtocolError("Server disconnected")
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test", "GEMINI_REQUEST_INTERVAL": "0"}),
            patch.object(gemini, "_request_ready_at", 0.0),
            patch.object(gemini.time, "sleep") as sleep,
            patch.object(gemini.genai, "Client") as factory,
        ):
            request = factory.return_value.__enter__.return_value.models.generate_content
            request.side_effect = [err, err, "ok"]
            self.assertEqual(gemini.request_gemini("question", None), "ok")
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])

            sleep.reset_mock()
            request.side_effect = [err, err, err]
            with self.assertRaises(httpx.RemoteProtocolError):
                gemini.request_gemini("question", None)
            self.assertEqual([c.args[0] for c in sleep.call_args_list], [1, 2])


if __name__ == "__main__":
    unittest.main()
