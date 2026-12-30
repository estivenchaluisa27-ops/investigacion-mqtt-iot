"""Pruebas de la conversion MQTTset -> sobre de features (payload_len real)."""

from __future__ import annotations

import unittest

import pandas as pd

from src.features import parse_envelope
from src.prepare_mqttset import _application_payload_len, _envelope_from_row


class TestPayloadLen(unittest.TestCase):
    def test_publish_qos0_subtracts_topic_and_length_prefix(self):
        # mqtt.len = 2 (topic len) + 8 (topic) + 2 (payload "78")
        self.assertEqual(_application_payload_len(3, "Humidity", 0.0, 12.0), 2)

    def test_publish_qos1_subtracts_packet_id(self):
        # 2 + 8 (topic) + 2 (packet id) + 5 (payload)
        self.assertEqual(_application_payload_len(3, "Humidity", 1.0, 17.0), 5)

    def test_publish_topic_length_is_utf8_bytes(self):
        # "ñ" son 2 bytes; mqtt.len = 2 + 2 + 3 = 7
        self.assertEqual(_application_payload_len(3, "ñ", 0.0, 7.0), 3)

    def test_publish_uses_raw_topic_before_truncation(self):
        long_topic = "a" * 70
        # 2 + 70 + 4 = 76
        self.assertEqual(_application_payload_len(3, long_topic, 0.0, 76.0), 4)

    def test_control_events_have_zero_payload(self):
        for msgtype in (1, 2, 8, 14):
            with self.subTest(msgtype=msgtype):
                self.assertEqual(_application_payload_len(msgtype, None, 0.0, 30.0), 0)
                self.assertEqual(_application_payload_len(msgtype, "topic", 1.0, 30.0), 0)

    def test_malformed_lengths_clamp_to_zero(self):
        self.assertEqual(_application_payload_len(3, "Humidity", 0.0, 5.0), 0)
        self.assertEqual(_application_payload_len(3, "Humidity", 1.0, 11.0), 0)
        self.assertEqual(_application_payload_len(3, "Humidity", 0.0, float("nan")), 0)
        self.assertEqual(_application_payload_len(3, None, 0.0, 4.0), 2)

    def test_envelope_from_row_uses_real_payload_and_validates(self):
        row = pd.Series({
            "frame.time_epoch": 1.5,
            "ip.src": "10.0.0.2",
            "mqtt.msgtype": 3,
            "mqtt.topic": "Humidity",
            "mqtt.qos": 0,
            "mqtt.retain": 0,
            "mqtt.len": 12,
            "mqtt.clientid": "sensor_1",
        })
        env = _envelope_from_row(row)
        self.assertEqual(env["payload_len"], 2)
        self.assertEqual(env["ts"], 1500.0)
        self.assertEqual(parse_envelope(env).payload_len, 2)

    def test_envelope_from_row_connect_has_zero_payload(self):
        row = pd.Series({
            "frame.time_epoch": 1.5,
            "ip.src": "10.0.0.2",
            "mqtt.msgtype": 1,
            "mqtt.topic": None,
            "mqtt.qos": None,
            "mqtt.retain": 0,
            "mqtt.len": 25,
            "mqtt.clientid": "sensor_1",
        })
        env = _envelope_from_row(row)
        self.assertEqual(env["payload_len"], 0)
        self.assertEqual(env["topic"], "_session")
        self.assertEqual(env["session_event"], "connect")


if __name__ == "__main__":
    unittest.main()
