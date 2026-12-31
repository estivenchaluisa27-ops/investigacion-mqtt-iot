import unittest

from src.fase1_tap import (encode_remaining_length, parse_connect_client_id,
                           parse_packet, parse_publish, parse_remaining_length,
                           parse_subscribe)


def build_packet(first: int, body: bytes) -> bytes:
    return bytes([first]) + encode_remaining_length(len(body)) + body


def utf(s: str) -> bytes:
    b = s.encode("utf-8")
    return len(b).to_bytes(2, "big") + b


def build_connect(client_id: str) -> bytes:
    body = utf("MQTT") + bytes([4, 2]) + (60).to_bytes(2, "big") + utf(client_id)
    return build_packet(0x10, body)


def build_publish(topic: str, payload: bytes, qos: int = 0, retain: int = 0) -> bytes:
    flags = (qos << 1) | retain
    body = utf(topic) + (b"" if qos == 0 else (1).to_bytes(2, "big")) + payload
    return build_packet(0x30 | flags, body)


class TestFase1Tap(unittest.TestCase):
    def test_remaining_length_roundtrip(self):
        for n in (0, 1, 127, 128, 16383, 16384, 200000):
            enc = encode_remaining_length(n)
            self.assertEqual(parse_remaining_length(enc, 0), (n, len(enc)))

    def test_remaining_length_incomplete(self):
        self.assertIsNone(parse_remaining_length(b"\x80", 0))

    def test_parse_connect_client_id(self):
        pkt = build_connect("dev_a")
        info = parse_packet(pkt)
        self.assertEqual(info["packet_type"], "CONNECT")
        self.assertEqual(info["client_id"], "dev_a")

    def test_parse_publish_qos0(self):
        pkt = build_publish("lab/dev_a/temp", b"x" * 24, qos=0, retain=1)
        info = parse_packet(pkt)
        self.assertEqual(info["packet_type"], "PUBLISH")
        self.assertEqual(info["topic"], "lab/dev_a/temp")
        self.assertEqual(info["qos"], 0)
        self.assertEqual(info["retain"], 1)
        self.assertEqual(info["payload_len"], 24)

    def test_parse_publish_qos1_with_packet_id(self):
        pkt = build_publish("lab/dev_a/status", b"abi", qos=1, retain=0)
        info = parse_packet(pkt)
        self.assertEqual(info["qos"], 1)
        self.assertEqual(info["payload_len"], 3)

    def test_parse_subscribe(self):
        body = (1).to_bytes(2, "big") + utf("lab/shared/#") + bytes([1])
        info = parse_packet(build_packet(0x82, body))
        self.assertEqual(info["packet_type"], "SUBSCRIBE")
        self.assertEqual(info["topics"], [("lab/shared/#", 1)])

    def test_parse_publish_truncated_raises(self):
        with self.assertRaises(ValueError):
            parse_publish(b"\x00\x05lab", 0)


if __name__ == "__main__":
    unittest.main()
