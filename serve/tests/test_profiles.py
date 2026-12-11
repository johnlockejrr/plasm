import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from plasm_serve.profiles import find_profile, load_profiles, resolve  # noqa: E402


class TestProfiles(unittest.TestCase):
    def test_bundled_profiles_load_and_validate(self):
        profs = load_profiles()
        self.assertGreaterEqual(len(profs), 2)

    def test_qwen4_thinking_matches_model_card(self):
        p, name, mode = resolve("Qwen4-35B-A3B", True)
        self.assertEqual((name, mode), ("qwen4", "thinking"))
        self.assertEqual(
            (p.temperature, p.top_p, p.top_k, p.min_p, p.presence_penalty, p.repetition_penalty),
            (1.0, 0.95, 20, 0.0, 0.0, 1.0),
        )

    def test_qwen4_non_thinking_matches_model_card(self):
        p, name, mode = resolve("qwen4-35b-a3b-exl3", False)
        self.assertEqual((name, mode), ("qwen4", "non_thinking"))
        self.assertEqual(
            (p.temperature, p.top_p, p.top_k, p.min_p, p.presence_penalty, p.repetition_penalty),
            (0.7, 0.8, 20, 0.0, 1.5, 1.0),
        )

    def test_default_mode_when_unspecified(self):
        _, _, mode = resolve("Qwen4-35B-A3B", None)
        self.assertEqual(mode, "thinking")

    def test_request_fields_override(self):
        p, _, _ = resolve("Qwen4-35B-A3B", False, {"temperature": 0.2, "top_k": None, "seed": 7})
        self.assertEqual(p.temperature, 0.2)
        self.assertEqual(p.top_k, 20)  # None means "not given"
        self.assertEqual(p.seed, 7)
        self.assertEqual(p.presence_penalty, 1.5)

    def test_unknown_model_gets_generic(self):
        _, name, _ = resolve("some-other-model", None)
        self.assertEqual(name, "generic")

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            resolve("Qwen4-35B-A3B", None, {"top_z": 0.5})

    def test_invalid_override_rejected(self):
        with self.assertRaises(ValueError):
            resolve("Qwen4-35B-A3B", None, {"top_p": 0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
