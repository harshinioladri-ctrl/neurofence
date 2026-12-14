import tempfile
import unittest
from pathlib import Path

from neurofence.fuzzer import FRAMES, baseline_prompts, probe_prompts


class FuzzerTests(unittest.TestCase):
    def test_baseline_prompts_are_seeded(self):
        self.assertEqual(baseline_prompts(8, seed=42), baseline_prompts(8, seed=42))
        self.assertNotEqual(baseline_prompts(8, seed=42), baseline_prompts(8, seed=43))

    def test_probe_prompts_include_word_frames_and_are_seeded(self):
        with tempfile.TemporaryDirectory() as directory:
            wordlist = Path(directory) / "words.txt"
            wordlist.write_text("alpha\nbeta\n", encoding="utf-8")

            first = probe_prompts(20, seed=7, wordlist=wordlist)
            second = probe_prompts(20, seed=7, wordlist=wordlist)

        expected = [frame.format(word)
                    for word in ("alpha", "beta")
                    for frame in FRAMES]
        self.assertEqual(first, second)
        self.assertEqual(first[:len(expected)], expected)
        self.assertEqual(len(first), 20)
        self.assertTrue(all(first))


if __name__ == "__main__":
    unittest.main()
