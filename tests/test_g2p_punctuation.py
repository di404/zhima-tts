import os
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "train"))

from zh_phonemes import ID_PAU, pinyin_text_to_ids_tones


class TestG2PPunctuationPauses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin_path = REPO_ROOT / "zhima-g2p"
        cls.model_path = REPO_ROOT / "models" / "zhima-g2p-10kb.zg2u"
        if not cls.bin_path.exists():
            subprocess.run(["make", "zhima-g2p"], cwd=REPO_ROOT, check=True)

    def _run_g2p(self, text: str) -> str:
        res = subprocess.run(
            [str(self.bin_path), str(self.model_path), text],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    def test_fullwidth_and_ascii_brackets_produce_pauses(self):
        self.assertEqual(self._run_g2p("你好（世界）"), "ni2 hao3 _ shi4 jie4 _")
        self.assertEqual(self._run_g2p("你好【世界】"), "ni2 hao3 _ shi4 jie4 _")
        self.assertEqual(self._run_g2p("你好(世界)"), "ni2 hao3 _ shi4 jie4 _")
        self.assertEqual(self._run_g2p("你好[世界]"), "ni2 hao3 _ shi4 jie4 _")
        self.assertEqual(self._run_g2p("（世界）你好"), "shi4 jie4 _ ni2 hao3")

    def test_brackets_preserve_adjacent_question_and_exclamation(self):
        self.assertEqual(self._run_g2p("你好（世界）？"), "ni2 hao3 _ shi4 jie4 ?")
        self.assertEqual(self._run_g2p("你好（世界）！"), "ni2 hao3 _ shi4 jie4 !")
        self.assertEqual(self._run_g2p("你好（世界？）。"), "ni2 hao3 _ shi4 jie4 ?")

    def test_dash_and_ellipsis_produce_pauses(self):
        self.assertEqual(self._run_g2p("你好——世界"), "ni2 hao3 _ shi4 jie4")
        self.assertEqual(self._run_g2p("你好……世界"), "ni2 hao3 _ shi4 jie4")

    def test_zh_phonemes_normalizes_brackets_and_dashes_to_pause(self):
        ids, _ = pinyin_text_to_ids_tones("ni2 hao3（shi4 jie4）")
        self.assertIn(ID_PAU, ids)
        ids2, _ = pinyin_text_to_ids_tones("ni2 hao3【shi4 jie4】")
        self.assertIn(ID_PAU, ids2)


if __name__ == "__main__":
    unittest.main()
