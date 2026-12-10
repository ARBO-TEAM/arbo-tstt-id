import re
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_arbo_tstt_id_colab import (
    compute_wer_cer,
    int_to_id_words,
    normalize_en_text,
    normalize_id_text,
)


class TestIndonesianNumberExpansion(unittest.TestCase):
    def test_units_teens_tens(self) -> None:
        cases = {
            0: "nol",
            1: "satu",
            9: "sembilan",
            10: "sepuluh",
            11: "sebelas",
            12: "dua belas",
            19: "sembilan belas",
            20: "dua puluh",
            21: "dua puluh satu",
            99: "sembilan puluh sembilan",
        }
        for num, expected in cases.items():
            with self.subTest(num=num):
                self.assertEqual(int_to_id_words(num), expected)

    def test_hundreds_thousands_millions(self) -> None:
        cases = {
            100: "seratus",
            101: "seratus satu",
            111: "seratus sebelas",
            205: "dua ratus lima",
            999: "sembilan ratus sembilan puluh sembilan",
            1000: "seribu",
            1001: "seribu satu",
            1100: "seribu seratus",
            1999: "seribu sembilan ratus sembilan puluh sembilan",
            2000: "dua ribu",
            10000: "sepuluh ribu",
            11000: "sebelas ribu",
            100000: "seratus ribu",
            250500: "dua ratus lima puluh ribu lima ratus",
            1000000: "satu juta",
            1001000: "satu juta seribu",
            2500000: "dua juta lima ratus ribu",
            999999999: (
                "sembilan ratus sembilan puluh sembilan juta "
                "sembilan ratus sembilan puluh sembilan ribu "
                "sembilan ratus sembilan puluh sembilan"
            ),
        }
        for num, expected in cases.items():
            with self.subTest(num=num):
                self.assertEqual(int_to_id_words(num), expected)

    def test_out_of_range_raises(self) -> None:
        with self.assertRaises(ValueError):
            int_to_id_words(-1)
        with self.assertRaises(ValueError):
            int_to_id_words(1_000_000_000)


class TestTextNormalization(unittest.TestCase):
    def test_id_thousands_and_punctuation(self) -> None:
        self.assertEqual(
            normalize_id_text("Harga Rp 25.000, bukan 1.250.000!"),
            "harga rp dua puluh lima ribu bukan satu juta dua ratus lima puluh ribu",
        )
        self.assertEqual(
            normalize_id_text("Jum\u2019at, jam 10:30 WIB."),
            "jum'at jam sepuluh tiga puluh wib",
        )
        self.assertEqual(
            normalize_id_text("Kode 0812 dan 0 persen."),
            "kode nol delapan satu dua dan nol persen",
        )

    def test_id_output_charset_and_empty(self) -> None:
        samples = [
            "Tahun 2026: ada 11.000 peserta (99%)!",
            "   Halo---dunia...   ",
            "Nomor 1234567890",
            "!!! ??? ...",
            "",
        ]
        allowed = re.compile(r"^[a-z' ]*$")
        for sample in samples:
            out = normalize_id_text(sample)
            self.assertRegex(out, allowed)
        self.assertEqual(normalize_id_text("!!! ??? ..."), "")
        self.assertEqual(normalize_id_text(""), "")

    def test_en_normalization(self) -> None:
        self.assertEqual(
            normalize_en_text("Don\u2019t stop, it's 100% ready!"),
            "don't stop it's 100 ready",
        )

    def test_wer_cer_metric(self) -> None:
        res = compute_wer_cer(["selamat pagi dunia"], ["selamat malam dunia"])
        self.assertAlmostEqual(res["wer"], 1 / 3, places=4)
        self.assertGreater(res["cer"], 0.0)


if __name__ == "__main__":
    unittest.main()
