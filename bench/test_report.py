import unittest

import report


def row(variant, rnd, rps, own=1000, clients=1, errors=0):
    us = {"p50": own, "p95": own * 2}
    return {"variant": variant, "round": rnd, "clients": clients, "rps": rps, "p50_ms": 100.0 / rps, "p95_ms": 200.0 / rps, "p99_ms": 300.0 / rps,
            "own_us": us, "infer_us": us, "decode_us": us, "pre_us": us, "post_us": us, "startup_ms": 50.0, "idle_anon_mb": 10.0,
            "top_anon_mb": 20.0, "peak_mb": 30.0, "errors": errors, "other_cpus": 0.5 + rnd}


RUN = {"quick": False, "rounds": 3, "cpu": "cpu", "kernel": "k", "load_before": 0.1,
       "config": {"service_cpus": "0-3", "loadgen_cpus": "12-15", "memory": "2g", "first_warmup_s": 20, "warmup_s": 5, "passes": {"1": 2, "4": 4}, "env": {"WORKERS": "4"}},
       "images": {v: ["sha256:0", "1048576"] for v in "abc"}}


class ReportTest(unittest.TestCase):
    def test_median_and_range(self):
        self.assertEqual(report.spread([3, 1, 2]), (2, 1, 3))

    def test_overlapping_ranges_are_a_tie_and_separate_ones_are_not(self):
        s = {"a": (10, 9, 11), "b": (9.5, 8, 10), "c": (5, 4, 6)}
        self.assertEqual(report.best(s, higher=True), {"a", "b"})
        self.assertEqual(report.best(s, higher=False), {"c"})

    def test_tables(self):
        rows = [row("a", r, 10 + r) for r in range(3)] + [row("b", r, 11 + r) for r in range(3)] + [row("c", r, 5 + r / 10, own=9000) for r in range(3)]
        text = report.render(rows, RUN)
        line = {ln.split("|")[1].strip(): ln for ln in text.splitlines() if ln.startswith("| ")}
        self.assertIn("**11.00** (10.00–12.00)", text)  # a and b tie
        self.assertIn("**12.00** (11.00–13.00)", text)
        self.assertIn("5.10 (5.00–5.20)", text)
        self.assertNotIn("**5.10**", text)
        self.assertIn("c", line)

    def test_container_peak_and_other_load_are_shown(self):
        rows = [row("a", r, 10) | {"peak_mb": 400 + r} for r in range(3)]
        text = report.render(rows, RUN)
        self.assertIn("401** (400–402)", text)
        self.assertIn("até 2.5 CPUs", text)

    def test_errors_and_quick_runs_are_shouted(self):
        self.assertIn("ERROS", report.render([row("a", 0, 1, errors=2)], RUN))
        self.assertNotIn("ERROS", report.render([row("a", 0, 1)], RUN))
        self.assertIn("não serve para conclusões", report.render([row("a", 0, 1)], {**RUN, "quick": True}))


if __name__ == "__main__":
    unittest.main()
