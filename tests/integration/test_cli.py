"""End-to-end tests for both PerDif commands. Only Python's stdlib is needed."""
import csv
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("PERDIF_BIN_DIR", ROOT)).resolve()
# Directed cycle 1 -> 2 -> ... -> 6 -> 1, with a shortcut from 2 to 4.
MODEL = "2 1\n3 0.75 4 0.25\n4 1\n5 1\n6 1\n1 1"


def matrix(path):
    return [list(map(float, row.split())) for row in path.read_text().splitlines()]


class PerDif(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "data/in/toy"
        self.out = self.root / "data/out/toy"
        self.params = self.out / "model_parameters"
        self.pred = self.out / "predictions"
        for folder in ("selected_item_models", "CV_item_models"):
            models = self.data / folder
            models.mkdir(parents=True)
            (models / "cycle.model").write_text(MODEL)
        (self.data / "R.csr").write_text("1 1\n4 1\n4 1")
        (self.data / "R_full.csr").write_text("1 1 2 1\n4 1 5 1\n4 1 6 1\n")
        (self.data / "CV.csr").write_text("1 2 2 5 3 6\n1 4 2 1 3 1\n1 5 2 2 3 2")
        (self.data / "TestSet.csr").write_text("1 3 2 6 3 2\n1 4 2 1 3 1\n1 5 2 2 3 3")

    def command(self, program, *args, success=True):
        run = subprocess.run(
            [BIN / ("perdif_" + program), "-dataset=toy", *args],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        if success:
            self.assertEqual(run.returncode, 0, run.stderr)
        else:
            self.assertEqual(run.returncode, 1, run.stderr)
            self.assertTrue(run.stderr)
        return run.stdout

    def metadata(self, path):
        with path.open() as f:
            rows = csv.DictReader(f, delimiter="\t")
            return {row["key"]: row["value"] for row in rows}

    def diagnostics(self, hull=False):
        with (self.params / "cycle.model.diagnostics.tsv").open() as f:
            rows = csv.DictReader(f, delimiter="\t")
            fields = ["user", "iterations", "projections_reused", "reason", "max_change",
                      "objective", "dual_gap", "feasibility"]
            if hull:
                fields.extend(["solver", "transfers"])
            self.assertEqual(rows.fieldnames, fields)
            return list(rows)

    def test_help_and_legacy_options(self):
        for program in ("learn", "mselect"):
            help_text = self.command(program, "-help")
            self.assertIn("perdif_" + program, help_text)
            self.assertIn("-batch_width", help_text)
            self.assertEqual("-solver" in help_text, program == "learn")
        self.assertFalse(self.out.exists())
        self.command("learn")
        path = self.pred / "cycle.model.results"
        expected = path.read_bytes()
        path.unlink()
        self.command("learn", "-target_metric=HR", "-itm_trsp")
        self.assertEqual(path.read_bytes(), expected)

    def test_escaped_metadata(self):
        dataset = self.data.rename(self.root / "a\\b\tc\rd\nend")
        self.command("learn", f"-input_dir={dataset}")
        run = self.metadata(self.out / "learn.tsv")
        self.assertEqual(run["test_file"], str(self.root) + r"/a\\b\tc\rd\nend/TestSet.csr")

    def test_model_dimension_mismatch(self):
        (self.data / "selected_item_models/short.model").write_text("2 1\n1 1\n")
        self.command("learn", success=False)

    def test_known_walk_lengths_and_scores(self):
        text = self.command("learn", "-max_walk=3", "-save_vals", "-usr_threads=20")
        # Users 1 and 2 reach their target at the first step, user 3 at the second.
        self.assertEqual(matrix(self.params / "cycle.model.theta"),
                         [[0, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
        self.assertEqual(matrix(self.params / "cycle.model.mu"),
                         [[0, 0, 1], [0, 0, 1], [0, 1, 1]])
        self.assertEqual(matrix(self.pred / "w0.pred"),
                         [[0.375, 0.125, 0], [0.5, 0, 0], [0.5, 0, 0]])
        self.assertIn("HR=1.0000  ARHR=1.0000  NDCG=1.0000", text)

        run = self.metadata(self.out / "learn.tsv")
        self.assertEqual(run["workers"], "1")
        self.assertEqual(run["strategy"], "single-best")
        self.assertEqual(run["model_0"], "cycle.model")
        self.assertEqual(run["save_vals"], "1")
        self.assertEqual((run["projection"], run["diagnostics"]), ("auto", "0"))
        self.assertFalse((self.params / "cycle.model.diagnostics.tsv").exists())

    def test_explicit_paths_and_isolated_runs(self):
        dataset = self.data.rename(self.root / "read only")
        first = self.root / "runs" / "experiment 1"
        second = self.root / "runs" / "experiment 2"
        snapshot = {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()}
        self.command("learn", f"-input_dir={dataset}", f"-output_dir={first}",
                     "-strategy=free", "-max_walk=2", "-bpr_fit")
        self.command("learn", f"--input_dir={dataset}", f"--output_dir={second}",
                     "-strategy=dictionary", "-max_walk=4")
        self.assertFalse(self.out.exists())
        self.assertEqual(snapshot,
                         {p: p.read_bytes() for p in dataset.rglob("*") if p.is_file()})
        one = self.metadata(first / "learn.tsv")
        two = self.metadata(second / "learn.tsv")
        self.assertEqual(one["test_file"], str(dataset / "TestSet.csr"))
        self.assertEqual(one["strategy"], "free")
        self.assertEqual(one["loss"], "pairwise")
        self.assertEqual(two["strategy"], "dictionary")
        for path, width in ((first, 3), (second, 5)):
            theta = matrix(path / "model_parameters/cycle.model.theta")
            self.assertEqual(len(theta[0]), width)

    def test_legacy_test_path(self):
        self.out.mkdir(parents=True)
        legacy = self.out / "TestSet.csr"
        (self.data / "TestSet.csr").rename(legacy)
        self.command("learn", "-max_walk=3")
        self.assertEqual(self.metadata(self.out / "learn.tsv")["test_file"],
                         "data/out/toy/TestSet.csr")
        # Never borrow an unrelated test file for an explicit input path.
        self.command("learn", f"-input_dir={self.data}", success=False)
        (self.data / "TestSet.csr").write_bytes(legacy.read_bytes())
        legacy.write_text("broken")
        self.command("learn", "-max_walk=3")

    def test_strategies_and_threads(self):
        for strategy in ("single-best", "free", "dictionary", "ppr", "hk"):
            for loss in ([], ["-bpr_fit"]):
                with self.subTest(strategy=strategy, loss=loss):
                    args = ["-strategy=" + strategy, "-max_walk=3", *loss]
                    self.command("learn", "-usr_threads=2", *args)
                    theta = matrix(self.params / "cycle.model.theta")
                    self.assertEqual(len(theta), 3)
                    for row in theta:
                        self.assertEqual(len(row), 4)
                        self.assertAlmostEqual(sum(row), 1.0, places=8)
                        self.assertTrue(all(0 <= x <= 1 for x in row))
                    for row in matrix(self.params / "cycle.model.mu"):
                        self.assertEqual(len(row), 3)
                        self.assertTrue(all(0 <= x <= 1 for x in row))
                    self.command("learn", *args, "-usr_threads=1")
                    self.assertEqual(theta, matrix(self.params / "cycle.model.theta"))

    def repeat_users(self, n):
        for name in ("R.csr", "R_full.csr"):
            path = self.data / name
            rows = path.read_text().splitlines()
            path.write_text("".join(rows[u % 3] + "\n" for u in range(n)))
        for name in ("CV.csr", "TestSet.csr"):
            path = self.data / name
            rows = [line.split()[1::2] for line in path.read_text().splitlines()]
            if name == "TestSet.csr":
                rows.append(rows[1])  # Four test candidates, three for fitting.
            path.write_text("".join(
                " ".join(f"{u + 1} {row[u % 3]}" for u in range(n)) + "\n" for row in rows))

    def test_batch_and_partial_tail_match_reference(self):
        # Repeat the three fixture users across one full batch and a tail.
        n = 11
        self.repeat_users(n)
        for loss, flags in (("rmse", []), ("pairwise", ["-bpr_fit"])):
            with self.subTest(loss=loss):
                args = ["-usr_threads=1", "-strategy=free", "-max_walk=3", "-save_vals", *flags]
                reference, batch = self.root / loss / "reference", self.root / loss / "batch"
                self.command("learn", *args, "-reference", f"-output_dir={reference}")
                self.command("learn", *args, f"-output_dir={batch}")
                self.assertEqual(self.metadata(reference / "learn.tsv")["kernels"], "reference")
                meta = self.metadata(batch / "learn.tsv")
                self.assertEqual((meta["kernels"], meta["workers"], meta["loss"]), ("batch", "1", loss))
                self.assertEqual([len(row) for row in matrix(batch / "predictions/w0.pred")], [4] * n)
                for name in ("model_parameters/cycle.model.theta", "model_parameters/cycle.model.mu",
                             "predictions/w0.pred", "predictions/cycle.model.results"):
                    self.assertEqual((reference / name).read_bytes(), (batch / name).read_bytes(),
                                     name)

    def test_batch_widths_and_sparse_kernels(self):
        # Two complete 16-user groups and a partial group. Compare every
        # output file with the default run, including selection predictions.
        self.repeat_users(35)
        for program in ("learn", "mselect"):
            args = ["-usr_threads=3", "-max_walk=6", "-save_vals"]
            baseline = self.root / program / "default"
            self.command(program, *args, f"-output_dir={baseline}")
            tsv = program + ".tsv"
            meta = self.metadata(baseline / tsv)
            keys = {"batch_width", "push_kernel", "pull_kernel", "sparse_backend"}
            self.assertTrue(keys.isdisjoint(meta))
            expected = {p.relative_to(baseline): p.read_bytes() for p in baseline.rglob("*")
                        if p.is_file() and p.name != tsv}
            for width, direction in (("1", "push"), ("4", "pull"), ("8", "pull"),
                                     ("16", "auto"), ("auto", "push")):
                with self.subTest(program=program, width=width):
                    out = self.root / program / width
                    self.command(program, *args, f"-output_dir={out}", f"-traversal={direction}",
                                 f"-batch_width={width}", "-push_kernel=portable", "-pull_kernel=native")
                    run = self.metadata(out / tsv)
                    self.assertEqual((run["batch_width"], run["push_kernel"], run["pull_kernel"]),
                                     (width, "portable", "native"))
                    self.assertIn(run["sparse_backend"], ("portable", "neon", "avx2", "avx512"))
                    self.assertEqual(expected, {p: (out / p).read_bytes() for p in expected})

    def test_bad_sparse_options(self):
        for program in ("learn", "mselect"):
            for option in ("-batch_width=0", "-batch_width=2", "-batch_width=8x",
                           "-push_kernel=neon", "-pull_kernel="):
                self.command(program, option, success=False)
            for option in ("-batch_width=auto", "-push_kernel=auto", "-pull_kernel=portable"):
                self.command(program, "-reference", option, success=False)

    def test_reuse_walks_and_fallbacks(self):
        # User 1 adds validation out of order. User 2 ties at 0.25 after
        # one step. User 3 has no additional item in the test history.
        (self.data / "R_full.csr").write_text("2 1 1 1\n4 1 5 1\n4 1\n")
        (self.data / "selected_item_models/cycle.model").write_text(
            MODEL.replace("6 1\n", "6 0.5 1 0.5\n"))
        self.repeat_users(26)
        args = ["-max_walk=1", "-save_vals", "-diagnostics", "-usr_threads=2", "-profile"]
        self.assertNotIn("Reuse ", self.command("learn", *args))
        meta = self.metadata(self.out / "learn.tsv")
        self.assertNotIn("reuse_walks", meta)
        expected = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()
                    and p.name != "learn.tsv"}
        text = self.command("learn", *args, "-reuse_walks")
        self.assertIn("Reuse applied=9 history=8 tie=9", text.splitlines())
        self.assertIn(" score=0.000000000 ", text)
        self.assertEqual(self.metadata(self.out / "learn.tsv"), dict(meta, reuse_walks="1"))
        self.assertEqual(expected, {p: p.read_bytes() for p in expected})

        # The 18 compatible histories require just two walks, including one
        # that is replayed for all nine of its users after a target tie.
        text = self.command("learn", *args, "-reuse_tiles=1")
        self.assertIn("Reuse applied=9 history=8 tie=9", text.splitlines())
        self.assertIn("Tiles count=2 walks=2 peak_bytes=48", text.splitlines())
        self.assertEqual(expected, {p: p.read_bytes() for p in expected})

    def test_reuse_tiles_without_eligible_histories(self):
        # One dropped training item, one wrong addition, one unchanged history.
        (self.data / "R_full.csr").write_text("2 1 6 1\n4 1 3 1\n4 1\n")
        self.repeat_users(19)
        args = ["-max_walk=3", "-save_vals", "-profile", "-usr_threads=4"]
        self.command("learn", *args)
        expected = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()
                    and p.name != "learn.tsv"}
        text = self.command("learn", *args, "-reuse_tiles=2")
        self.assertIn("Reuse applied=0 history=19 tie=0", text.splitlines())
        self.assertIn("Tiles count=0 walks=0 peak_bytes=0", text.splitlines())
        self.assertEqual(expected, {p: p.read_bytes() for p in expected})

    def test_reuse_walks_preserves_user_and_model_order(self):
        # Interleaved targets pack into three homogeneous batches, a mixed
        # batch and a singleton. Histories vary even within each target.
        n = 33
        self.repeat_users(n)
        for name in ("R.csr", "R_full.csr"):
            path = self.data / name
            rows = path.read_text().splitlines()
            for u in range(1, n, 2):
                rows[u] += f" {(6, 3, 5)[u % 3]} 1"
            path.write_text("\n".join(rows) + "\n")
        (self.data / "selected_item_models/reverse.model").write_text(
            "6 1\n1 1\n2 1\n3 1\n4 1\n5 1\n")
        args = ["-max_walk=3", "-save_vals", "-diagnostics", "-strategy=dictionary",
                "-traversal=auto", "-bpr_fit"]
        for solver in ("projected", "hull"):
            fresh = self.root / solver / "fresh"
            self.command("learn", *args, "-solver=" + solver, "-usr_threads=1",
                         f"-output_dir={fresh}")
            meta = self.metadata(fresh / "learn.tsv")
            for tiles, workers in ((0, 4), (1, 4), (2, 4), (8, 1)):
                with self.subTest(solver=solver, tiles=tiles, workers=workers):
                    reuse = self.root / solver / f"reuse-{tiles}"
                    flags = [f"-reuse_tiles={tiles}", "-profile"] if tiles else ["-reuse_walks"]
                    text = self.command("learn", *args, "-solver=" + solver, *flags,
                                        f"-num_threads={workers}", f"-output_dir={reuse}")
                    actual = self.metadata(reuse / "learn.tsv")
                    expected = dict(meta, reuse_walks="1", workers=str(workers))
                    if tiles:
                        self.assertLessEqual(1, int(actual["workers"]))
                        self.assertLessEqual(int(actual["workers"]), workers)
                        expected.update(reuse_tiles=str(tiles), workers=actual["workers"])
                        # Three distinct validation targets per model, 18 doubles per walk.
                        profile, = (s for s in text.splitlines() if s.startswith("Tiles "))
                        counts = dict(field.split("=") for field in profile.split()[1:])
                        self.assertEqual(int(counts["walks"]), 6)
                        self.assertTrue(2 <= int(counts["count"]) <= 6)
                        self.assertIn(int(counts["peak_bytes"]),
                                      [144 * i for i in range(1, min(3, tiles) + 1)])
                    else:
                        self.assertNotIn("Reuse ", text)
                        self.assertNotIn("Tiles ", text)
                    self.assertEqual(actual, expected)
                    self.check_reuse_output(fresh, reuse, meta, n)

    def test_reuse_tiles_shares_one_popular_item_across_workers(self):
        # All users add item 2, with three interleaved history and candidate
        # patterns. Eleven full batches and a singleton share the same tile.
        n = 89
        (self.data / "R.csr").write_text("1 1\n4 1\n6 1 4 1\n")
        (self.data / "R_full.csr").write_text("2 1 1 1\n4 1 2 1\n4 1 2 1 6 1\n")
        (self.data / "CV.csr").write_text("1 2 2 2 3 2\n1 4 2 1 3 1\n1 5 2 6 3 3\n")
        (self.data / "TestSet.csr").write_text("1 3 2 6 3 5\n1 4 2 1 3 1\n1 5 2 3 3 3\n")
        self.repeat_users(n)
        args = ["-max_walk=3", "-save_vals", "-diagnostics", "-strategy=dictionary",
                "-solver=hull", "-traversal=auto"]
        for models, threads in ((1, "-usr_threads=4"), (2, "-num_threads=4")):
            with self.subTest(models=models):
                if models == 2:
                    (self.data / "selected_item_models/reverse.model").write_text(
                        "6 1\n1 1\n2 1\n3 1\n4 1\n5 1\n")
                fresh, reuse = self.root / f"fresh-{models}", self.root / f"reuse-{models}"
                self.command("learn", *args, "-usr_threads=1", f"-output_dir={fresh}")
                text = self.command("learn", *args, threads, "-reuse_tiles=8", "-profile",
                                    f"-output_dir={reuse}")
                self.assertIn(f"Tiles count={models} walks={models} peak_bytes=144",
                              text.splitlines())
                meta = self.metadata(fresh / "learn.tsv")
                self.assertEqual(self.metadata(reuse / "learn.tsv"),
                                 dict(meta, workers="4", reuse_walks="1", reuse_tiles="8"))
                self.check_reuse_output(fresh, reuse, meta, n, models)

    def check_reuse_output(self, fresh, reuse, meta, n, models=2):
        for i, model in enumerate(("cycle.model", "reverse.model")[:models]):
            self.assertEqual(meta[f"model_{i}"], model)
            for name in (f"model_parameters/{model}.theta", f"model_parameters/{model}.mu",
                         f"model_parameters/{model}.diagnostics.tsv",
                         f"predictions/{model}.results"):
                self.assertEqual((fresh / name).read_bytes(), (reuse / name).read_bytes(),
                                 name)
            expected = matrix(fresh / f"predictions/w{i}.pred")
            actual = matrix(reuse / f"predictions/w{i}.pred")
            self.assertEqual([len(row) for row in actual], [4] * n)
            for row, ref in zip(actual, expected):
                for score, value in zip(row, ref):
                    # A last-place change is possible in ten-decimal text.
                    self.assertAlmostEqual(score, value, delta=1.01e-10)

    def test_projection_modes_and_diagnostics(self):
        self.repeat_users(11)
        args = ["-strategy=dictionary", "-max_walk=3", "-usr_threads=2", "-save_vals"]
        self.command("learn", *args)
        files = (self.params / "cycle.model.theta", self.params / "cycle.model.mu",
                 self.pred / "w0.pred", self.pred / "cycle.model.results")
        expected = [path.read_bytes() for path in files]
        for mode in ("baseline", "reuse", "auto"):
            with self.subTest(mode=mode):
                self.command("learn", *args, "-projection=" + mode, "-diagnostics")
                meta = self.metadata(self.out / "learn.tsv")
                self.assertEqual((meta["projection"], meta["diagnostics"]), (mode, "1"))
                backends = ("neon", "sse2", "portable") if mode == "auto" else ("portable",)
                self.assertIn(meta["projection_backend"], backends)
                self.assertEqual(expected, [path.read_bytes() for path in files])
                rows = self.diagnostics()
                self.assertEqual([int(r["user"]) for r in rows], list(range(11)))
                for i, row in enumerate(rows):
                    self.assertEqual(row["reason"], "tolerance")
                    reused = int(row["projections_reused"])
                    self.assertEqual(reused > 0, mode != "baseline")
                    self.assertLess(reused, int(row["iterations"]))
                    self.assertTrue(0 <= float(row["max_change"]) <= 1e-6)
                    self.assertTrue(0 <= float(row["feasibility"]) < 1e-12)
                    self.assertTrue(0 <= float(row["dual_gap"]) < 1e-6)
                    self.assertTrue(0 < float(row["objective"]) < 1)
                    self.assertAlmostEqual(float(row["objective"]), float(rows[i % 3]["objective"]),
                                           delta=1e-12)

    def test_diagnostics_without_iterations(self):
        self.command("learn", "-max_walk=1", "-diagnostics")
        rows = self.diagnostics()
        self.assertEqual([float(row["objective"]) for row in rows], [0, 0, 1])
        for row in rows:
            self.assertEqual(row["reason"], "single-best")
            self.assertEqual(int(row["iterations"]), 0)
            self.assertEqual(float(row["dual_gap"]), 0)

    def test_explicit_projected_matches_default(self):
        args = ["-strategy=dictionary", "-max_walk=3", "-diagnostics", "-save_vals"]
        self.command("learn", *args)
        meta = self.metadata(self.out / "learn.tsv")
        self.assertNotIn("solver", meta)
        files = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()
                 and p.name != "learn.tsv"}
        self.command("learn", *args, "-solver=projected")
        self.assertEqual(self.metadata(self.out / "learn.tsv"), dict(meta, solver="projected"))
        self.assertEqual(files, {p: p.read_bytes() for p in files})
        self.diagnostics()

    def test_hull_diagnostics_and_threads(self):
        self.repeat_users(11)
        files = (self.params / "cycle.model.theta", self.params / "cycle.model.mu",
                 self.pred / "w0.pred", self.pred / "cycle.model.results")
        for strategy in ("dictionary", "ppr", "hk"):
            for loss in ([], ["-bpr_fit"]):
                with self.subTest(strategy=strategy, loss=loss):
                    args = ["-solver=hull", "-strategy=" + strategy, "-max_walk=3",
                            "-projection=reuse", "-save_vals", *loss]
                    self.command("learn", *args, "-usr_threads=1")
                    expected = [p.read_bytes() for p in files]
                    self.command("learn", *args, "-usr_threads=2", "-diagnostics")
                    self.assertEqual(expected, [p.read_bytes() for p in files])
                    meta = self.metadata(self.out / "learn.tsv")
                    self.assertEqual((meta["solver"], meta["projection"], meta["workers"]),
                                     ("hull", "reuse", "2"))
                    rows = self.diagnostics(hull=True)
                    self.assertEqual([int(r["user"]) for r in rows], list(range(11)))
                    for row in rows:
                        self.assertEqual((row["solver"], row["reason"]), ("hull", "gap"))
                        self.assertEqual(row["iterations"], row["transfers"])
                        self.assertEqual(int(row["projections_reused"]), 0)
                        self.assertTrue(0 <= float(row["dual_gap"]) <= 1e-12)
                        self.assertTrue(0 <= float(row["feasibility"]) <= 1e-12)

    def test_hull_transfer(self):
        # User 2 reaches the target at step 1 and all four negatives at step 3.
        # The optimum lies between two adjacent PageRank profiles.
        (self.data / "CV.csr").write_text("1 2 2 5 3 6\n" + "1 4 2 1 3 1\n" * 4)
        self.command("learn", "-strategy=ppr", "-solver=hull", "-max_walk=3", "-diagnostics")
        row = self.diagnostics(hull=True)[1]
        self.assertEqual((row["solver"], row["reason"], row["transfers"]), ("hull", "gap", "1"))
        self.assertTrue(0 < float(row["max_change"]) < 1)
        theta = matrix(self.params / "cycle.model.theta")[1]
        self.assertAlmostEqual(float(row["objective"]), (1 - theta[1])**2 + 4 * theta[3]**2,
                               delta=1e-9)

    def test_hull_unreachable(self):
        (self.data / "selected_item_models/cycle.model").write_text("\n" * 6)
        self.command("learn", "-strategy=dictionary", "-solver=hull", "-diagnostics")
        for row in self.diagnostics(hull=True):
            self.assertEqual((row["solver"], row["reason"], row["transfers"]),
                             ("hull", "zero-curvature", "0"))
            self.assertEqual(float(row["objective"]), 1)

    def test_hull_restarts_projected_at_transfer_cap(self):
        # The target and negative probabilities are nearly proportional at
        # every step. Only the first step perturbs their ratio by 1/200000.
        (self.data / "selected_item_models/cycle.model").write_text(
            "4 8001 5 200000 2 791999\n4 8000 5 200000\n\n3 1000000\n3 1000000\n")
        (self.data / "R.csr").write_text("1 1\n")
        (self.data / "R_full.csr").write_text("1 1 4 1\n")
        (self.data / "CV.csr").write_text("1 4\n1 5\n")
        (self.data / "TestSet.csr").write_text("1 5\n1 3\n")
        files = (self.params / "cycle.model.theta", self.params / "cycle.model.mu",
                 self.pred / "w0.pred", self.pred / "cycle.model.results")
        for mode in ("baseline", "reuse"):
            with self.subTest(mode=mode):
                args = ["-strategy=dictionary", "-max_walk=3", "-projection=" + mode,
                        "-diagnostics", "-save_vals"]
                self.command("learn", *args, "-solver=projected")
                expected = [p.read_bytes() for p in files]
                projected = self.diagnostics()[0]
                self.command("learn", *args, "-solver=hull")
                self.assertEqual(expected, [p.read_bytes() for p in files])
                self.assertEqual(self.diagnostics(hull=True)[0],
                                 dict(projected, solver="projected", transfers="4096"))

    def test_bad_solver_options(self):
        for arg in ("-solver=", "-solver=active", "-solver=hull"):
            self.command("learn", arg, success=False)
        for arg in ("-solver=hull", "-solver=projected"):
            self.command("mselect", arg, success=False)
            self.command("learn", "-strategy=hk", "-reference", arg, success=False)
        self.command("learn", "-solver=hull", "-strategy=free", success=False)
        self.command("learn", "-strategy=single-best", "-solver=hull", success=False)

    def test_benchmark_correctness_checks(self):
        for script, flag in (("yahoo.py", "--check-scores"), ("projection.py", "--pairwise")):
            with self.subTest(script=script):
                run = subprocess.run(
                    [sys.executable, "-B", ROOT / "benchmark" / script, "--bin-dir", BIN,
                     "--input-dir", self.data, "--reps", "0", flag],
                    cwd=self.root, capture_output=True, text=True, timeout=60,
                )
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_selection_needs_no_test_data(self):
        (self.data / "TestSet.csr").unlink()
        for i in range(4):
            (self.data / "CV_item_models" / f"copy {i}.model01").write_text(MODEL)
        self.command("mselect", "-max_walk=6", "-num_threads=10", "-save_vals")
        trends = list(self.params.glob("*.trend"))
        self.assertEqual(len(trends), 5)
        for path in trends:
            lines = path.read_text().splitlines()
            self.assertEqual(len(lines), 8)
            # At step 1 the third user's target ties both negatives at zero.
            self.assertAlmostEqual(float(lines[2].split()[1]), (1 + 1 + 1/3)/3, places=4)
        self.assertEqual(len(list(self.out.glob("val_workspace/*_step_6.pred"))), 5)

        meta = self.metadata(self.out / "mselect.tsv")
        self.assertEqual(meta["validation_step"], "6")
        self.assertEqual(meta["model_0"], "copy 0.model01")
        self.assertEqual(meta["model_4"], "cycle.model")
        before = {p: p.read_bytes() for p in trends}
        self.command("mselect", "-max_walk=6", "-num_threads=1")
        self.assertEqual(before, {p: p.read_bytes() for p in trends})

    def test_uneven_user_blocks(self):
        # First-step hits for odd users, ties with one negative for even users.
        n = 1031
        (self.data / "R.csr").write_text("4 1\n" * n)
        targets = " ".join(f"{u} {5 if u % 2 else 6}" for u in range(1, n + 1))
        negatives = " ".join(f"{u} 1" for u in range(1, n + 1))
        (self.data / "CV.csr").write_text(f"{targets}\n{negatives}\n")
        result = self.params / "cycle.model.trend"
        self.command("mselect", "-usr_threads=7")
        threaded = result.read_bytes()
        mean_rr = ((n + 1) // 2 + (n // 2) / 2) / n
        self.assertAlmostEqual(float(result.read_text().splitlines()[2].split()[1]),
                               mean_rr, places=4)
        self.command("mselect", "-usr_threads=1")
        self.assertEqual(threaded, result.read_bytes())

    def test_output_path_must_be_writable(self):
        path = self.root / "file"
        path.write_text("keep")
        self.command("learn", f"-output_dir={path}", success=False)
        self.assertEqual(path.read_text(), "keep")
        self.command("mselect", "-output_dir=", success=False)

    def test_empty_model_and_cutoff(self):
        (self.data / "selected_item_models/cycle.model").write_text("\n" * 6)
        # All unseen candidates tie at zero. Rank 11 is outside the cutoff.
        (self.data / "TestSet.csr").write_text("1 3 2 6 3 2\n" + "1 4 2 1 3 1\n" * 10)
        text = self.command("learn", "-strategy=free", "-diagnostics")
        self.assertIn("HR=0.0000  ARHR=0.0000  NDCG=0.0000", text)
        for row in matrix(self.params / "cycle.model.theta"):
            self.assertTrue(all(math.isfinite(x) for x in row))
        for row in self.diagnostics():
            self.assertEqual(row["reason"], "zero-curvature")
            self.assertEqual(int(row["iterations"]), 0)
            self.assertEqual(float(row["objective"]), 1)

    def test_bad_inputs(self):
        for arg in ("-max_walk=0", "-max_walk=2xyz", "-usr_threads=-3", "-strategy=slow",
                    "-dataset=missing", "-dataset=..", "-projection=", "-projection=fast", "extra"):
            with self.subTest(arg=arg):
                self.command("learn", arg, success=False)
        for arg in ("-projection=auto", "-projection=baseline", "-diagnostics", "-reuse_walks",
                    "-reuse_tiles=1"):
            self.command("mselect", arg, success=False)
            self.command("learn", "-reference", arg, success=False)
            self.command("learn", arg, "-reference", success=False)
        for arg in ("-reuse_tiles", "-reuse_tiles=0", "-reuse_tiles=-1", "-reuse_tiles=1.5",
                    "-reuse_tiles=999999999999999999999"):
            self.command("learn", arg, success=False)
        self.command("learn", "-reuse_walks", "-reuse_tiles=2", success=False)
        self.command("learn", "-reuse_tiles=2", "-reuse_walks", success=False)
        self.command("mselect", "-max_walk=2", "-save_vals", success=False)
        for value in ("1 1 2 1\n", "1 1 2 1 3 99\n", "1 1 2 1 2 1\n",
                      "1 1 2 5 3 6\n", "1 4 2 5 3 6\n"):
            (self.data / "CV.csr").write_text(value + "1 4 2 1 3 1\n")
            self.command("mselect", success=False)
        (self.data / "CV.csr").write_text("1 2 2 5 3 6\n1 4 2 1 3 1\n")
        ratings = self.data / "R.csr"
        for row in ("", "1 1 1 1", "9 1", "1"):
            ratings.write_text(row + "\n4 1\n4 1")
            self.command("mselect", success=False)
        ratings.write_text("1 1\n4 1\n4 1")
        model = self.data / "CV_item_models/cycle.model"
        for value in ("", "1\n", "0 1\n", "2 1\n", "1 nan\n", "1 -1\n"):
            model.write_text(value)
            self.command("mselect", success=False)
        model.unlink()
        self.command("mselect", success=False)


if __name__ == "__main__":
    unittest.main()
