"""Exercise the platform payload without submitting jobs or starting a monitor."""

import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def payload(kind, *args):
    result = subprocess.run(
        [sys.executable, "scripts/tp_submit.py", kind, "--dry-run", "--config",
         "configs/abo_train.yaml", *args],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    return json.loads(result.stdout)


sys.path.insert(0, str(ROOT))


class TestSubmission(unittest.TestCase):
    def setUp(self):
        defaults = patch.dict(os.environ)
        defaults.start()
        self.addCleanup(defaults.stop)
        for key in ("MVSAM_TP_SOURCE", "MVSAM_TP_BRANCH", "MVSAM_TP_WORKDIR"):
            os.environ.pop(key, None)

    def test_override_checkout(self):
        from scripts import tp_submit

        source = "https://example.org/team/checkout.git"
        with patch.dict(os.environ, MVSAM_TP_SOURCE=source, MVSAM_TP_BRANCH="dev",
                        MVSAM_TP_WORKDIR="code/checkout"):
            for job in (payload("train", "--exp", "example"), payload("cache", "--shards", "1")):
                self.assertEqual((job["gitSource"], job["gitbranch"]), (source, "dev"))
                self.assertTrue(job["cmd"].startswith("cd code/checkout && bash "))
            replies = ["", "git@example.org:team/checkout.git", "abc\trefs/heads/dev", "abc", "abc"]
            with patch.object(tp_submit, "sh", side_effect=replies) as sh:
                self.assertEqual(tp_submit.check_git(), "abc")
                sh.assert_any_call("git", "ls-remote", "--heads", "origin", "refs/heads/dev")

    def test_cache_payload(self):
        job = payload("cache", "--shards", "1", "--split", "val")
        assert job["jobName"] == "mvsam-cache-val-0of1-dry"
        assert job["cmd"].endswith("bash scripts/tp_cache.sh configs/abo_train.yaml val 0/1 ")
        assert job["gpus"] == 1

    def test_train_payload(self):
        job = payload("train", "--exp", "example", "--gpus", "2", "--train.lr=1e-3")
        assert job["jobName"] == "mvsam-example"
        assert job["cmd"].endswith("bash scripts/tp_train.sh configs/abo_train.yaml "
                                   "/data/datasets/jinsen/SAM3D2GS/runs/example --train.lr=1e-3")
        assert job["gpus"] == 2

    def test_default_github_branch(self):
        for job in (payload("train", "--exp", "example"), payload("cache", "--shards", "1")):
            self.assertEqual(job["gitSource"], "https://github.com/JensynLo/MVSAM3D.git")
            self.assertEqual(job["gitbranch"], "github/mvsam")
            self.assertTrue(job["cmd"].startswith("cd code/MVSAM3D/MVSAM && bash "))

    def test_external_source_requires_its_own_checkout(self):
        from scripts import tp_submit

        with patch.dict(os.environ, MVSAM_TP_SOURCE="https://gitlab.example.org/team/model.git"):
            for override in ({}, {"MVSAM_TP_BRANCH": "dev"}, {"MVSAM_TP_WORKDIR": "code/model"}):
                with (
                    self.subTest(override=override),
                    patch.dict(os.environ, override),
                    self.assertRaisesRegex(SystemExit, "MVSAM_TP_BRANCH.*MVSAM_TP_WORKDIR"),
                ):
                    tp_submit.checkout()

    def test_default_branch_preflight(self):
        from scripts import tp_submit

        remote = "git@github.com:JensynLo/MVSAM3D.git"
        replies = ["", remote, "abc\trefs/heads/github/mvsam", "abc", "abc"]
        with patch.object(tp_submit, "sh", side_effect=replies) as sh:
            self.assertEqual(tp_submit.check_git(), "abc")
            sh.assert_any_call("git", "ls-remote", "--heads", "origin", "refs/heads/github/mvsam")
        with (
            patch.object(tp_submit, "sh", side_effect=["", remote, "abc\trefs/heads/main"]),
            self.assertRaisesRegex(SystemExit, "origin/github/mvsam does not exist"),
        ):
            tp_submit.check_git()

    @patch.dict(os.environ, MVSAM_TP_BRANCH="main")
    def test_training_checkout(self):
        job = payload("cache", "--shards", "1")
        assert job["gitSource"] == "https://github.com/JensynLo/MVSAM3D.git"
        assert job["gitbranch"] == "main"
        assert job["cmd"].startswith("cd code/MVSAM3D/MVSAM && bash ")

    def test_submission_files_are_private_and_cleaned(self):
        from scripts import tp_submit

        paths = []
        body = {"jobName": "same-name"}

        def capture(args, target, tag):
            import shlex

            path = Path(shlex.split(args.split("$(cat ")[1].split(")")[0])[0])
            self.assertEqual(json.loads(path.read_text()), body)
            paths.append(path)
            return '{"jobId": 1}'

        with patch.object(tp_submit, "tp", side_effect=capture), redirect_stdout(io.StringIO()):
            for _ in range(2):
                tp_submit.submit(body, False, "unused")
        self.assertNotEqual(*paths)
        self.assertFalse(any(p.exists() for p in paths))

    @patch.dict(os.environ, MVSAM_TP_BRANCH="main")
    def test_platform_preflight(self):
        from scripts import tp_submit

        source = tp_submit.BASE["gitSource"]
        for replies, message in (
            (["dirty"], "uncommitted"),
            (["", "other"], "origin must match"),
            (["", source, ""], "origin/main does not exist"),
            (["", source, "abc\trefs/heads/main", "def"], "HEAD is not origin/main"),
        ):
            with patch.object(tp_submit, "sh", side_effect=replies), self.assertRaisesRegex(SystemExit, message):
                tp_submit.check_git()
        with patch.object(tp_submit, "sh", side_effect=["", source, "abc\trefs/heads/main", "abc", "abc"]):
            assert tp_submit.check_git() == "abc"


if __name__ == "__main__":
    unittest.main()
