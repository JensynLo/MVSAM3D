"""Dataset metadata must stay local to the selected data root."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sam3d2gs.data.abo import ABOSource


class TestABO(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_metadata_by_source(self):
        tmp_path = self.root
        sources = []
        for count in (1, 2):
            root = tmp_path / str(count)
            for folder, scale in (("rendered", 1), ("depth512", 2)):
                obj = root / folder / "sample"
                obj.mkdir(parents=True)
                frame = {"K": (np.eye(3) * scale).tolist(), "w2c": np.eye(4).tolist()}
                (obj / "camera_params.json").write_text(json.dumps({"frames": [frame] * count}))
            (root / "split.json").write_text(json.dumps({"val_scenes": ["sample", "absent"]}))
            sources.append(ABOSource(str(root)))
        for count, source in enumerate(sources, 1):
            assert source.list_objects("val") == ["sample"]
            assert source.list_objects("train") == []
            assert source.num_views("sample") == count
            assert len(source.cameras("sample")[0]) == count
            assert source._depth_frames("sample")[0]["K"][0][0] == 2

        # A new source must see regenerated metadata even when the path is reused.
        path = root / "rendered" / "sample" / "camera_params.json"
        path.write_text(json.dumps({"frames": [frame]}))
        assert ABOSource(str(root)).num_views("sample") == 1


    def test_split_eviction_between_sources(self):
        tmp_path = self.root
        obj = tmp_path / "rendered" / "x"
        obj.mkdir(parents=True)
        (obj / "camera_params.json").write_text("{}")
        split = tmp_path / "split.json"
        split.write_text('{"val_scenes":["x"]}')
        a, b = ABOSource(str(tmp_path)), ABOSource(str(tmp_path))
        a.list_objects("val").clear()
        assert a.list_objects("val") == []
        assert b.list_objects("val") == ["x"]
        assert a.list_objects("val") == ["x"]
        split.write_text('{"val_scenes":[]}')
        assert a.list_objects("val") == ["x"]
        assert b.list_objects("val") == []
        assert a.list_objects("val") == []


    def test_view_access_without_images(self):

        from sam3d2gs.data.types import ObjectRecord, View

        view = View(None, np.ones((1, 1), dtype=bool), np.eye(3), np.eye(4))
        assert ObjectRecord("x", [view]).view(0) is view
        assert ObjectRecord("x", [view], [8]).view(8) is view
        with self.assertRaises(ValueError):
            _ = view.rgba


if __name__ == "__main__":
    unittest.main()
