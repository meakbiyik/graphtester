"""Regression tests for reproducible Weisfeiler-Lehman labels."""
import hashlib
import os
import runpy
import subprocess
import sys
import unittest
from pathlib import Path

import igraph as ig

# Load the standalone WL module without importing the dataset and GNN dependencies.
WL_PATH = Path(__file__).resolve().parents[1] / "graphtester" / "test.py"
wl = runpy.run_path(str(WL_PATH))
wl_hash = wl["weisfeiler_lehman_hash"]


class WeisfeilerLehmanHashTests(unittest.TestCase):
    def test_graph_and_node_labels_across_hash_seeds(self):
        script = """
import json, runpy, sys
import igraph as ig
wl_hash = runpy.run_path(sys.argv[1])["weisfeiler_lehman_hash"]
graph = ig.Graph.Ring(4)
graph.vs["color"] = ["雪" * 21, "red", "blue", "green"]
for rounds in (0, 1, 3):
    value, labeled = wl_hash(
        graph, node_attr="color", iterations=rounds, return_graph=True
    )
    print(json.dumps([value, labeled.vs["label"]]))
"""
        outputs = [
            subprocess.check_output(
                [sys.executable, "-c", script, str(WL_PATH)],
                env=dict(os.environ, PYTHONHASHSEED=seed),
            )
            for seed in ("1", "42")
        ]
        self.assertEqual(*outputs)

    def test_permutation_with_mixed_lengths(self):
        graph = ig.Graph.Ring(3)
        graph.vs["color"] = ["雪" * 21, "red", "雪" * 20]
        swapped = graph.permute_vertices([1, 0, 2])
        for rounds in (0, 2):
            options = dict(node_attr="color", iterations=rounds, return_graph=True)
            value, labeled = wl_hash(graph, **options)
            other, permuted = wl_hash(swapped, **options)
            if rounds == 0:
                self.assertEqual(labeled.vs["label"][2], "雪" * 20)
            self.assertEqual(value, other)
            self.assertEqual(labeled.vs["label"], permuted.vs[[1, 0, 2]]["label"])

    def test_single_vertex_keeps_all_attributes(self):
        graph = ig.Graph(1)
        graph.vs["first"] = ["雪" * 20]
        graph.vs["second"] = ["雪" * 21]
        graph.vs["third"] = [7]
        value, labeled = wl_hash(
            graph, node_attr=["first", "second", "third"], return_graph=True
        )
        joined = ";".join(["雪" * 20, "雪" * 21, "7"])
        digest = hashlib.blake2b(joined.encode("utf-8"), digest_size=8).digest()
        expected = str(int.from_bytes(digest, "big"))
        self.assertEqual(labeled.vs["label"], [expected])
        self.assertEqual(value, expected)

    def test_marked_node_and_edge_hashes_are_numeric(self):
        graph = ig.Graph.Ring(4)
        for attr, elements in [("node_attr", graph.vs), ("edge_attr", graph.es)]:
            with self.subTest(attr=attr):
                elements["__marked"] = ["1", "0", "0", "0"]
                value = wl_hash(graph, **{attr: "__marked"})
                self.assertRegex(value, r"^[0-9]{1,20}$")
                self.assertEqual(float(value), float(int(value)))

    def test_joined_labels_match_staged_refinement(self):
        graph = ig.Graph.Ring(2)
        graph.vs["x"] = ["a", "x" * 20]
        graph.vs["y"] = ["b", "z"]
        _, initial = wl_hash(
            graph, node_attr=["x", "y"], iterations=0, return_graph=True
        )
        self.assertEqual(initial.vs["label"][0], "a;b")
        self.assertEqual(
            wl_hash(initial, node_attr="label", iterations=1),
            wl_hash(graph, node_attr=["x", "y"], iterations=1),
        )

    def test_short_labels_and_graph_copy(self):
        graph = ig.Graph([(0, 1)])
        graph.vs["color"] = ["a", "b"]
        graph.es["kind"] = [1]
        value, labeled = wl_hash(
            graph, edge_attr="kind", node_attr="color", iterations=1, return_graph=True
        )
        self.assertEqual(value, "-1;a,1;b;-1;b,1;a")
        self.assertEqual(labeled.vs["label"], ["-1;a,1;b", "-1;b,1;a"])
        self.assertEqual(labeled.vs.attributes(), ["label"])
        self.assertEqual(labeled.es["kind"], [1])
        self.assertEqual(graph.vs.attributes(), ["color"])

    def test_repeated_refinement(self):
        graph = ig.Graph.Ring(5)
        value, labeled = wl_hash(
            graph, iterations=3, return_graph=True, return_hash=False
        )
        self.assertIsNone(value)
        self.assertEqual(
            wl_hash(labeled, node_attr="label", iterations=1),
            wl_hash(graph, iterations=4),
        )

    def test_same_process_wl_comparison(self):
        path = ig.Graph([(0, 1), (1, 2), (2, 3)])
        cycle = ig.Graph.Ring(4)
        self.assertTrue(wl["weisfeiler_lehman_test"](path, path.copy()))
        self.assertFalse(wl["weisfeiler_lehman_test"](path, cycle))
