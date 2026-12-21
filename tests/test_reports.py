"""Check the published numbers without downloading input imagery."""

import csv
import unittest
from collections import defaultdict
from pathlib import Path


def read(name):
    with (Path("reports") / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["policy"], row["seed"], row["budget"]


class ReportTests(unittest.TestCase):
    def test_split_and_orders(self):
        patches = read("patches.csv")
        self.assertEqual(len({r["name"] for r in patches}), 187)
        train = {r["tile"] for r in patches if r["role"] != "test"}
        test = {r["tile"] for r in patches if r["role"] == "test"}
        self.assertEqual(len(test), 7)
        self.assertFalse(train & test)
        pool = {r["name"] for r in patches if r["role"] == "pool"}
        orders = defaultdict(list)
        for row in read("orders.csv"):
            order = orders[row["policy"], row["seed"]]
            self.assertEqual(int(row["rank"]), len(order) + 1)
            order.append(row["name"])
        self.assertEqual(len(orders), 33)
        for order in orders.values():
            self.assertCountEqual(order, pool)

    def test_pooled_counts_and_iou(self):
        totals = read("metrics.csv")
        tiles = read("tiles.csv")
        self.assertEqual(len({key(row) for row in totals}), 101)
        grouped = defaultdict(list)
        for row in tiles:
            grouped[key(row)].append(row)
        for row in totals:
            parts = grouped[key(row)]
            self.assertEqual(len({t["tile"] for t in parts}), 7)
            for k in ("tp", "fp", "fn"):
                self.assertEqual(int(row[k]), sum(int(t[k]) for t in parts))
        for row in totals + tiles:
            union = sum(int(row[k]) for k in ("tp", "fp", "fn"))
            self.assertAlmostEqual(float(row["iou"]), int(row["tp"]) / union)
