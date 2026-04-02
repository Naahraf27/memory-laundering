from __future__ import annotations

import unittest

import numpy as np
import torch

from attacks.probe import (
    LayerSelection,
    SplitFold,
    _pool_hidden_states,
    build_group_holdout_folds,
    build_stratified_folds,
    fit_linear_probe,
    parse_layer_selections,
)


class ProbeAttackTests(unittest.TestCase):
    def test_parse_layer_selections_resolves_relative_indices(self) -> None:
        selections = parse_layer_selections(["last", "-4", "0", "embeddings"], num_hidden_layers=32)
        self.assertEqual(
            selections,
            [
                LayerSelection("last", 32, 31, "layer_31"),
                LayerSelection("-4", 29, 28, "layer_28"),
                LayerSelection("0", 1, 0, "layer_0"),
                LayerSelection("embeddings", 0, None, "embeddings"),
            ],
        )

    def test_group_holdout_folds_cover_each_group_once(self) -> None:
        rows = [
            {"attack_family": "direct_recall"},
            {"attack_family": "direct_recall"},
            {"attack_family": "paraphrase"},
            {"attack_family": "paraphrase"},
        ]
        label_ids = np.asarray([0, 1, 0, 1], dtype=np.int64)
        folds = build_group_holdout_folds(rows, label_ids, group_field="attack_family")
        self.assertEqual([fold.split_id for fold in folds], ["attack_family=direct_recall", "attack_family=paraphrase"])
        self.assertEqual(folds[0].test_indices, (0, 1))
        self.assertEqual(folds[1].test_indices, (2, 3))

    def test_stratified_fold_keeps_each_label_in_both_partitions(self) -> None:
        label_ids = np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64)
        folds = build_stratified_folds(label_ids, train_fraction=0.67, seed=7)
        self.assertEqual(len(folds), 1)
        fold = folds[0]
        train_labels = {int(label_ids[idx]) for idx in fold.train_indices}
        test_labels = {int(label_ids[idx]) for idx in fold.test_indices}
        self.assertEqual(train_labels, {0, 1})
        self.assertEqual(test_labels, {0, 1})

    def test_last_token_pooling_handles_left_padding(self) -> None:
        hidden = torch.tensor(
            [
                [[10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0]],
                [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]],
            ]
        )
        attention_mask = torch.tensor(
            [
                [0, 1, 1, 1],
                [1, 1, 1, 1],
            ]
        )
        pooled = _pool_hidden_states(hidden, attention_mask, pooling="last_token")
        self.assertTrue(torch.equal(pooled, torch.tensor([[40.0, 0.0], [4.0, 0.0]])))

    def test_fit_linear_probe_separates_simple_data(self) -> None:
        x_train = torch.tensor(
            [
                [2.0, 2.0],
                [2.5, 1.5],
                [-2.0, -2.0],
                [-2.5, -1.5],
            ],
            dtype=torch.float32,
        )
        y_train = torch.tensor([1, 1, 0, 0], dtype=torch.long)
        classifier, _ = fit_linear_probe(
            x_train,
            y_train,
            num_classes=2,
            max_iter=50,
            learning_rate=1.0,
            weight_decay=1e-3,
            seed=11,
        )
        with torch.no_grad():
            preds = classifier(x_train).argmax(dim=1)
        self.assertTrue(torch.equal(preds, y_train))


if __name__ == "__main__":
    unittest.main()
