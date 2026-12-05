import unittest

import common
import e0_group


class Helpers(unittest.TestCase):
    def test_numel(self):
        self.assertEqual(common.numel([256, 2048, 512]), 268_435_456)
        self.assertEqual(common.numel([]), 1)

    def test_ngram_table_is_not_counted_as_ple_dense(self):
        name = "model.language_model.layers.N.ple.ple_embedding.ngram_embedding.shard_0.weight"
        self.assertEqual(e0_group.group_of(name), "ngram_table")

    def test_unknown_pattern_raises(self):
        with self.assertRaises(ValueError):
            e0_group.group_of("model.language_model.new_thing.weight")

    def test_active_params_scale_only_routed_experts(self):
        patterns = {
            "x.mlp.experts.down_proj": {"params": 2560},
            "x.linear_attn.out_proj.weight": {"params": 100},
            "model.language_model.embed_tokens.weight": {"params": 10},
            "lm_head.weight": {"params": 10},
            "mtp.fc_hidden.weight": {"params": 999},
        }
        out = e0_group.summarise(patterns)
        self.assertEqual(out["main_model"], 2680)
        self.assertEqual(out["active_with_embedding_and_head"], 80 + 120)
        self.assertEqual(out["active_without_embedding_and_head"], 180)


if __name__ == "__main__":
    unittest.main()
