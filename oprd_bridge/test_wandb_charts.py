import unittest
from types import SimpleNamespace
from wandb_charts import TrainingCharts


class ChartTests(unittest.TestCase):
    def test_sparse_eval_axis_and_generation_only_rate(self):
        charts = TrainingCharts([1, 15])
        charts.update({'step': 0, 'eval': True, 'kl_k3': .8})
        values = charts.update({'step': 1, 'tokens': 100, 't_rollout': 8,
                                't_generate': 2, 't_teacher': 6, 't_train': 10,
                                't_sync': 2, 'cos_layers': [.9, .8], 'kl_k3': .7})
        charts.update({'step': 3, 'eval': True, 'kl_k3': .6})
        self.assertEqual(values['train/generated_tok_s'], 5)
        self.assertEqual(values['train/rollout_tok_s'], 50)
        plots = charts.plots(SimpleNamespace(line_series=lambda **kw: kw))
        kl = plots['charts/kl']
        i = kl['keys'].index('eval/kl_k3')
        self.assertEqual(kl['xs'][i], [0, 3])
        self.assertEqual(kl['ys'][i], [.8, .6])
        self.assertEqual(plots['charts/bridge_cosine']['keys'],
                         ['train/cos_layer_1', 'train/cos_layer_15'])

    def test_power_reward_panels(self):
        charts = TrainingCharts([])
        charts.update({'step': 1, 'opd_surrogate': -.1, 'reward_min': -.5,
                       'reward_max': .8, 'reward_std': .2, 'reward_abs_mean': .1})
        plots = charts.plots(SimpleNamespace(line_series=lambda **kw: kw))
        self.assertEqual(plots['charts/opd_rewards']['keys'],
                         ['train/reward_min', 'train/reward_max'])
        self.assertEqual(plots['charts/opd_reward_scale']['ys'], [[.2], [.1]])
        self.assertNotIn('charts/bridge_loss', plots)

    def test_empty_and_offline_metrics(self):
        charts = TrainingCharts([1])
        self.assertEqual(charts.plots(None), {})
        values = charts.update({'step': 1, 'tokens': 10, 't_rollout': 0,
                                't_train': 1, 't_sync': 0, 't_generate': 0})
        self.assertNotIn('train/rollout_tok_s', values)


if __name__ == '__main__':
    unittest.main()
