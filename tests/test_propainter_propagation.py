"""验证像素传播拒绝不可靠填入，并保留特征传播的原行为。"""
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from backend.inpaint.propainter_inpaint import PropainterInpaint
from backend.inpaint.video.model import propainter


class ProPainterPropagationTest(unittest.TestCase):
    def setUp(self):
        self.module = propainter.BidirectionalPropagation(3, learnable=False)

    def sample(self, target):
        frames = torch.ones(1, 2, 3, 8, 8)
        masks = torch.zeros(1, 2, 1, 8, 8)
        masks[:, target, :, 2:6, 2:6] = 1
        frames = frames * (1 - masks)
        flows = torch.zeros(1, 1, 2, 8, 8)
        return frames, masks, flows

    def test_consistent_flows_fill_from_either_direction(self):
        for target in (0, 1):
            with self.subTest(target=target), torch.no_grad():
                frames, masks, flows = self.sample(target)
                _, _, output, remaining = self.module(
                    frames, flows, flows, masks, 'nearest')
                self.assertTrue(torch.equal(output, torch.ones_like(frames)))
                self.assertEqual(remaining.count_nonzero().item(), 0)

    def test_image_propagation_only_stacks_final_outputs(self):
        with torch.no_grad():
            frames = torch.randn(1, 4, 3, 8, 8)
            masks = torch.zeros(1, 4, 1, 8, 8)
            masks[:, 1:3, :, 2:6, 2:6] = 1
            flows = torch.zeros(1, 3, 2, 8, 8)
            expected = self.module(frames, flows, flows, masks, 'nearest')[2:]
            with patch('torch.stack', wraps=torch.stack) as stack:
                actual = self.module(frames, flows, flows, masks, 'nearest', final_only=True)
            self.assertEqual(sum(c.kwargs.get('dim') == 1 for c in stack.call_args_list), 2)
            for result, baseline in zip(actual, expected, strict=True):
                self.assertTrue(torch.equal(result, baseline))

    def test_inconsistent_flows_leave_holes_for_network(self):
        for target in (0, 1):
            with self.subTest(target=target), torch.no_grad():
                frames, masks, flows = self.sample(target)
                # 往返误差平方为 0.25：旧容差接受，新容差应拒绝。
                reverse = flows.clone()
                reverse[:, :, 0] = 0.5
                original_masks = masks.clone()
                _, _, output, remaining = self.module(
                    frames, flows, reverse, masks, 'nearest')
                self.assertTrue(torch.equal(output, frames))
                self.assertTrue(torch.equal(remaining, original_masks))
                self.assertTrue(torch.equal(masks, original_masks))

                original_check = propainter.fbConsistencyCheck
                with patch.object(propainter, 'fbConsistencyCheck',
                                  side_effect=lambda fw, bw, **kw: original_check(fw, bw)):
                    _, _, old_output, old_remaining = self.module(
                        frames, flows, reverse, masks, 'nearest')
                self.assertFalse(torch.equal(old_output, output))
                self.assertLess(old_remaining.sum().item(), remaining.sum().item())

    def test_visible_pixels_and_empty_masks_are_preserved(self):
        with torch.no_grad():
            frames, masks, flows = self.sample(0)
            _, _, output, _ = self.module(frames, flows, flows, masks, 'nearest')
            self.assertTrue(torch.equal(output * (1 - masks), frames * (1 - masks)))
            empty = torch.zeros_like(masks)
            _, _, output, remaining = self.module(frames, flows, flows, empty, 'nearest')
            self.assertTrue(torch.equal(output, frames))
            self.assertTrue(torch.equal(remaining, empty))

    def test_learned_features_match_original_consistency_check(self):
        module = propainter.BidirectionalPropagation(128, learnable=True).eval()
        generator = torch.Generator().manual_seed(7)
        features = torch.randn(1, 2, 128, 8, 8, generator=generator)
        flows = torch.zeros(1, 1, 2, 8, 8)
        reverse = flows.clone()
        reverse[:, :, 0] = 0.5
        masks = torch.zeros(1, 2, 2, 8, 8)
        original_check = propainter.fbConsistencyCheck
        with torch.no_grad():
            actual = module(features, flows, reverse, masks)
            with patch.object(propainter, 'fbConsistencyCheck',
                              side_effect=lambda fw, bw, **kw: original_check(fw, bw)):
                expected = module(features, flows, reverse, masks)
        for result, baseline in zip(actual[:3], expected[:3]):
            self.assertTrue(torch.equal(result, baseline))

    def test_raft_only_upsamples_final_inference_step(self):
        import argparse
        from backend.inpaint.video.raft import RAFT

        args = argparse.Namespace(small=False, mixed_precision=False, alternate_corr=False)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(42)
            model = RAFT(args).eval()
            images = torch.randn(2, 1, 3, 128, 128)
            steps = model(*images, iters=3, test_mode=False)
            self.assertEqual(len(steps), 3)
            with patch.object(model, 'upsample_flow', wraps=model.upsample_flow) as upsample:
                _, actual = model(*images, iters=3, test_mode=True)
                upsample.assert_called_once()
            self.assertTrue(torch.equal(actual, steps[-1]))

    def test_bidirectional_raft_encodes_each_frame_once(self):
        import argparse
        from backend.inpaint.video.raft import RAFT
        from backend.inpaint.video.model.modules import flow_comp_raft

        args = argparse.Namespace(small=False, mixed_precision=False, alternate_corr=False)
        with torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(23)
            model = RAFT(args).eval()
            frames = torch.randn(3, 3, 128, 128)
            forward = model(frames[:-1], frames[1:], iters=2)[1]
            backward = model(frames[1:], frames[:-1], iters=2)[1]
            with patch.object(flow_comp_raft, 'initialize_RAFT', return_value=model):
                runner = flow_comp_raft.RAFT_bi(device='cpu')
            with patch.object(model.fnet, 'forward', wraps=model.fnet.forward) as features, \
                    patch.object(model.cnet, 'forward', wraps=model.cnet.forward) as context:
                first, second = runner(frames[None], iters=2)
                for encoder in (features, context):
                    encoder.assert_called_once()
                    self.assertTrue(torch.equal(encoder.call_args.args[0], frames))
            torch.testing.assert_close(first[0], forward)
            torch.testing.assert_close(second[0], backward)

    def test_sparse_masks_skip_clean_neighborhoods_and_keep_context(self):
        runner = object.__new__(PropainterInpaint)
        runner.device = torch.device('cpu')
        runner.mask_dilation, runner.use_half, runner.raft_iter = 0, False, 20
        runner.neighbor_length, runner.ref_stride, runner.sub_video_length = 4, 5, 80
        frames = [np.full((8, 8, 3), (10+i, 20, 70+i), np.uint8) for i in range(16)]
        masks = [np.zeros((8, 8), np.uint8) for _ in frames]
        runner.fix_raft = Mock(side_effect=lambda x, iters: (x[:, :-1, :2], x[:, 1:, :2]))
        np.testing.assert_array_equal(runner.inpaint(frames, masks), frames)
        runner.fix_raft.assert_not_called()

        masks[2][3, 4] = 255
        runner.fix_flow_complete = Mock()
        runner.fix_flow_complete.forward_bidirect_flow.side_effect = lambda flows, masks: (flows, None)
        runner.fix_flow_complete.combine_flow.side_effect = lambda flows, pred, masks: pred
        contexts = []

        def predict(images, flows, masks, updated, count, output_indices):
            contexts.append(((images[0, :, 0, 0, 0] + 1) * 127.5 - 70).round().tolist())
            result = torch.ones(1, count, 3, 8, 8)
            result[:, :, 1] = (-1., 0., .5)[len(contexts)-1]
            result[0, :, 2] = torch.arange(count)[:, None, None] / 8 - 1
            self.assertEqual(len(output_indices), 1)
            return result[:, output_indices]

        runner.model = Mock(side_effect=predict)
        runner.model.img_propagation.side_effect = lambda x, flows, masks, mode: (x, masks)
        expected = np.stack(frames)
        expected[2, 3, 4] = (15, 127, 255)
        with patch('backend.tools.hardware_accelerator.available_memory', return_value=0):
            np.testing.assert_array_equal(runner.inpaint(frames, masks), expected)
        self.assertEqual(runner.fix_raft.call_count, len(frames) - 1)
        self.assertEqual(contexts, [[0, 1, 2, 5, 10, 15], [0, 1, 2, 3, 4, 5, 10, 15],
                                    [2, 3, 4, 5, 6, 0, 10, 15]])
        forward, backward = runner.fix_flow_complete.forward_bidirect_flow.call_args.args[0]
        red = torch.arange(70, 86).float().div(255).mul(2).sub(1)
        self.assertTrue(torch.equal(forward[0, :, 0, 0, 0], red[:-1]))
        self.assertTrue(torch.equal(backward[0, :, 0, 0, 0], red[1:]))


if __name__ == '__main__':
    unittest.main()
