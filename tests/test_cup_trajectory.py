import math

import numpy as np
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature

from experiments import train_trajectory
from scripts.cup_trajectory import CupTrajectoryConfig, CupTrajectoryPolicy, wrist_features


def test_mixed_durations_align_the_last_grasp_and_release_without_blending_gripper_commands():
    scripted = np.zeros((595, 8), dtype=np.float32)
    scripted[:, 7] = 1
    scripted[235:515, 7] = -1
    keyboard = np.repeat(np.arange(10, dtype=np.float32)[:, None], 8, axis=1)
    keyboard[:, 7] = [1, -1, 1, 1, -1, -1, -1, 1, 1, 1]
    aligned = train_trajectory.align_actions([scripted, keyboard])
    np.testing.assert_array_equal(aligned[0], scripted)
    np.testing.assert_allclose(aligned[1, [0, 235, 375, 515, 594], 0], [0, 4, 5.5, 7, 9])
    np.testing.assert_array_equal(aligned[1, [70, 180, 234, 235, 514, 515, 594], 7], [-1, 1, 1, -1, -1, 1, 1])
    assert set(aligned[1, :, 7]) == {-1, 1}


def test_equal_length_recordings_keep_their_original_frames():
    actions = np.arange(64, dtype=np.float32).reshape(8, 8)
    np.testing.assert_array_equal(train_trajectory.align_actions([actions, actions]), [actions, actions])


def test_mixed_duration_training_reports_an_episode_without_a_release():
    actions = np.ones((10, 8), dtype=np.float32)
    actions[3:8, 7] = -1
    with pytest.raises(ValueError, match="episode 1"):
        train_trajectory.align_actions([actions, actions[:7]])


def test_centroids_use_visible_cups_above_gripper():
    image = torch.zeros(3, 480, 640)
    image[2, 10:20, 20:30] = 1
    image[[0, 2], 60:70, 40:50] = 1
    image[2, 400:, :100] = 1
    assert wrist_features(image, 0.5) == [24.5, 14.5, 44.5, 64.5, 0.5]
    image[:, :375] = 0
    assert all(math.isnan(n) for n in wrist_features(image, 0.5)[:4])


def test_plan_is_batched_clamped_and_held_until_reset():
    config = CupTrajectoryConfig(
        device="cpu", settle_steps=1, trajectory_length=2,
        input_features={"observation.images.wrist": PolicyFeature(FeatureType.VISUAL, (3, 480, 640)),
                        "observation.state": PolicyFeature(FeatureType.STATE, (9,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (8,))})
    model = CupTrajectoryPolicy(config)
    batch = {"observation.images.wrist": torch.zeros(2, 3, 480, 640), "observation.state": torch.zeros(2, 9)}
    batch["observation.state"][:, 6] = torch.tensor([-0.2, 0.4])
    with torch.inference_mode():
        model.home.fill_(0.25)
        model.lower.fill_(-1)
        model.upper.fill_(1)
        model.coefficients[5, :, 0] = 1
        model.coefficients[0, 0, 1] = 3
        model.coefficients[0, 0, 7] = -0.3
        assert torch.equal(model.select_action(batch), model.home.expand(2, 8))
        first = model.select_action(batch)
        assert torch.equal(first[:, 0], batch["observation.state"][:, 6])
        assert (first[:, 1] == 1).all() and (first[:, 7] == -1).all()
        last = model.select_action(batch)
        assert (last[:, 7] == 1).all() and torch.equal(model.select_action(batch), last)
        model.reset()
        assert torch.equal(model.select_action(batch), model.home.expand(2, 8))
