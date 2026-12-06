from types import SimpleNamespace

import pytest
import torch

from openpi.models_pytorch import preprocessing_human


def make_observation(gaze, gaze_mask):
    batch_size = 1 if gaze is None else gaze.shape[0]
    return SimpleNamespace(
        images={"base_0_rgb": torch.zeros(batch_size, 3, 224, 224)},
        image_masks={},
        state=torch.zeros(batch_size, 1),
        tokenized_prompt=None,
        tokenized_prompt_mask=None,
        token_ar_mask=None,
        token_loss_mask=None,
        action_mask=None,
        gaze=gaze,
        gaze_mask=gaze_mask,
    )


def test_gaze_mask_after_crop_and_rotation(monkeypatch):
    monkeypatch.setattr(torch, "randint", lambda low, high, size, **kwargs: torch.full(size, high - 1, **kwargs))
    monkeypatch.setattr(torch, "rand", lambda *size, **kwargs: torch.full(size, 0.99, **kwargs))
    gaze = torch.tensor([[11.0, 30.0], [12.0, 12.0], [100.0, 100.0], [120.0, 120.0]])
    gaze_mask = torch.tensor([[1], [1], [1], [0]])
    observation = make_observation(gaze.clone(), gaze_mask.clone())

    output = preprocessing_human.preprocess_observation_pytorch(observation, train=True)

    # The first point was removed by the crop but rotates back inside the output.
    assert (output.gaze[0] > 0).all() and (output.gaze[0] < 1).all()
    # The second point survives the crop but rotates outside the output.
    assert output.gaze[1, 1].item() == 0
    torch.testing.assert_close(output.gaze_mask, torch.tensor([[0], [0], [1], [0]]))
    torch.testing.assert_close(observation.gaze_mask, gaze_mask)
    torch.testing.assert_close(observation.gaze, gaze)


@pytest.mark.parametrize("has_input_mask", [True, False])
def test_gaze_mask_at_image_boundaries(has_input_mask):
    gaze = torch.tensor([[0.0, 0.0], [223.0, 223.0], [224.0, 100.0], [float("nan"), 50.0]])
    gaze_mask = torch.ones(4, 1, dtype=torch.int64) if has_input_mask else None

    output = preprocessing_human.preprocess_observation_pytorch(make_observation(gaze, gaze_mask))

    assert torch.isfinite(output.gaze).all()
    torch.testing.assert_close(output.gaze[:2], gaze[:2] / 224)
    expected_mask = torch.tensor([[1], [1], [0], [0]], dtype=torch.int64 if has_input_mask else torch.bool)
    torch.testing.assert_close(output.gaze_mask, expected_mask)


def test_preprocessing_without_gaze():
    output = preprocessing_human.preprocess_observation_pytorch(make_observation(None, None))

    assert output.gaze is None
    assert output.gaze_mask is None
