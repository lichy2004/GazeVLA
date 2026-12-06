import math
from types import SimpleNamespace

import pytest
import torch

from openpi.models_pytorch import preprocessing_human
from openpi.models_pytorch.gaze_tokenizer import GazeTokenizer
from openpi.models_pytorch.VLIA_pytorch import VLIA_pytorch


@pytest.mark.parametrize("has_visible_gaze", [True, False])
def test_training_masks_cropped_out_gaze(monkeypatch, has_visible_gaze):
    monkeypatch.setattr(torch, "randint", lambda low, high, size, **kwargs: torch.full(size, high - 1, **kwargs))
    monkeypatch.setattr(preprocessing_human, "AUG_ROTATION_ANGLE", 0)

    model = VLIA_pytorch.__new__(VLIA_pytorch)
    torch.nn.Module.__init__(model)
    model.gradient_checkpointing_enabled = False
    model.pi05 = True
    model.gaze_tokenizer = GazeTokenizer()
    model.gaze_init_token = torch.zeros(1, 4)
    model.config = SimpleNamespace(
        image_keys=("base_0_rgb",),
        gaze_cot=True,
        action_horizon=1,
        action_dim=2,
        data_action_dim=2,
        action_loss_weight=1.0,
        gaze_loss_weight=1.0,
        num_image_tokens=1,
        num_text_tokens=1,
        num_gaze_tokens=2,
        gaze_vocab_size=model.gaze_tokenizer.num_bins,
    )
    model.gaze_head = torch.nn.Linear(4, model.config.gaze_vocab_size, bias=False)
    torch.nn.init.zeros_(model.gaze_head.weight)
    model.action_in_proj = torch.nn.Linear(2, 4)
    model.action_out_proj = torch.nn.Linear(4, 2)
    model.time_mlp_in = torch.nn.Identity()
    model.time_mlp_out = torch.nn.Identity()

    attention_masks = []

    def expert_forward(*, attention_mask, inputs_embeds, **kwargs):
        attention_masks.append(attention_mask)
        return inputs_embeds, None

    attention_layer = SimpleNamespace(self_attn=SimpleNamespace(q_proj=model.action_in_proj))
    model.paligemma_with_expert = SimpleNamespace(
        paligemma=SimpleNamespace(language_model=SimpleNamespace(layers=[attention_layer])),
        embed_image=lambda images: images.new_zeros((images.shape[0], 1, 4)),
        embed_language_tokens=lambda tokens: tokens.unsqueeze(-1).expand(-1, -1, 4).float(),
        forward=expert_forward,
    )
    observation = SimpleNamespace(
        images={"base_0_rgb": torch.zeros(2, 3, 224, 224)},
        image_masks={},
        state=torch.zeros(2, 1),
        tokenized_prompt=torch.zeros(2, 1, dtype=torch.long),
        tokenized_prompt_mask=torch.ones(2, 1, dtype=torch.bool),
        token_ar_mask=None,
        token_loss_mask=None,
        action_mask=torch.ones(2, 1, 1, dtype=torch.long),
        gaze=torch.tensor([[112 if has_visible_gaze else 11, 112], [11, 30]]),
        gaze_mask=torch.ones(2, 1, dtype=torch.long),
    )
    actions = torch.zeros(2, 1, 2)

    losses = model(observation, actions, noise=actions, time=torch.ones(2))

    expected_loss = math.log(model.config.gaze_vocab_size) if has_visible_gaze else 0.0
    torch.testing.assert_close(losses["gaze_cross_entropy_loss"], torch.tensor(expected_loss))
    action_attention = attention_masks[0][:, 0, -1] == 0
    torch.testing.assert_close(action_attention[:, -3:-1], torch.tensor([[has_visible_gaze] * 2, [False] * 2]))
    assert action_attention[:, :3].all()
    assert torch.isfinite(losses["total_loss"])
