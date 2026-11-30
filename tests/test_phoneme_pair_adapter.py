import torch
from torch import nn

from quran_muaalem.modeling.phoneme_pair_adapter import ZayDhalOutputAdapter


def _head_and_hidden():
    head = nn.Linear(3, 5, bias=True)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.zero_()
        head.bias[1] = 4.0  # ذ
        head.bias[2] = 1.0  # ز
        head.weight[3, 0] = 10.0  # unrelated class
    hidden = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    return head, hidden


def test_pair_adapter_only_changes_dhal_zay_rows_and_preserves_other_scores():
    head, hidden = _head_and_hidden()
    logits = head(hidden)
    adapter = ZayDhalOutputAdapter(
        [1, 2],
        delta_weight=torch.zeros(2, 3),
        delta_bias=torch.tensor([-4.0, 4.0]),
    )

    adapted = adapter.apply(logits, hidden, head.weight, head.bias)

    non_pair = [0, 3, 4]
    assert torch.equal(adapted[:, non_pair], logits[:, non_pair])
    assert logits[0].argmax().item() == 1
    assert adapted[0].argmax().item() == 2
    # A non-pair winner stays unchanged even when the candidate pair score is low.
    assert logits[1].argmax().item() == 3
    assert adapted[1].argmax().item() == 3
    assert torch.equal(adapted[1], logits[1])


def test_pair_adapter_preserves_total_probability_mass_of_other_classes():
    head, hidden = _head_and_hidden()
    logits = head(hidden)
    adapter = ZayDhalOutputAdapter(
        [1, 2],
        delta_weight=torch.zeros(2, 3),
        delta_bias=torch.tensor([-4.0, 4.0]),
    )

    adapted = adapter.apply(logits, hidden, head.weight, head.bias)

    base_probs = logits.softmax(dim=-1)
    adapted_probs = adapted.softmax(dim=-1)
    assert torch.allclose(base_probs[:, [0, 3, 4]], adapted_probs[:, [0, 3, 4]], atol=1e-6)
