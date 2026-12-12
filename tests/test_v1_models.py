import json

import pytest
import torch

from serving import inference
from serving.v1_models import V1Model


def test_manifest_entries_are_complete():
    models = json.loads(inference.V1_MANIFEST.read_text())["models"]
    assert len({m["id"] for m in models}) == len(models) == 6
    for m in models:
        assert m["head"] in ("au", "learnable") and m["selection"] in ("test", "validation")
        assert len(set(m["classes"])) == len(m["classes"]) >= 6
        assert 0 < m["test_uar"] <= 100 and 0 < m["test_war"] <= 100


@pytest.mark.slow
@pytest.mark.parametrize("head,k,gelu", [("au", 3, True), ("learnable", 1, False)])
def test_v1_model_parameter_names_and_forward(head, k, gelu):
    model = V1Model(num_classes=6, head=head, k=k, proj_gelu=gelu).eval()
    keys = model.state_dict().keys()
    # names of the training scripts, so a v1 checkpoint loads with strict=True
    assert "backbone.blocks.0.attn.qkv.lora_A" in keys and "cls_head.5.weight" in keys
    assert ("anchor_head.au_composition" in keys) == (head == "au")
    with torch.no_grad():
        assert model(torch.zeros(1, 2, 3, 224, 224)).shape == (1, 6)
