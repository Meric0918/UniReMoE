"""The PH-only objective uses one independent triplet gate per mechanism."""
import pytest
import torch

from test_ph_objective import experiment, inputs
from source.plm_unified.stage_final_gated_model import StageFinalGatedOutput
from source.plm_unified.stage_final_new import StageFinalNewBindingModel
from source.plm_unified.stage_final_new_gated import StageFinalNewGatedBindingModel, StageFinalNewGatedSettings
from source.plm_unified.stage_final_trainer import build_stage_final_optimizer


@pytest.mark.parametrize('experiment', ['stage_final_new_gated'], indirect=True)
def test_independent_gates(experiment):
    _, config, _ = experiment
    s = config.stage_final
    model = StageFinalNewGatedBindingModel(config).eval()
    baseline = StageFinalNewBindingModel(config).eval()
    baseline.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith('sample_')})
    x = inputs(config)
    original = baseline.forward_all(*x)
    optimizer = build_stage_final_optimizer(model, s)
    routers = next(g for g in optimizer.param_groups if g['name'] == 'routers')
    router_ids = {id(r) for r in routers['params']}
    for gate in (model.sample_constraint, model.sample_fusion):
        assert all(id(p) in router_ids for p in gate.parameters())

    labels = {'ph': torch.tensor([1., 0., 1.]), 'pht': torch.tensor([1., 0., 0.])}
    masks = {t: v.isfinite() for t, v in labels.items()}
    s.sample_constraint_enabled = False
    expected = baseline.compute_loss(original, labels, masks, task='pht', settings=s, epoch=1)
    for fusion_on in (False, True):
        for constraint_on in (False, True):
            model.sample_fusion_enabled = fusion_on
            model.sample_constraint_enabled = s.sample_constraint_enabled = constraint_on
            out = model.forward_all(*x)
            torch.testing.assert_close(out.sample_constraint_gate, torch.full((3,), .525 if constraint_on else 1.))
            torch.testing.assert_close(out.fusion_beta, original.fusion_beta * (.9 if fusion_on else 1.))
            assert out.fusion_beta[~x[1]].count_nonzero() == 0
            if not fusion_on and not constraint_on:
                loss = model.compute_loss(out, labels, masks, task='pht', settings=s, epoch=1)
                torch.testing.assert_close(loss.components, expected.components, rtol=0, atol=0)
            if not fusion_on:
                torch.testing.assert_close(out.logits, original.logits, rtol=0, atol=0)
            else:
                assert not torch.equal(out.logits['pht'], original.logits['pht'])


def test_weighted_hierarchy_with_missing_pt_and_directed_gradients():
    s = StageFinalNewGatedSettings(consistency_warmup_epochs=1, consistency_ramp_epochs=1)
    # Two PH+/PHT+, one PH-/PHT-, one discordant, and one missing PH label.
    labels = {'ph': torch.tensor([1., 1., 0., 1., float('nan')]),
              'pht': torch.tensor([1., 1., 0., 0., 0.])}
    masks = {t: v.isfinite() for t, v in labels.items()}
    logits = {'ph': torch.logit(torch.full((5,), .2)).requires_grad_(),
              'pht': torch.logit(torch.tensor([.6, .8, .7, .9, .9])).requires_grad_()}
    gates = torch.tensor([.2, .6, .4, .9, .9], requires_grad=True)
    out = StageFinalGatedOutput(logits, {'pht': torch.full((5, 4), .25)}, sample_constraint_gate=gates)

    def loss(epoch):
        return StageFinalNewGatedBindingModel.compute_loss(out, labels, masks, task='pht', settings=s, epoch=epoch)

    warmup = loss(1)
    warmup.total.backward(retain_graph=True)
    assert gates.grad is None
    assert warmup.components['gate_regularization'].item() == 0
    active = loss(2)
    s.sample_constraint_enabled = False
    baseline = loss(2)
    torch.testing.assert_close(active.supervised, baseline.supervised)
    components = active.components
    assert components['hierarchy_positive'].item() == pytest.approx((.5 * .35**2 + 1.5 * .55**2) / 2)
    assert components['hierarchy_negative'].item() == pytest.approx(.45**2)
    assert components['gate_regularization'].item() == pytest.approx(s.hierarchy_lambda * .001 * .25)
    dh, dt, dg = torch.autograd.grad(components['hierarchy'], (logits['ph'], logits['pht'], gates))
    assert dh[:2].lt(0).all() and dh[2:].count_nonzero() == 0
    assert dt[2] > 0 and dt[[0, 1, 3, 4]].count_nonzero() == 0
    assert dg[:2].count_nonzero() == 2 and dg[2:].count_nonzero() == 0

    s.sample_constraint_enabled = True
    masks['ph'].fill_(False)
    empty = loss(2)
    assert empty.counts['hierarchy'] == 0
    torch.testing.assert_close(empty.total, empty.components['native_bce'])
