"""Verify lineage and fixed 50/70 masks for the five-class head."""
import torch
from tools.train import create_model
from pipeline import checkpoint_paths, load_pruning_masks

def check_sparse(model,seed,a):
    import torch
    c,m=checkpoint_paths('MSLKNet',seed,'pruned',a)
    dense,_=checkpoint_paths('MSLKNet',seed,'trained',a)
    pruned=torch.load(c,map_location='cpu',weights_only=True)
    original=torch.load(dense,map_location='cpu',weights_only=True)
    scratch=create_model('MSLKNet',a.num_classes)
    scratch.load_state_dict(pruned)
    masks=load_pruning_masks(c,scratch,expected_model_name='MSLKNet',expected_seed=seed,expected_dataset_name=a.dataset_name,expected_dataset_fingerprint=a.dataset_fingerprint,expected_ratio_label='50_70%',expected_architecture_variant='rgb_single_3x3_stride2_stage1_v1')
    assert len(masks)==6 and sum(int((x==0).sum()) for x in masks.values())==6690816
    modules=dict(scratch.named_modules())
    for key,mask in masks.items():
        kernel=modules[key.removesuffix('.weight')].kernel_size
        assert kernel in ((9,9),(15,15)) and not key.startswith('stem.')
        rate=.5 if kernel==(9,9) else .7
        assert int((mask==0).sum())==round(mask.numel()*rate)
        assert torch.equal(pruned[key],original[key]*mask)
    for key,value in original.items():
        if key not in masks:assert torch.equal(pruned[key],value),key
    state=model.state_dict()
    for key,mask in masks.items():assert torch.count_nonzero(state[key].cpu()[mask==0])==0,key
    return {'masked_tensors':6,'removed_positions':6690816,'retained_positions':sum(p.numel() for p in scratch.parameters())-6690816}

