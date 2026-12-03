"""Structure, confidence, pocket crop and affinity as one exported program."""

from __future__ import annotations

import torch

from boltz.model.models.boltz2 import (
    confidence_score,
)  # fork (graph-fixes): where-based, no host sync
from boltz.model.modules.pocket_features import PocketFeatures, token_centers

NO_STEERING = {
    "fk_steering": False,
    "physical_guidance_update": False,
    "contact_guidance_update": False,
}
STRUCTURE_ARGS = {
    "recycling_steps": 3,
    "num_sampling_steps": 200,
    "diffusion_samples": 1,
    "max_parallel_samples": None,
    "run_confidence_sequentially": True,
}
# max_parallel_samples=1 for affinity: the CLI's affinity pass uses 1 (src/boltz/main.py:1376)
# and the prototype chunked. With M=5 static that is a 5-iteration python loop, which
# torch.export unrolls: the faithful default, and cheaper than one 5-wide batch.
AFFINITY_ARGS = {
    "recycling_steps": 5,
    "num_sampling_steps": 200,
    "diffusion_samples": 5,
    "max_parallel_samples": 1,
    "run_confidence_sequentially": True,
}

# Construction / loading, for the caller (Boltz2.load_from_checkpoint(..., strict=True,
# map_location="cpu", ema=False, diffusion_process_args=asdict(Boltz2DiffusionParams()),  # step_scale 1.5
# pairformer_args=asdict(PairformerArgsV2()),
# msa_args=asdict(MSAModuleArgs(subsample_msa=False, use_paired_feature=True)), **kw)):
#   structure: boltz2_conf.ckpt, use_kernels=False,
#              steering_args=asdict(BoltzSteeringParams()) with the three steering flags False,
#              predict_args={recycling_steps 3, sampling_steps 200, diffusion_samples 1,
#                            max_parallel_samples None, write_confidence_summary True,
#                            write_full_pae False, write_full_pde False}
#   affinity:  boltz2_aff.ckpt, use_kernels=False, affinity_mw_correction=False,
#              steering_args = same, three flags False,
#              predict_args={recycling_steps 5, sampling_steps 200, diffusion_samples 5,
#                            max_parallel_samples 1, write_confidence_summary False,
#                            write_full_pae False, write_full_pde False}
# subsample_msa=False on both: random MSA subsampling (torch.randperm) is not exportable
# and would give the MSA row dim a data-dependent size.

# What the command line writes to affinity_<id>.json: the two averaged numbers and, because boltz2_aff.ckpt
# is an ensemble of two heads, each head's own (the values the live worker has always reported).
AFFINITY_OUT = (
    "affinity_pred_value",
    "affinity_probability_binary",
    "affinity_pred_value1",
    "affinity_probability_binary1",
    "affinity_pred_value2",
    "affinity_probability_binary2",
)
# What BoltzWriter reads for a prediction: coords, plddt, the confidence summary fields and the
# full pae and pde matrices, which it writes as pae_/pde_<id>_model_<n>.npz when they are there
# (the result page draws pae). pdistogram is not written.
STRUCTURE_OUT = (
    "sample_atom_coords",
    "pair_chains_iptm",
    "plddt",
    "pae",
    "pde",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
    "confidence_score",
)


class Joint(torch.nn.Module):
    """feats -> structure + confidence -> top-ranked sample -> pocket -> affinity.

    Both checkpoints live here, so one torch.export covers the whole run. Every
    output is a tensor; the writers turn them into files outside the graph.
    """

    def __init__(self, structure, affinity, pocket=None):
        super().__init__()
        self.structure, self.affinity = structure, affinity
        self.pocket = pocket or PocketFeatures()
        self.structure_args = {}  # recycling_steps, num_sampling_steps, diffusion_samples
        self.affinity_args = {}  # same, for the affinity checkpoint

    def forward(self, feats):
        protein = self.structure(feats, **self.structure_args)
        # Boltz2.forward has no confidence_score; predict_step adds it, the writer ranks by it.
        # The only place confidence_score is computed (no wrapper in the worker).
        protein["confidence_score"] = confidence_score(
            protein["complex_plddt"], protein["iptm"], protein["ptm"]
        )
        assert (
            protein["sample_atom_coords"].shape[0]
            == protein["confidence_score"].shape[0]
        ), (protein["sample_atom_coords"].shape, protein["confidence_score"].shape)
        # Writer: argsort(confidence_score, descending)[0] is model_0, the structure the CLI
        # hands to the affinity step. NOT the in-model iptm choice: that one is affinity's own.
        best = torch.argmax(protein["confidence_score"])
        coords = protein["sample_atom_coords"].index_select(0, best[None])[
            0
        ]  # (atoms, 3)
        assert coords.dim() == 2 and coords.shape[-1] == 3, coords.shape
        score = self.affinity(
            self.pocket(feats, token_centers(feats, coords)), **self.affinity_args
        )
        return (
            {k: protein[k] for k in STRUCTURE_OUT},
            {k: score[k] for k in AFFINITY_OUT},
        )


def build(structure, affinity, structure_args, affinity_args, pocket=None):
    """The module to export, with the configuration the program is built for.

    Caller's job, before this: model.eval(), requires_grad_(False),
    use_kernels = False on both, steering off, and
    structure.structure_module.step_schedule(steps, step_scale) so the schedule
    is cached outside the trace.
    """
    joint_structure_args = {**STRUCTURE_ARGS, **structure_args}
    joint_affinity_args = {**AFFINITY_ARGS, **affinity_args}
    for model, args in (
        (structure, joint_structure_args),
        (affinity, joint_affinity_args),
    ):
        model.eval().requires_grad_(False)
        model.use_kernels = False
        model.steering_args = {**model.steering_args, **NO_STEERING}
        sm = model.structure_module
        # same steps the trace will ask for: cache hit, no .tolist() inside the trace
        sm.step_schedule(args["num_sampling_steps"], sm.step_scale)
    if not structure.confidence_prediction or structure.affinity_prediction:
        raise ValueError(
            "structure checkpoint (boltz2_conf.ckpt) needs confidence_prediction=True "
            "and affinity_prediction=False; pass them to load_from_checkpoint"
        )
    if not affinity.affinity_prediction or affinity.affinity_mw_correction:
        raise ValueError(
            "affinity checkpoint (boltz2_aff.ckpt) needs affinity_prediction=True "
            "and affinity_mw_correction=False; pass them to load_from_checkpoint"
        )
    if not affinity.affinity_ensemble:
        raise ValueError(
            "affinity checkpoint (boltz2_aff.ckpt) is expected to hold the two-head ensemble "
            "(affinity_ensemble=True in its hyperparameters): Joint returns each head's numbers"
        )
    joint = Joint(structure, affinity, pocket).eval()
    joint.structure_args = joint_structure_args
    joint.affinity_args = joint_affinity_args
    return joint
