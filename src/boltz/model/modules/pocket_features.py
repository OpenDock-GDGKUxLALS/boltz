"""The affinity model's input, built from the structure stage on the device.

Replaces the CLI hand-off (pre_affinity_*.npz -> AffinityCropper (numpy) ->
Boltz2Featurizer(compute_affinity=True)). Pure tensor ops, static shapes,
torch.export(strict=True) clean. Batch size 1, like the CLI's affinity step.

The crop mirrors the CLI including its +-neighborhood clip, so a sparse chain yields fewer tokens than the neighborhood size.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812

from boltz.data import const

TOKEN_KEYS = (
    "affinity_token_mask",
    "asym_id",
    "cyclic_period",
    "deletion_mean",
    "entity_id",
    "modified",
    "mol_type",
    "profile",
    "res_type",
    "residue_index",
    "sym_id",
    "token_pad_mask",
)
PAIR_KEYS = ("contact_conditioning", "contact_threshold", "token_bonds", "type_bonds")
MSA_KEYS = ("msa", "msa_mask", "msa_paired", "deletion_value", "has_deletion")
ATOM_KEYS = (
    "atom_pad_mask",
    "ref_atom_name_chars",
    "ref_charge",
    "ref_element",
    "ref_pos",
)
# Also built: token_index, method_feature, ref_space_uid, atom_to_token,
# token_to_rep_atom, frames_idx, profile_affinity, deletion_mean_affinity.


def token_centers(feats, atom_coords):
    """(N, 3) center atom of each token, from (M, 3) atom coordinates."""
    center_atom = feats["token_to_center_atom"][0].argmax(-1)
    return atom_coords.index_select(0, center_atom)


def crop_mask(
    feats, centers, max_tokens=256, max_atoms=2048, max_protein=200, neighborhood=10
):
    """(N,) bool: the tokens AffinityCropper.crop keeps.

    Two masks, kept apart because the CLI uses them differently:
      pad      = token_pad_mask. Tokens that exist (CLI: `data.tokens`). A token's
                 chain, chain length, residue window, atom count and the running
                 totals all range over these, resolved or not (affinity.py:100-123,
                 where chain_tokens/new_tokens come from the unfiltered token_data).
      walk     = pad & resolved_mask. Tokens the CLI iterates over and measures the
                 ligand distance from (affinity.py:63-86: `valid_tokens`).
    The resolved mask is the featurizer's `token_resolved_mask` (featurizerv2.py:1100), (1, N).
    It is required: a missing key raises ValueError, there is no fallback.

    The CLI walks `walk` tokens by distance to the ligand and adds each one's neighborhood
    (the whole chain if it has at most `neighborhood` tokens, else the residue window
    |res - res_i| <= k_i with k_i the smallest k covering `neighborhood` tokens) and stops
    before the step that would exceed max_tokens, max_atoms or max_protein non-ligand
    tokens. Here every neighborhood is computed at once and the first over-limit step cut.
    k_i is the `neighborhood`-th smallest residue distance in the chain, capped at
    `neighborhood` (the CLI clips its candidate set to res_i +- neighborhood), so a token whose
    window holds fewer than `neighborhood` tokens keeps just those.
    """
    pad = feats["token_pad_mask"][0].bool()
    if "token_resolved_mask" not in feats:
        raise ValueError(
            "crop_mask: feats has no 'token_resolved_mask' (featurizerv2.py:1100); "
            "refusing to fall back to the pad mask"
        )
    resolved = feats["token_resolved_mask"][0].bool()
    # affinity.py:63-86: distances/order/lig come from valid_tokens (= `walk`).
    # affinity.py:100-149: chain_tokens/new_tokens/atom_num/protein count use unfiltered token_data (= `pad`).
    walk = pad & resolved
    asym = feats["asym_id"][0]
    res = feats["residue_index"][0]
    n = pad.shape[0]
    big = torch.iinfo(torch.long).max
    dev = pad.device

    lig = walk & feats["affinity_token_mask"][0].bool()
    d = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1) ** 0.5
    dist = torch.where(lig[None, :], d, torch.inf).min(dim=-1).values
    order = torch.argsort(torch.where(walk, dist, torch.inf), stable=True)
    rank = torch.empty_like(order).scatter_(0, order, torch.arange(n, device=dev))

    same_chain = (asym[:, None] == asym[None, :]) & pad[
        None, :
    ]  # all tokens of the asm
    chain_len = same_chain.sum(-1)
    dres = (res[None, :] - res[:, None]).abs()
    kth = min(neighborhood, n) - 1
    k_star = (
        torch.where(same_chain, dres, big)
        .sort(dim=-1)
        .values[:, kth]
        .clamp(max=neighborhood)
    )
    nb = same_chain & ((chain_len[:, None] <= neighborhood) | (dres <= k_star[:, None]))

    first = torch.where(nb & walk[:, None], rank[:, None], big).min(dim=0).values
    steps = torch.arange(n, device=dev)
    covered = first[None, :] <= steps[:, None]  # (step, token)
    atom_num = (
        (feats["atom_to_token"][0] * feats["atom_pad_mask"][0][:, None]).sum(0).long()
    )
    ligand_ids = pad & (feats["mol_type"][0] == const.chain_type_ids["NONPOLYMER"])
    n_tokens = covered.sum(-1)
    n_atoms = (covered * atom_num[None, :]).sum(-1)
    n_protein = (covered & ~ligand_ids[None, :]).sum(-1)
    n_walk = walk.sum()
    over = (steps < n_walk) & (
        (n_tokens > max_tokens) | (n_atoms > max_atoms) | (n_protein > max_protein)
    )
    stop = torch.where(over.any(), over.int().argmax(), n_walk)
    return (first < stop) & pad


def _take(mask, size):
    """First `size` positions of a bool mask in order (padded with 0), and which are real."""
    idx = torch.argsort((~mask).to(torch.int8), stable=True)[:size]
    idx = _pad(idx, 0, size, 0)
    valid = torch.arange(size, device=mask.device) < mask.sum()
    return idx, valid


def gather(x, dim, idx, valid):
    """x.index_select(dim, idx), with invalid slots read from an appended zero slot.

    Padding is structural: an invalid index never touches a real row, so a key that
    forgets to mask cannot leak row 0.
    """
    size = x.shape[dim]
    ext = torch.cat([x, torch.zeros_like(x.narrow(dim, 0, 1))], dim)
    return ext.index_select(dim, torch.where(valid, idx, size))


def _pad(x, dim, size, value=0):
    """Pad x along dim to size with value."""
    extra = size - x.shape[dim]
    if extra <= 0:
        return x
    return F.pad(x, [0, 0] * (x.dim() - dim - 1) + [0, extra], value=value)


class PocketFeatures(torch.nn.Module):
    """The affinity model's 34 features for the ligand's pocket, at a fixed size."""

    def __init__(
        self, max_tokens=256, max_atoms=2048, max_protein=200, neighborhood=10
    ):
        super().__init__()
        self.max_tokens, self.max_atoms = max_tokens, max_atoms
        self.max_protein, self.neighborhood = max_protein, neighborhood

    def forward(self, feats, centers):
        keep = crop_mask(
            feats,
            centers,
            self.max_tokens,
            self.max_atoms,
            self.max_protein,
            self.neighborhood,
        )
        tokens, token_valid = _take(keep, self.max_tokens)
        atoms, atom_valid = _take(self.atoms(keep, feats), self.max_atoms)
        return self.features(feats, tokens, token_valid, atoms, atom_valid)

    @staticmethod
    def atoms(keep, feats):
        """(M,) bool: atoms of the kept tokens that are themselves real."""
        atom_token = feats["atom_to_token"][0].argmax(-1)
        return keep[atom_token] & feats["atom_pad_mask"][0].bool()

    def features(self, feats, tokens, token_valid, atoms, atom_valid):
        """Gather the features (padding from a zero slot), renumber per-token indices."""
        t, tv, a, av = tokens, token_valid, atoms, atom_valid
        nt, na = self.max_tokens, self.max_atoms
        m = feats["atom_pad_mask"].shape[1]

        def tok(x, dim):
            return gather(x, dim, t, tv)

        def atm(x, dim):
            return gather(x, dim, a, av)

        out = {}
        for k in TOKEN_KEYS:
            out[k] = tok(feats[k], 1)
        for k in PAIR_KEYS:
            out[k] = tok(tok(feats[k], 1), 2)
        for k in MSA_KEYS:
            out[k] = tok(feats[k], 2)
        out["msa"] = torch.where(tv[None, None, :], out["msa"], const.token_ids["-"])
        for k in ATOM_KEYS:
            out[k] = atm(feats[k], 1)
        out["atom_to_token"] = tok(atm(feats["atom_to_token"], 1), 2)
        out["token_to_rep_atom"] = atm(tok(feats["token_to_rep_atom"], 1), 2)

        # Derived keys: built from tv/av directly, so they are zero in padding.
        out["token_index"] = torch.where(tv, torch.arange(nt, device=t.device), 0)[None]
        out["method_feature"] = torch.where(tv, const.method_types_ids["other"], 0).to(
            out["mol_type"].dtype
        )[None]
        uid = atm(feats["ref_space_uid"], 1)[0]
        new_res = torch.cat([torch.zeros_like(uid[:1]), (uid[1:] != uid[:-1]).long()])
        out["ref_space_uid"] = torch.where(av, new_res.cumsum(0), 0)[None]

        # old -> new atom table; padding slots are routed to a sink slot at index m.
        sink = torch.where(av, a, m)
        old_to_new = torch.zeros(m + 1, dtype=torch.long, device=t.device).scatter(
            0, sink, torch.arange(na, device=t.device)
        )[:m]
        frames = old_to_new[tok(feats["frames_idx"], 2)[0, 0]]
        out["frames_idx"] = torch.where(tv[:, None], frames, 0)[None, None]

        out["profile_affinity"] = tok(
            F.one_hot(feats["msa"][:, 0], const.num_tokens).float(), 1
        )
        out["deletion_mean_affinity"] = tok(feats["deletion_value"][:, 0], 1)
        return out
