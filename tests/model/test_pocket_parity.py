"""Parity of PocketFeatures.crop_mask against AffinityCropper, plus static export.

Not a real Tokenized/featurizer fixture: AffinityCropper only reads
data.tokens/bonds, so a stand-in dataclass with the TokenV2 structured array is
used. The features are compared against an independent numpy gather of the
CLI's kept tokens/atoms, not against Boltz2Featurizer (which needs a real
Structure/MSA).
"""

import signal
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from boltz.data import const
from boltz.data.crop.affinity import AffinityCropper
from boltz.data.types import TokenV2
from boltz.model.modules.pocket_features import (
    ATOM_KEYS,
    MSA_KEYS,
    PAIR_KEYS,
    TOKEN_KEYS,
    PocketFeatures,
    crop_mask,
    token_centers,
)

N, M, R, NT, NA = 40, 120, 5, 24, 60
LIMITS = [
    {"mt": 256, "ma": 2048, "mp": 200},
    {"mt": 14, "ma": 2048, "mp": 200},
    {"mt": 256, "ma": 30, "mp": 200},
    {"mt": 256, "ma": 2048, "mp": 9},
]


def _alarm(*_: object) -> None:
    raise TimeoutError


@pytest.fixture(autouse=True)
def _cropper_watchdog():
    """Fail instead of hanging if AffinityCropper ever loops forever."""
    old = signal.signal(signal.SIGALRM, _alarm)
    yield
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


@dataclass(frozen=True)
class Fake:
    tokens: np.ndarray
    bonds: np.ndarray


def build(seed, gaps=False):
    g = np.random.default_rng(seed)
    # chain 0: 22 protein (res gaps if asked), chain 1: 9 protein,
    # ligand chain 2: 3 tokens, then 6 pad
    asym = [0] * 22 + [1] * 9 + [2] * 3 + [0] * 6
    res = (
        list(np.cumsum(g.integers(1, 40, 22)) if gaps else range(22))
        + list(range(9))
        + [0] * 3
        + [0] * 6
    )
    npad = 6
    n_real = N - npad
    atoms_per = g.integers(1, 4, n_real)
    atom_tok = np.repeat(np.arange(n_real), atoms_per)
    n_atoms = len(atom_tok)
    assert n_atoms <= M
    tok = np.zeros(N, dtype=TokenV2)
    tok = tok[:n_real].copy()
    tok["token_idx"] = np.arange(n_real)
    tok["asym_id"] = asym[:n_real]
    tok["res_idx"] = res[:n_real]
    tok["atom_num"] = atoms_per
    tok["mol_type"] = [0] * 31 + [const.chain_type_ids["NONPOLYMER"]] * 3
    tok["center_coords"] = g.normal(size=(n_real, 3)).astype("f4") * 8
    tok["resolved_mask"] = True
    tok["resolved_mask"][g.integers(3, 20)] = False  # one unresolved token
    tok["affinity_mask"] = [False] * 31 + [True] * 3
    pad = np.zeros(N)
    pad[:n_real] = 1
    res_t = torch.tensor(res + [0] * 0)[:N]
    f = {}
    long = torch.long
    atom_to_token = torch.zeros(1, M, N)
    atom_to_token[0, torch.arange(n_atoms), torch.tensor(atom_tok)] = 1
    center_atom = torch.zeros(1, N, M)
    first_atom = np.concatenate([[0], np.cumsum(atoms_per)[:-1]])
    for i in range(n_real):
        center_atom[0, i, first_atom[i]] = 1
    coords = torch.zeros(M, 3)
    coords[:n_atoms] = torch.tensor(tok["center_coords"])[torch.tensor(atom_tok)]
    f["token_pad_mask"] = torch.tensor(pad, dtype=torch.float)[None]
    f["token_resolved_mask"] = torch.tensor(
        np.r_[tok["resolved_mask"], np.zeros(npad, bool)]
    )[None]
    f["asym_id"] = torch.tensor(asym, dtype=long)[None]
    f["residue_index"] = res_t[None].to(long)
    f["affinity_token_mask"] = torch.tensor([0.0] * 31 + [1.0] * 3 + [0.0] * 6)[None]
    f["mol_type"] = torch.tensor(list(tok["mol_type"]) + [0] * npad, dtype=long)[None]
    for k in TOKEN_KEYS:
        if k not in f:
            f[k] = (
                torch.randint(1, 9, (1, N)).to(long)
                if k in ("entity_id", "sym_id", "res_type", "cyclic_period")
                else torch.rand(1, N, 33)
                if k == "profile"
                else torch.rand(1, N)
            )
    f["res_type"] = torch.randint(0, 33, (1, N))
    f["res_type"] = torch.nn.functional.one_hot(f["res_type"], 33).float()
    f["contact_conditioning"] = torch.rand(1, N, N, 5)
    f["contact_threshold"] = torch.rand(1, N, N)
    f["token_bonds"] = torch.rand(1, N, N, 1)
    f["type_bonds"] = torch.randint(0, 5, (1, N, N))
    f["msa"] = torch.randint(0, 33, (1, R, N))
    f["msa_mask"] = torch.ones(1, R, N)
    f["msa_paired"] = torch.rand(1, R, N)
    f["deletion_value"] = torch.rand(1, R, N)
    f["has_deletion"] = torch.rand(1, R, N)
    pm = torch.zeros(1, M)
    pm[0, :n_atoms] = 1
    f["atom_pad_mask"] = pm
    f["ref_atom_name_chars"] = torch.rand(1, M, 4, 64)
    f["ref_charge"] = torch.rand(1, M)
    f["ref_element"] = torch.rand(1, M, 128)
    f["ref_pos"] = torch.rand(1, M, 3) + 1  # nonzero
    f["atom_to_token"] = atom_to_token
    f["token_to_center_atom"] = center_atom
    f["token_to_rep_atom"] = center_atom.clone()
    f["ref_space_uid"] = (
        torch.tensor(atom_tok + 1)[None].repeat(1, 1).to(long).new_zeros(1, M)
    )
    f["ref_space_uid"][0, :n_atoms] = torch.tensor(atom_tok // 2 + 1)
    f["frames_idx"] = torch.randint(0, n_atoms, (1, 1, N, 3))
    f["token_index"] = torch.arange(N)[None]  # structure-stage values (must not leak)
    return (
        f,
        coords,
        Fake(tok, np.zeros(0, dtype=[("token_1", "i4"), ("token_2", "i4")])),
        atom_tok,
    )


def compare(seed, gaps, **lim):
    f, coords, fake, atom_tok = build(seed, gaps)
    cen = token_centers(f, coords)
    keep = crop_mask(f, cen, lim["mt"], lim["ma"], lim["mp"], 10)
    signal.setitimer(signal.ITIMER_REAL, 5)
    cli = AffinityCropper(10, lim["mp"]).crop(fake, lim["mt"], lim["ma"])
    signal.setitimer(signal.ITIMER_REAL, 0)
    want = set(cli.tokens["token_idx"].tolist())
    got = set(torch.nonzero(keep).flatten().tolist())
    atoms_got = sorted(torch.nonzero(PocketFeatures.atoms(keep, f)).flatten().tolist())
    atoms_want = sorted(np.nonzero(np.isin(atom_tok, sorted(want)))[0].tolist())
    return got, want, atoms_got, atoms_want


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize(
    "lim", LIMITS, ids=lambda lim: f"mt{lim['mt']}-ma{lim['ma']}-mp{lim['mp']}"
)
def test_crop_parity_with_cli(seed, gaps, lim):
    """Tokens and atoms kept equal the patched AffinityCropper's; none skipped."""
    got, want, atoms_got, atoms_want = compare(seed, gaps, **lim)
    assert got == want
    assert atoms_got == atoms_want


def _features():
    f, coords, fake, atom_tok = build(0)
    mod = PocketFeatures(NT, NA, 200, 10)
    return mod, f, coords, fake, atom_tok


def test_features_match_gather():
    mod, f, coords, fake, atom_tok = _features()
    out = mod(f, token_centers(f, coords))
    cli = AffinityCropper(10, 200).crop(fake, NT, NA)
    idx = np.array(sorted(cli.tokens["token_idx"]))
    aidx = np.nonzero(np.isin(atom_tok, idx))[0]
    tidx, tail = torch.tensor(idx), len(idx)
    for k in TOKEN_KEYS:
        if k == "token_pad_mask":
            continue
        assert torch.equal(out[k][0, :tail], f[k][0, tidx])
        assert not out[k][0, tail:].any()
    for k in ATOM_KEYS:
        assert torch.equal(out[k][0, : len(aidx)], f[k][0, torch.tensor(aidx)])
        assert not out[k][0, len(aidx) :].any()
    pad = (torch.arange(NT) < tail).float()
    assert torch.equal(out["token_pad_mask"][0], pad)
    assert not out["msa"][0][:, tail:].ne(const.token_ids["-"]).any()
    assert not out["token_index"][0, tail:].any()
    assert not out["frames_idx"][0, 0, tail:].any()
    for k in PAIR_KEYS:
        assert torch.equal(out[k][0][:tail, :tail], f[k][0][tidx][:, tidx])
    for k in MSA_KEYS:
        assert torch.equal(out[k][0][:, :tail], f[k][0][:, tidx])


class Wrap(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, feats, coords):
        return self.inner(feats, token_centers(feats, coords))


def test_strict_export_is_exact():
    mod, f, coords, _, _ = _features()
    w = Wrap(mod).eval()
    ep = torch.export.export(w, (f, coords), strict=True)  # static shapes only
    a, b = w(f, coords), ep.module()(f, coords)
    assert max((a[k].float() - b[k].float()).abs().max().item() for k in a) == 0


def test_missing_resolved_key_raises():
    """A feats dict without token_resolved_mask raises, with no pad-mask fallback."""
    f, coords, _, _ = build(0)
    del f["token_resolved_mask"]
    with pytest.raises(ValueError, match="token_resolved_mask"):
        crop_mask(f, token_centers(f, coords), 256, 2048, 200, 10)


def test_gapped_chain_matches_patched_cli():
    """Gapped residue numbering: crop_mask equals the patched AffinityCropper."""
    f, coords, fake, _ = build(0, gaps=True)
    ligand = torch.zeros(N, dtype=torch.bool)
    ligand[31:34] = True
    cen = token_centers(f, coords)
    res = f["residue_index"][0]
    # one protein chain, residues >=1000 apart: every +-10 window holds only
    # the query token
    f["asym_id"][0, :31] = 0
    res[:31] = torch.arange(31) ** 2 * 1000
    f["token_resolved_mask"][0, :34] = True
    fake.tokens["asym_id"][:31] = 0
    fake.tokens["res_idx"][:31] = res[:31].numpy()
    fake.tokens["resolved_mask"] = True
    keep = crop_mask(f, cen, 4, 2048, 200, 10)  # ligand (3) + one query token
    signal.setitimer(signal.ITIMER_REAL, 5)
    cli = AffinityCropper(10, 200).crop(fake, 4, 2048)
    signal.setitimer(signal.ITIMER_REAL, 0)
    want = set(cli.tokens["token_idx"].tolist())
    got = set(torch.nonzero(keep).flatten().tolist())
    assert got == want, (sorted(got), sorted(want))
    assert len(got & set(range(31))) == 1  # sparse chain: just the query token, not 10
