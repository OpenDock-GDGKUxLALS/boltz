import multiprocessing as mp

import numpy as np

from boltz.data import const
from boltz.data.crop.affinity import AffinityCropper
from boltz.data.types import TokenBond, Tokenized, TokenV2


def _make_data() -> Tokenized:
    # Protein chain of 30 tokens with a res_idx gap (every 5th residue,
    # spacing 5) so the +-10 window holds fewer than neighborhood_size
    # tokens, plus one ligand token.
    n = 30
    tokens = np.zeros(n + 1, dtype=TokenV2)
    tokens["token_idx"] = np.arange(n + 1)
    tokens["res_idx"][:n] = np.arange(n) * 5
    tokens["atom_num"] = 1
    tokens["asym_id"][:n] = 0
    tokens["asym_id"][n] = 1
    tokens["mol_type"][:n] = const.chain_type_ids["PROTEIN"]
    tokens["mol_type"][n] = const.chain_type_ids["NONPOLYMER"]
    tokens["center_coords"][:n, 0] = np.arange(n, dtype=np.float32)
    tokens["center_coords"][n] = [0.0, 1.0, 0.0]
    tokens["resolved_mask"] = True
    tokens["affinity_mask"] = False
    tokens["affinity_mask"][n] = True
    return Tokenized(
        tokens=tokens,
        bonds=np.zeros(0, dtype=TokenBond),
        structure=None,
        msa={},
    )


def _run(queue: mp.Queue) -> None:
    out = AffinityCropper(neighborhood_size=10).crop(_make_data(), max_tokens=50)
    queue.put(len(out.tokens))


def test_affinity_crop_gapped_residues_terminates() -> None:
    """Gapped res_idx must not make the crop loop spin forever."""
    queue = mp.get_context("spawn").Queue()
    proc = mp.get_context("spawn").Process(target=_run, args=(queue,))
    proc.start()
    proc.join(30)
    if proc.is_alive():
        proc.kill()
        proc.join()
        msg = "AffinityCropper.crop hung on gapped residues"
        raise AssertionError(msg)
    assert queue.get(timeout=5) > 0
