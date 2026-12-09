"""Structure prediction, alignment and display for the ESM-2 650M lecture."""
from collections import defaultdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
from typing import Any
from urllib.request import urlretrieve

from lecture_plots import show_structures

import numpy as np
import torch
from dataclasses import dataclass
from Bio.PDB import PDBParser
from Bio.PDB.Polypeptide import is_aa, protein_letters_3to1
from Bio.SVDSuperimposer import SVDSuperimposer
from omegaconf import DictConfig
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.nodes import AnyNode
from torch import nn
from transformers import EsmForMaskedLM
from transformers.models.esm.configuration_esm import TrunkConfig
from transformers.models.esm.modeling_esmfold import EsmFoldingTrunk
from transformers.models.esm.openfold_utils import protein as pdb
from transformers.models.esm.openfold_utils import residue_constants

HEAD_URL = 'https://dl.fbaipublicfiles.com/fair-esm/models/esmfold_structure_module_only_650M.pt'
HEAD_SHA256 = '41a09ccb1a5f9189612cb0f3cfc40c286f6c875b70921d2becf27ced42267e74'
VOCAB = ('<cls>', '<pad>', '<eos>', '<unk>', 'L', 'A', 'G', 'V', 'S', 'E', 'R', 'T', 'I', 'D', 'P', 'K', 'Q', 'N', 'F', 'Y', 'M', 'H', 'W', 'C', 'X', 'B', 'U', 'Z', 'O', '.', '-', '<null_1>', '<mask>')


class StructureHead(nn.Module):
    def __init__(self, path):
        super().__init__()
        path = Path(path)
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(HEAD_URL, path)
        if sha256(path.read_bytes()).hexdigest() != HEAD_SHA256:
            raise ValueError(f'Checkpoint checksum failed for {path}')
        allowed = [Any, dict, ContainerMetadata, Metadata, AnyNode, DictConfig, defaultdict]
        with torch.serialization.safe_globals(allowed):
            data = torch.load(path, map_location='cpu', weights_only=True)
        config = data['cfg']['model']
        assert config.esm_type == 'esm2_650M' and config.use_esm_attn_map
        cfg = TrunkConfig(num_blocks=config.trunk.num_blocks, max_recycles=config.trunk.max_recycles)
        assert cfg.num_blocks == 0 and cfg.max_recycles == 1
        self.trunk = EsmFoldingTrunk(cfg)
        self.esm_s_combine = nn.Parameter(torch.zeros(34))

        def projection(size, output):
            return nn.Sequential(nn.LayerNorm(size), nn.Linear(size, output),
                                 nn.ReLU(), nn.Linear(output, output))

        self.esm_s_mlp = projection(1280, cfg.sequence_state_dim)
        self.esm_z_mlp = projection(33 * 20, cfg.pairwise_state_dim)
        self.embedding = nn.Embedding(23, cfg.sequence_state_dim, padding_idx=0)
        self.load_state_dict({key: data['model'][key] for key in self.state_dict()})
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def predict(self, model, sequence):
        device = next(model.parameters()).device
        tokens = sequence_tokens(sequence, device)
        esm = model.eval().esm
        for block in esm.encoder.layer:
            block.attention.self.rotary_embeddings._seq_len_cached = None
        enc = esm(tokens, output_hidden_states=True, output_attentions=True)
        s = torch.stack(enc.hidden_states, dim=2)[:, 1:-1].float()
        z = torch.stack(enc.attentions, dim=1).permute(0,4,3,1,2).flatten(3,4)[:,1:-1,1:-1].float()
        aa = tokens.new_tensor([[residue_constants.restype_order_with_x[a] for a in sequence]])
        s = self.esm_s_mlp((self.esm_s_combine.softmax(0)[None] @ s).squeeze(2)) + self.embedding(aa)
        pos = torch.arange(aa.size(1), device=aa.device)[None]
        pred = self.trunk(s, self.esm_z_mlp(z), aa, pos, torch.ones_like(aa), None)['positions'][-1, 0]
        return pred.cpu().numpy()


def aligned_pdb(positions, sequence, target_ca):
    aligner = SVDSuperimposer()
    aligner.set(target_ca, positions[:, 1].astype(np.float64))
    aligner.run()
    rotation, translation = aligner.get_rotran()
    return positions_to_pdb(positions @ rotation + translation, sequence), aligner.get_rms()


def positions_to_pdb(positions, sequence):
    xyz = np.zeros((len(sequence), 37, 3))
    mask = np.zeros((len(sequence), 37))
    for i, residue in enumerate(sequence):
        name = residue_constants.restype_1to3[residue]
        for j, atom in enumerate(residue_constants.restype_name_to_atom14_names[name]):
            if atom:
                slot = residue_constants.atom_order[atom]
                xyz[i, slot] = positions[i, j]
                mask[i, slot] = 1
    aa = np.array([residue_constants.restype_order[r] for r in sequence])
    structure = pdb.Protein(xyz, aa, mask, np.arange(1, len(sequence) + 1),
                            np.zeros_like(mask), chain_index=np.zeros(len(sequence), dtype=int))
    return pdb.to_pdb(structure)


def sequence_tokens(sequence, device):
    return torch.tensor([[VOCAB.index(r) for r in ('<cls>', *sequence, '<eos>')]], device=device)


@dataclass
class Reference:
    sequence: str
    ca: np.ndarray | None = None
    pdb: str | None = None
    name: str = 'experimental twitchin (1WIT)'


def load_twitchin():
    path = Path('assets/pdb/1WIT.pdb')
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve('https://files.rcsb.org/download/1WIT.pdb', path)
    text = path.read_text()
    chain = PDBParser(QUIET=True).get_structure('1WIT', StringIO(text))[0]['A']
    residues = [r for r in chain if is_aa(r, standard=True)]
    sequence = ''.join(protein_letters_3to1[r.resname] for r in residues)
    ca = np.array([r['CA'].coord for r in residues], dtype=np.float64)
    return Reference(sequence, ca, text)


def normalize_sequence(sequence):
    sequence = ''.join(sequence.split()).upper()
    if not sequence or any(aa not in residue_constants.restypes for aa in sequence):
        raise ValueError('Expected a nonempty sequence of standard amino acid letters.')
    return sequence


def load_target(sequence):
    """Resolve the target for older notebook copies that call this entry point."""
    sequence = normalize_sequence(sequence)
    twitchin = load_twitchin()
    if sequence == twitchin.sequence:
        return twitchin
    return Reference(sequence, name='pretrained prediction')


def load_pretrained_model(device):
    assets = Path('assets/colab650m')
    model_id = str(assets) if (assets / 'model.safetensors').is_file() else 'facebook/esm2_t33_650M_UR50D'
    return EsmForMaskedLM.from_pretrained(
        model_id, revision='08e4846e537177426273712802403f7ba8261b6c', low_cpu_mem_usage=True
    ).to(device)


def predict_positions(model, sequence):
    path = Path('assets/colab650m/esmfold_structure_module_only_650M.pt')
    head = StructureHead(path).to(next(model.parameters()).device)
    return head.predict(model, sequence)


def predict_and_score(model, reference):
    """Align the prediction to the target’s reference coordinates."""
    positions = predict_positions(model, reference.sequence)
    if reference.ca is None:
        reference.ca = positions[:, 1].astype(np.float64)
        reference.pdb, rmsd = aligned_pdb(positions, reference.sequence, reference.ca)
        return reference.pdb, rmsd
    return aligned_pdb(positions, reference.sequence, reference.ca)


@torch.inference_mode()
def fold_sequence(sequence, device, *, model=None):
    sequence = normalize_sequence(sequence)
    if model is None:
        model = load_pretrained_model(device)
    return positions_to_pdb(predict_positions(model, sequence), sequence)
