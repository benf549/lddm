"""Feynman-Kac (particle) steering for the LDDM dock sampler.

Fixes the coupled flip/chirality-inversion failure mode (phi(flip,inversion)=+1.0 on EPIC/exatecan;
raw inversion ~78%) by resampling the N-particle batch toward correct stereochemistry mid-trajectory.

Mechanism (mirrors the FLOWR.root reflection-odd chirality fix, memory flowr-chirality-inversion-port):
  * potential per particle = sum over stereocenters of tanh(signed_chiral_volume * target_sign / v_scale).
    The signed volume is reflection-ODD (flips sign under mirror/inversion) while target_sign is fixed,
    so an inverted particle gets a LOW potential and a correct one a HIGH potential.
  * at steering steps, resample the particle states x/h/e (and the accumulated uncertainty) with
    replacement proportional to softmax(lambda * potential): inverted particles are replaced by copies
    of correct-chirality particles, which then continue to diverge under fresh ICFM noise.

Only valid in DOCK mode where all N particles are copies of ONE ligand (blocked batch: particle p owns
the contiguous atom block [p*A:(p+1)*A]); the sampler asserts this before steering.
"""
import torch


def extract_stereo_targets(mol):
    """From an RDKit mol WITH a 3D conformer (the reference/native pose), return the arrays the steerer
    needs, in the LDDM featurizer's HEAVY-ATOM tensor order:
        centers      LongTensor [C]      stereocenter atom indices
        neighbors    LongTensor [C, 3]   three neighbor atom indices per center (graph order)
        target_signs FloatTensor [C]     sign (+/-1) of the native signed chiral volume
    Mirrors prepare_ligand's transform (SanitizeMol -> RemoveAllHs) so indices match the tensor:
    the featurizer drops H (heavy-atom model), reindexing heavy atoms to 0..A-1.
    Returns (None, None, None) if the mol has no assigned stereocenters."""
    from rdkit import Chem
    m = Chem.Mol(mol)
    Chem.SanitizeMol(m)
    m = Chem.RemoveAllHs(m)          # match the featurizer's heavy-atom indexing (0..A-1)
    Chem.AssignStereochemistryFrom3D(m)
    centers_rs = Chem.FindMolChiralCenters(m, includeUnassigned=False, useLegacyImplementation=False)
    if not centers_rs:
        return None, None, None
    conf = m.GetConformer()
    coords = torch.tensor(conf.GetPositions(), dtype=torch.float32)  # [A,3] mol order
    centers, neighbors = [], []
    for cidx, _rs in centers_rs:
        nbrs = [a.GetIdx() for a in m.GetAtomWithIdx(cidx).GetNeighbors()]
        if len(nbrs) < 3:
            continue  # need >=3 substituents to define a volume
        centers.append(cidx)
        neighbors.append(nbrs[:3])
    if not centers:
        return None, None, None
    centers = torch.tensor(centers, dtype=torch.long)
    neighbors = torch.tensor(neighbors, dtype=torch.long)
    signs = torch.sign(signed_chiral_volumes(coords.unsqueeze(0), centers, neighbors))[0]  # [C]
    signs[signs == 0] = 1.0
    return centers, neighbors, signs


def signed_chiral_volumes(xN, centers, neighbors):
    """xN [N,A,3], centers [C], neighbors [C,3] -> signed volumes [N,C].
    V = (n0-c) . ((n1-c) x (n2-c)); sign encodes handedness (reflection-odd)."""
    c = xN[:, centers, :]            # [N,C,3]
    n0 = xN[:, neighbors[:, 0], :]
    n1 = xN[:, neighbors[:, 1], :]
    n2 = xN[:, neighbors[:, 2], :]
    return (((n0 - c) * torch.cross(n1 - c, n2 - c, dim=-1)).sum(-1))  # [N,C]


def chirality_potential(xN, centers, neighbors, target_signs, v_scale=1.0):
    """Per-particle reflection-odd potential [N]: higher = more stereocenters match the native handedness."""
    vol = signed_chiral_volumes(xN, centers, neighbors)              # [N,C]
    return torch.tanh(vol * target_signs.view(1, -1) / v_scale).sum(-1)


def fk_resample(ligand, uncertainty, phi, lam, N, A, E):
    """Resample particle states in place proportional to softmax(lam*phi). Blocked batch assumed.
    Returns the chosen particle indices [N] (idx[j] = which old particle now occupies slot j)."""
    w = torch.softmax(lam * (phi - phi.max()), dim=0)               # [N], numerically safe
    idx = torch.multinomial(w, N, replacement=True)                 # [N]

    def reidx(t, per):
        tail = t.shape[1:]
        return t.view(N, per, *tail)[idx].reshape(N * per, *tail).contiguous()

    ligand['x'] = reidx(ligand['x'], A)
    ligand['h'] = reidx(ligand['h'], A)
    ligand['e'] = reidx(ligand['e'], E)
    if uncertainty is not None:
        uncertainty['sigma_x_squared'] = reidx(uncertainty['sigma_x_squared'], A)
        uncertainty['entropy_h'] = reidx(uncertainty['entropy_h'], A)
    return idx
