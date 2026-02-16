import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from foldvision import FoldVisionEncoder


def masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    last_hidden_state: (B, L, H)
    attention_mask:    (B, L) with 1 for tokens, 0 for padding
    returns:           (B, H) mean over non-pad tokens
    """
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B, L, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                  # (B, H)
    denom = mask.sum(dim=1).clamp(min=1e-6)                         # (B, 1)
    return summed / denom


class ProtSmilesContrastiveModel(nn.Module):
    """
    Protein (FoldVision) + SMILES (MoLFormer) model.
    - Both encoders are trainable.
    - SMILES embedding = masked mean pooling of last hidden layer.
    - Both embeddings mapped into shared proj_dim space via 2-layer MLPs + ReLU.
    - Output is cosine similarity; for regression an affine mapping is applied.

    Notes:
    - For binary tasks (targets 0/1), we map cosine from [-1,1] to [0,1] via (cos+1)/2.
      This avoids negative 'predictions' without killing gradients (unlike ReLU clamping).
    """

    def __init__(
        self,
        encoder_id: str = "AlexanderKroll/foldvision-encoder",
        molformer_id: str = "ibm-research/MoLFormer-XL-both-10pct",
        proj_dim: int = 128,
        prot_hidden: int = 1024,
        smi_hidden: int = 768,
        regression: bool = False,
        init_scale: float = 1.0,
        init_bias: float = 0.0,
        revision: str = None,
    ):
        super().__init__()

        # Protein encoder (trainable)
        self.prot_encoder = FoldVisionEncoder.from_pretrained(encoder_id)

        # Small molecule encoder (trainable)
        # MoLFormer uses custom code, hence trust_remote_code=True.
        model_kwargs = dict(trust_remote_code=True, deterministic_eval=True)
        tok_kwargs = dict(trust_remote_code=True)
        if revision is not None:
            model_kwargs["revision"] = revision
            tok_kwargs["revision"] = revision

        self.molformer = AutoModel.from_pretrained(molformer_id, **model_kwargs)
        self.tokenizer = AutoTokenizer.from_pretrained(molformer_id, **tok_kwargs)

        # Projection heads (your design)
        self.prot_refine_layer_1 = nn.Linear(prot_hidden, prot_hidden)
        self.prot_refine_layer_2 = nn.Linear(prot_hidden, proj_dim)

        self.smiles_refine_layer_1 = nn.Linear(smi_hidden, smi_hidden)
        self.smiles_refine_layer_2 = nn.Linear(smi_hidden, proj_dim)

        self.regression = bool(regression)
        if self.regression:
            # Learnable affine transform to match label scale/distribution
            self.sim_scale = nn.Parameter(torch.tensor(float(init_scale)))
            self.sim_bias = nn.Parameter(torch.tensor(float(init_bias)))

    def encode_protein(self, X: torch.Tensor) -> torch.Tensor:
        z = self.prot_encoder(X)  # (B, 1024)
        z = F.relu(self.prot_refine_layer_1(z))
        z = F.relu(self.prot_refine_layer_2(z))  # (B, proj_dim)
        return z

    def encode_smiles(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Force MolFormer forward + pooling to float32 for AMP stability.
        Then project with your layers (will run in outer autocast unless we cast).
        """

        # IMPORTANT: disable autocast inside this block => fp32 math
        # Works even if outer training uses AMP.
        with torch.amp.autocast(device_type="cuda", enabled=False):
            out = self.molformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            h = out.last_hidden_state.float()  # (B, L, 768) fp32
            pooled = masked_mean_pool(h, attention_mask)  # fp32

        # Optional but recommended: keep dtype consistent with rest of model
        # (protein branch may be fp16 under AMP)
        pooled = pooled.to(self.smiles_refine_layer_1.weight.dtype)

        z = F.relu(self.smiles_refine_layer_1(pooled))
        z = F.relu(self.smiles_refine_layer_2(z))
        return z


    def forward(self, X: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        zp = self.encode_protein(X)
        zs = self.encode_smiles(input_ids, attention_mask)
        return zp, zs

    def predict_from_cosine(self, cosine_sim: torch.Tensor) -> torch.Tensor:
        """
        For regression: map cosine -> label space with learned affine transform.
        """
        if self.regression:
            return self.sim_scale * cosine_sim + self.sim_bias
        return cosine_sim
