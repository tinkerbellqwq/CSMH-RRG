import torch
from torch import nn


class HybridClinicalFusion(nn.Module):
    """Fuse clinical context through local cross-attention and global FiLM."""

    def __init__(
        self,
        clinical_dim: int = 768,
        visual_dim: int = 2048,
        num_heads: int = 8,
        dropout: float = 0.1,
        proj_hidden_dim: int = 1024,
        add_global_token: bool = True,
    ):
        super().__init__()
        self.add_global_token = add_global_token

        # Local branch: use image patches as queries and clinical context as key/value.
        self.clinical_proj_kv = nn.Linear(clinical_dim, visual_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=visual_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(visual_dim)
        self.attn_dropout = nn.Dropout(dropout)

        # Global branch: generate feature-wise FiLM parameters from clinical context.
        self.film_generator = nn.Sequential(
            nn.Linear(clinical_dim, proj_hidden_dim),
            nn.ReLU(),
            nn.Linear(proj_hidden_dim, 2 * visual_dim),
        )
        self.film_norm = nn.LayerNorm(visual_dim)

        # Merge both branches and gate the fused residual.
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * visual_dim, visual_dim),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Linear(2 * visual_dim, visual_dim)
        self.final_norm = nn.LayerNorm(visual_dim)

    def forward(self, image_embeds, image_atts, clinical_feature):
        residual = image_embeds
        batch_size = image_embeds.size(0)

        clinical_kv = self.clinical_proj_kv(clinical_feature).unsqueeze(1)
        attn_output, _ = self.cross_attn(
            query=image_embeds,
            key=clinical_kv,
            value=clinical_kv,
        )
        feat_attn = self.attn_norm(
            image_embeds + self.attn_dropout(attn_output)
        )

        gamma, beta = self.film_generator(clinical_feature).chunk(2, dim=-1)
        feat_film = (
            gamma.unsqueeze(1) * self.film_norm(image_embeds)
            + beta.unsqueeze(1)
        )

        combined_feat = torch.cat([feat_attn, feat_film], dim=-1)
        fused_feat = self.fusion_proj(combined_feat)
        gate = self.fusion_gate(combined_feat)
        image_embeds = self.final_norm(residual + gate * fused_feat)

        if self.add_global_token:
            image_embeds = torch.cat([image_embeds, clinical_kv], dim=1)
            clinical_atts = torch.ones(
                (batch_size, 1),
                dtype=image_atts.dtype,
                device=image_atts.device,
            )
            image_atts = torch.cat([image_atts, clinical_atts], dim=1)

        return image_embeds, image_atts
