import torch
from torch import nn
import torch.nn.functional as F
from manifolds import PoincareBall, ManifoldParameter

class HyperbolicClassificationHead(nn.Module):
    """
    Hyperbolic classification head implemented with the custom PoincareBall.
    """
    def __init__(self, in_features, num_classes=18, num_states=4, hyperbolic_dim=512, c=1.0, is_train_c = False):
        super().__init__()
        self.manifold = PoincareBall()
        if is_train_c:
            self.c = nn.Parameter(torch.tensor([c]), requires_grad=True)
        else:
            self.c = c
        self.num_classes = num_classes
        self.num_states = num_states
        # self.hyperbolic_dim = hyperbolic_dim
        
        # Project features to the hyperbolic-space dimension.
        self.feat_proj = nn.Linear(in_features, hyperbolic_dim)

        # Initialize prototype parameters with a stable distribution.
        prototypes_data = torch.randn(num_classes, num_states, hyperbolic_dim) * 0.1
        # Map prototypes onto the manifold with expmap0 for stability.
        prototypes_data = self.manifold.expmap0(prototypes_data.view(-1, hyperbolic_dim), self.c)
        prototypes_data = prototypes_data.view(num_classes, num_states, hyperbolic_dim)
        
        self.prototypes = ManifoldParameter(
            data=prototypes_data,
            # data=torch.zeros(num_classes, num_states, hyperbolic_dim),
            requires_grad=True,
            manifold=self.manifold,
            c=self.c
        )
        
        self.scale = nn.Parameter(torch.tensor(5.0))  # Use a smaller scale to avoid exploding gradients.

    def forward(self, x):
        # x: [B, in_features]
        
        # 1. Project to Euclidean space and normalize.
        feat_euclidean = self.feat_proj(x)  # [B, hyperbolic_dim]
        # feat_euclidean = self.cls_adapter(x)
        feat_euclidean = F.normalize(feat_euclidean, p=2, dim=-1) * 0.9  # Bound the norm to prevent expmap0 overflow.
        
        # 2. Map features to the Poincare ball.
        feat_hyperbolic = self.manifold.expmap0(feat_euclidean, self.c)  # [B, hyperbolic_dim]
        feat_hyperbolic = self.manifold.proj(feat_hyperbolic, self.c)  # Ensure features remain on the manifold.
        
        # 3. Compute distances to every prototype.
        B = feat_hyperbolic.shape[0]
        feat_expanded = feat_hyperbolic.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, dim]
        prototypes_expanded = self.prototypes.unsqueeze(0)  # [1, 18, 4, dim]
        
        # Broadcast tensors for pairwise distance computation.
        feat_broadcast = feat_expanded.expand(B, self.num_classes, self.num_states, -1)
        proto_broadcast = prototypes_expanded.expand(B, -1, -1, -1)
        
        # Use squared distances directly to avoid gradients through square roots.
        sqdist = self.manifold.sqdist(
            feat_broadcast.reshape(-1, feat_hyperbolic.shape[-1]),
            proto_broadcast.reshape(-1, feat_hyperbolic.shape[-1]),
            self.c
        )
        sqdist = sqdist.view(B, self.num_classes, self.num_states)  # [B, 18, 4]

        # eps = 1e-8
        # dist = torch.sqrt(torch.clamp(sqdist, min=eps))
        
        # 4. Convert squared distances to logits; smaller distances receive larger logits.
        logits = -sqdist * self.scale  # [B, 18, 4]
        # logits = -dist * self.scale  # [B, 18, 4]
        
        # 5. Rearrange dimensions to [B, 4, 18].
        logits_permuted = logits.permute(0, 2, 1).contiguous()
        
        return logits_permuted
