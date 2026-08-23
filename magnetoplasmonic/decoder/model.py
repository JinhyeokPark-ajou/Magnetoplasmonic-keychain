import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def mask_image_by_cells_hexagon(x, cell_id_map, cell_mask):
    """
    Mask the image by hexagonal pixel regions (vectorised, fast).

    x: (B, 3, H, W) image tensor
    cell_id_map: (B, H, W) int tensor, background=-1, otherwise the tag-pixel ID
        (0-59) each image pixel belongs to
    cell_mask: (B, num_cells) bool, True=visible pixel, False=hidden pixel

    Returns: the masked image (B, 3, H, W)
    """
    B, C, H, W = x.shape
    device = x.device

    # Check, from cell_id_map, whether each image pixel belongs to a visible tag pixel.
    # cell_id_map: (B, H, W), cell_mask: (B, num_cells)

    # The background (-1) is always masked.
    # For pixels with cell_id >= 0, keep them if cell_mask[b, cell_id] is True.

    # (B, H, W) -> the tag-pixel ID of each image pixel
    cell_ids = cell_id_map.clone()

    # Temporarily clamp the background (-1) to a valid index to avoid indexing errors.
    cell_ids_safe = cell_ids.clamp(min=0)  # (B, H, W)

    # For each image pixel, check whether its tag pixel is visible.
    # Vectorised via gather-style advanced indexing.
    # cell_mask: (B, num_cells) -> (B, H, W)
    # cell_ids_safe is used as the index.

    # Visibility of each position in (B, H, W)
    B_idx = torch.arange(B, device=device).view(B, 1, 1).expand(B, H, W)
    pixel_visible = cell_mask[B_idx, cell_ids_safe]  # (B, H, W)

    # The background (-1) is always masked, regardless of cell_mask.
    pixel_visible = pixel_visible & (cell_ids >= 0)

    # Apply the mask.
    x_masked = x * pixel_visible.unsqueeze(1).float()

    return x_masked


def mask_image_by_cells(x, centers_norm, cell_mask, cell_radius=12):
    """
    Mask by circular distance from each pixel centre (the original approach,
    used as a fallback).

    x: (B, 3, H, W) image tensor
    centers_norm: (B, N, 1, 2) normalised pixel centre coordinates [-1, 1]
    cell_mask: (B, N) bool, True=visible pixel, False=hidden pixel
    cell_radius: tag-pixel radius, in image pixels

    Returns: the masked image (B, 3, H, W)
    """
    B, C, H, W = x.shape
    device = x.device

    # Build the pixel grid.
    yy = torch.arange(H, device=device, dtype=torch.float32).view(H, 1).expand(H, W)
    xx = torch.arange(W, device=device, dtype=torch.float32).view(1, W).expand(H, W)

    # Convert normalised coordinates to pixel coordinates.
    centers_pixel = centers_norm.squeeze(2)  # (B, N, 2)
    cy = (centers_pixel[:, :, 0] + 1) / 2 * (H - 1)  # (B, N)
    cx = (centers_pixel[:, :, 1] + 1) / 2 * (W - 1)  # (B, N)

    x_masked = x.clone()

    for b in range(B):
        # Indices of the visible pixels.
        visible_idx = cell_mask[b].nonzero(as_tuple=True)[0]

        if len(visible_idx) == 0:
            x_masked[b] = 0
            continue

        # Centre coordinates of the visible pixels.
        cy_vis = cy[b, visible_idx]  # (num_visible,)
        cx_vis = cx[b, visible_idx]  # (num_visible,)

        # Distance from every image pixel to each visible tag-pixel centre.
        # (H, W, 1) vs (num_visible,) -> (H, W, num_visible)
        dist_sq = (yy.unsqueeze(-1) - cy_vis)**2 + (xx.unsqueeze(-1) - cx_vis)**2

        # Distance to the nearest visible pixel.
        min_dist_sq, _ = dist_sq.min(dim=-1)  # (H, W)

        # Anything outside the radius is masked (set to 0).
        invisible_mask = min_dist_sq > cell_radius**2  # (H, W)
        x_masked[b, :, invisible_mask] = 0

    return x_masked


class MagnetInverseNet(nn.Module):
    """
    CNN + Self-Attention (sensor tokens) + Cross-Attention (magnet tokens) + 8x6 classification
    """
    def __init__(
        self,
        num_cells=60,
        num_magnets=8,
        num_orientations=6,
        hidden_dim=256,
        self_layers=2,
        cross_heads=4,
        dropout=0.1,
        backbone_name="resnet18"
    ):
        super().__init__()

        self.num_cells = num_cells
        self.num_magnets = num_magnets
        self.num_orientations = num_orientations
        self.hidden_dim = hidden_dim

        # ----- CNN Backbone -----
        if backbone_name == "resnet50":
            backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            self.backbone = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu,
                backbone.maxpool,
                backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
            )
            backbone_out_channels = 2048
        elif backbone_name == "resnet34":
            backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
            self.backbone = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu,
                backbone.maxpool,
                backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
            )
            backbone_out_channels = 512
        else:  # default resnet18
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            self.backbone = nn.Sequential(
                backbone.conv1, backbone.bn1, backbone.relu,
                backbone.maxpool,
                backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4
            )
            backbone_out_channels = 512

        self.proj = nn.Conv2d(backbone_out_channels, hidden_dim, kernel_size=1)

        # ----- Self-Attention: Sensor Tokens -----
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=self_layers)

        # ----- Magnet Query Tokens (learnable) -----
        self.magnet_queries = nn.Parameter(torch.randn(num_magnets, hidden_dim))

        # Cross-Attention (MagnetQ → SensorTokens)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=cross_heads,
            dropout=dropout,
            batch_first=True
        )

        # ----- Final classifier (8 magnets × 6 orientations) -----
        self.fc = nn.Linear(hidden_dim, num_orientations)

    def forward(self, x, centers_norm, return_attn=False, cell_mask=None, cell_radius=12, cell_label_map=None):
        """
        x: (B, 3, H, W)
        centers_norm: (B, N, 1, 2)  [-1,1] normalized center coords
        cell_mask: (B, N) bool, True=visible pixel, False=hidden pixel (random masking for training)
        cell_radius: tag-pixel masking radius, in image pixels - only used when cell_label_map is None
        cell_label_map: (B, H, W) int tensor, hexagonal pixel region labels (if given, hexagonal masking is used)
        return_attn=True → returns the cross-attention map
        """
        B = x.size(0)

        # 0) Mask the image: zero out the regions of any unselected pixels.
        if cell_mask is not None:
            if cell_label_map is not None:
                # Mask by hexagonal pixel region (vectorised, fast).
                x = mask_image_by_cells_hexagon(x, cell_label_map, cell_mask)
            else:
                # Mask by circular distance (fallback).
                x = mask_image_by_cells(x, centers_norm, cell_mask, cell_radius=cell_radius)

        # 1) CNN Feature Map
        f = self.backbone(x)          # (B, 512, Hf, Wf)
        f = self.proj(f)              # (B, hidden_dim, Hf, Wf)

        # 2) Extract Sensor Tokens via grid_sample
        sampled = F.grid_sample(
            f, centers_norm, mode="bilinear", align_corners=True
        )  # (B, hidden_dim, N, 1)
        tokens = sampled.squeeze(-1).permute(0, 2, 1)  # (B, N, hidden_dim)

        # 2-1) Pixel masking: zero out the features of hidden pixels.
        key_padding_mask = None
        if cell_mask is not None:
            # cell_mask: True = visible pixel, False = hidden pixel
            mask_float = cell_mask.unsqueeze(-1).float()  # (B,N,1)
            tokens = tokens * mask_float                  # (B,N,D)
            # MultiheadAttention's key_padding_mask: True = position to ignore
            key_padding_mask = ~cell_mask                 # (B,N) bool

        # 3) Self-Attention among sensor tokens (hidden pixels are fully ignored)
        tokens = self.encoder(tokens, src_key_padding_mask=key_padding_mask)  # (B, N, hidden_dim)

        # 4) Prepare magnet queries (expand batch)
        Q = self.magnet_queries.unsqueeze(0).expand(B, -1, -1)  # (B, 8, hidden_dim)

        # 5) Cross-Attention: Magnet queries attend to sensor tokens
        attn_output, attn_weights = self.cross_attn(
            Q, tokens, tokens,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False
        )
        # attn_output: (B, 8, hidden_dim)
        # attn_weights: (B, num_heads, 8, N)

        # 6) Classify each magnet orientation
        logits = self.fc(attn_output)  # (B, 8, 6)

        if return_attn:
            return logits, attn_weights
        return logits


