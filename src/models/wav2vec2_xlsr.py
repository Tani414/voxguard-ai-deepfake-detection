import torch
import torch.nn as nn
from transformers import AutoModel


class Wav2Vec2XLSRDetector(nn.Module):
    def __init__(
        self,
        model_name: str = "facebook/wav2vec2-xls-r-300m",
        freeze_encoder: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size

        if freeze_encoder:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 2),
        )

    def unfreeze_top_layers(self, num_layers: int = 4):
        for layer in self.backbone.encoder.layers[-num_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def forward(self, input_values: torch.Tensor) -> torch.Tensor:
        if input_values.dim() == 3:
            input_values = input_values.squeeze(1)

        mean = input_values.mean(dim=-1, keepdim=True)
        std = input_values.std(dim=-1, keepdim=True) + 1e-6
        input_values = (input_values - mean) / std

        outputs = self.backbone(input_values).last_hidden_state
        mean_pool = torch.mean(outputs, dim=1)
        std_pool = torch.std(outputs, dim=1)
        pooled = torch.cat([mean_pool, std_pool], dim=1)
        return self.classifier(pooled)