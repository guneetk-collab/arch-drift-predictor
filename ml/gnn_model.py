import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

class ArchitecturalDriftGAT(nn.Module):
    def __init__(self, in_channels: int = 10, hidden_channels: int = 32, heads: int = 4):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads, dropout=0.2)
        self.conv2 = GATv2Conv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=0.2)
        self.classifier = nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, return_attention: bool = False):
        x = F.elu(self.conv1(x, edge_index))
        if return_attention:
            embeddings, (att_edge_index, att_weights) = self.conv2(
                x, edge_index, return_attention_weights=True
            )
            logits = self.classifier(F.elu(embeddings))
            return logits.squeeze(-1), embeddings, (att_edge_index, att_weights)

        embeddings = self.conv2(x, edge_index)
        logits = self.classifier(F.elu(embeddings))
        return logits.squeeze(-1), embeddings