"""Fixed symptom graph and report-conditioned clinical evidence retrieval."""
import torch
from torch import nn
from torch.nn import functional as F


# Explicit source -> destination edges from the local KiUT experiment.
SYMPTOM_EDGES = (
    (16, 0), (16, 2), (16, 14), (16, 4), (16, 1), (16, 8), (16, 6),
    (2, 11), (2, 12), (1, 8), (6, 8), (2, 8), (3, 9), (9, 3),
    (7, 3), (7, 9), (17, 10),
)


class PriorKnowledgeEncoder(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.node_projection = nn.Linear(512, width)
        self.source_score = nn.Parameter(torch.empty(heads, self.head_width))
        self.destination_score = nn.Parameter(torch.empty_like(self.source_score))
        nn.init.xavier_uniform_(self.source_score)
        nn.init.xavier_uniform_(self.destination_score)
        incoming = torch.eye(18, dtype=torch.bool)
        for source, destination in SYMPTOM_EDGES:
            incoming[destination, source] = True
        self.register_buffer("incoming_neighbors", incoming)
        self.symptom_alignment = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, weighted_findings):
        if weighted_findings.ndim != 3 or weighted_findings.shape[1:] != (18, 512):
            raise ValueError("Expected probability-weighted findings of shape (batch,18,512)")
        projected = self.node_projection(weighted_findings)
        nodes = projected.reshape(projected.size(0), 18, self.heads, self.head_width)
        source = (nodes * self.source_score).sum(-1).transpose(1, 2)
        destination = (nodes * self.destination_score).sum(-1).transpose(1, 2)
        scores = F.leaky_relu(destination.unsqueeze(-1) + source.unsqueeze(-2), 0.2)
        weights = scores.masked_fill(~self.incoming_neighbors, -torch.inf).softmax(-1)
        graph_features = (weights @ nodes.transpose(1, 2)).transpose(1, 2).reshape_as(projected)
        graph_features = F.elu(graph_features)
        aligned, _ = self.symptom_alignment(projected, graph_features, graph_features, need_weights=False)
        return self.norm(projected + aligned)


class KnowledgeDistillingDecoder(nn.Module):
    def __init__(self, width, heads, max_length):
        super().__init__()
        self.information_capture_matrix = nn.Parameter(torch.empty(max_length, width))
        nn.init.xavier_uniform_(self.information_capture_matrix)
        self.finding_projection = nn.Linear(width, width)
        self.report_projection = nn.Linear(width, width)
        self.distilling_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(nn.Linear(width, width * 4), nn.ReLU(), nn.Linear(width * 4, width))
        self.output_norm = nn.LayerNorm(width)

    def forward(self, visual_memory, symptom_representation, preliminary_report):
        batch, steps, _ = preliminary_report.shape
        capture_queries = self.information_capture_matrix[:steps].expand(batch, -1, -1)
        evidence = torch.cat((visual_memory, self.finding_projection(symptom_representation),
                              self.report_projection(preliminary_report)), dim=1)
        # Each position may read every visual/finding token and only its report prefix.
        future = torch.ones(steps, steps, dtype=torch.bool, device=evidence.device).triu(1)
        attention_mask = F.pad(future, (evidence.size(1) - steps, 0), value=False)
        distilled, _ = self.distilling_attention(capture_queries, evidence, evidence,
                                                  attn_mask=attention_mask, need_weights=False)
        hidden = self.norm(preliminary_report + distilled)
        return self.output_norm(hidden + self.feed_forward(hidden))
