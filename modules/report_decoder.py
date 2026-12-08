"""R2GenCMN report backbone with the Seg4RRG knowledge distiller."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from . import base_cmn as cmn
from .prior_knowledge import KnowledgeDistillingDecoder, PriorKnowledgeEncoder


@dataclass(frozen=True)
class ReportConfig:
    width: int = 512
    heads: int = 8
    layers: int = 3
    memory_slots: int = 2048
    topk: int = 32
    max_length: int = 60
    dropout: float = 0.1


class ReportDecoder(nn.Module):
    def __init__(self, vocabulary_size, visual_width, config):
        super().__init__()
        self.config = config
        width = config.width
        heads = config.heads
        self.visual_projection = nn.Sequential(nn.Linear(visual_width, width), nn.ReLU())
        self.cross_modal_memory = nn.Parameter(torch.empty(config.memory_slots, width))
        nn.init.normal_(self.cross_modal_memory, std=1 / width)
        self.memory_attention = cmn.MultiThreadMemory(heads, width, config.dropout, config.topk)
        self.visual_position = cmn.PositionalEncoding(width, config.dropout)
        self.report_embedding = nn.Sequential(cmn.Embeddings(width, vocabulary_size),
                                              cmn.PositionalEncoding(width, config.dropout))
        def attention():
            return cmn.MultiHeadedAttention(heads, width, config.dropout)
        def feed_forward():
            return cmn.PositionwiseFeedForward(width, 4 * width, config.dropout)
        self.visual_encoder = cmn.Encoder(cmn.EncoderLayer(width, attention(), feed_forward(), config.dropout),
                                          config.layers)
        self.visual_decoder = cmn.Decoder(cmn.DecoderLayer(width, attention(), attention(),
                                                           feed_forward(), config.dropout), config.layers)
        self.prior_knowledge_encoder = PriorKnowledgeEncoder(width, heads)
        self.knowledge_distiller = KnowledgeDistillingDecoder(width, heads, config.max_length)
        self.vocabulary_projection = nn.Linear(width, vocabulary_size)

    def retrieve_memory(self, tokens):
        bank = self.cross_modal_memory.expand(tokens.size(0), -1, -1)
        return tokens + self.memory_attention(tokens, bank, bank)

    def decode_prefix(self, prefix, visual_memory, findings):
        tokens = self.retrieve_memory(self.report_embedding(prefix))
        causal = cmn.subsequent_mask(prefix.size(1)).to(prefix.device)
        hidden = self.visual_decoder(tokens, visual_memory, None, causal)
        distilled = self.knowledge_distiller(visual_memory, findings, hidden)
        return F.log_softmax(self.vocabulary_projection(distilled), dim=-1)

    def forward(self, pooled_views, visual_tokens, targets=None, symptom_feature=None,
                mode="forward", update_opts=None):
        visual = self.retrieve_memory(self.visual_projection(visual_tokens))
        visual_memory = self.visual_encoder(self.visual_position(visual), None)
        findings = self.prior_knowledge_encoder(symptom_feature)
        if mode == "forward":
            if targets is None or not 2 <= targets.size(1) <= self.config.max_length + 1:
                raise ValueError("Report targets must include BOS and EOS within the configured length")
            return self.decode_prefix(targets[:, :-1], visual_memory, findings)
        if mode != "sample":
            raise ValueError("Unknown report decoding mode")
        limit = (update_opts or {}).get("max_length", self.config.max_length)
        if not 1 <= limit <= self.config.max_length:
            raise ValueError("Invalid generation length")
        prefix = torch.zeros((visual.size(0), 1), device=visual.device, dtype=torch.long)
        finished = torch.zeros_like(prefix[:, 0], dtype=torch.bool)
        step_scores = []
        for _ in range(limit):
            scores = self.decode_prefix(prefix, visual_memory, findings)[:, -1]
            score, next_id = scores.max(-1)
            step_scores.append(score.masked_fill(finished, 0))
            next_id = next_id.masked_fill(finished, 0)
            prefix = torch.cat((prefix, next_id.unsqueeze(1)), dim=1)
            finished = finished | next_id.eq(0)
            if finished.all():
                break
        return prefix[:, 1:], torch.stack(step_scores, dim=1)
