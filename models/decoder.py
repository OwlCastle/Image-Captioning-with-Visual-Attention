import torch
from torch import Tensor, nn

from .attention import AdditiveAttention


class RNNDecoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        vocab_size: int,
        feature_dim: int,
        dropout=0.5,
        rnn_cell=nn.LSTMCell,
    ):
        """Initialize RNNDecoder.

        Args:
            embed_dim (int): Embedding dimension.
            hidden_dim (int): Hidden dimension.
            vocab_size (int): Vocabulary size.
            feature_dim (int): Feature dimension.
            dropout (float): Dropout rate. Default: 0.5.
            rnn_cell (Module): RNN cell module. Default: nn.LSTMCell.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = rnn_cell(embed_dim, hidden_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # initialize some layers with the uniform distribution
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def init_hidden_state(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Initialize hidden states for RNNDecoder.

        Args:
            features (Tensor): Input features with shape (batch, num_pixels, feature_dim).

        Returns:
            tuple: (hidden_state, cell_state) both with shape (batch, hidden_dim).
        """
        pooled = features.mean(dim=1)
        h, c = self.init_h(pooled), self.init_c(pooled)
        return h, c

    def step(self, embedding, features, h, c):
        h, c = self.lstm(embedding, (h, c))
        return self.fc(self.dropout(h)), h, c

    def forward(self, features: Tensor, captions: Tensor):
        """Forward pass of RNNDecoder.

        Args:
            features (Tensor): Input features with shape (batch, num_pixels, feature_dim).
            captions (Tensor): Input captions with shape (batch, max_caption_length).

        Returns:
            Tensor: Output predictions with shape (batch, max_caption_length, vocab_size).
        """
        B = features.shape[0]
        T = captions.shape[1]

        # 词嵌入
        embeddings: Tensor = self.embedding(captions)
        # 初始化隐藏状态
        h, c = self.init_hidden_state(features)

        outputs: list[Tensor] = []
        # Decode step by step
        for t in range(T - 1):
            logits, h, c = self.step(embeddings[:, t], features, h, c)
            outputs.append(logits)

        # 堆叠输出
        return torch.stack(outputs, dim=1)

    def generate_caption(
        self, features: Tensor, word_map: dict[str, int], max_len=30, beam_size=1
    ):
        """Generate captions with greedy decoding or beam search (during test time).

        Args:
            features (Tensor): Input features with shape (batch, num_pixels, feature_dim).
            word_map (dict[str, int]): Word map from token to index.
            max_len (int): Maximum caption length. Default: 30.
            beam_size (int): Beam size for beam search. Default: 1 (greedy decoding).

        Returns:
            list[list[int]]: Generated captions.
        """
        B = features.shape[0]
        features = features.view(B, -1, features.shape[-1])
        device = features.device

        # 获取特殊标记
        start_token = word_map["<start>"]
        end_token = word_map["<end>"]

        return decode(self, features, word_map, max_len, beam_size)


class RNNDecoderWithAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int,
        vocab_size: int,
        feature_dim: int,
        dropout=0.5,
        rnn_cell=nn.LSTMCell,
        attn_impl=AdditiveAttention,
    ):
        """Initialize RNNDecoder.

        Args:
            embed_dim (int): Embedding dimension.
            hidden_dim (int): Hidden dimension.
            vocab_size (int): Vocabulary size.
            feature_dim (int): Feature dimension.
            dropout (float): Dropout rate. Default: 0.5.
            rnn_cell (Module): RNN cell module. Default: nn.LSTMCell.
            attn_impl (Module): Attention module. Default: AdditiveAttention.
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = rnn_cell(embed_dim + feature_dim, hidden_dim)
        self.init_h = nn.Linear(feature_dim, hidden_dim)
        self.init_c = nn.Linear(feature_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)
        self.attention = attn_impl(feature_dim, hidden_dim)

        # initialize some layers with the uniform distribution
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def init_hidden_state(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Initialize hidden states for RNNDecoder.

        Args:
            features (Tensor): Input features with shape (batch, num_pixels, feature_dim).

        Returns:
            tuple: (hidden_state, cell_state) both with shape (batch, hidden_dim).
        """
        pooled = features.mean(dim=1)
        h, c = self.init_h(pooled), self.init_c(pooled)
        return h, c

    def step(self, embedding, features, h, c):
        embedding = torch.cat((embedding, self.attention(features, h)), dim=-1)
        h, c = self.lstm(embedding, (h, c))
        return self.fc(self.dropout(h)), h, c

    def forward(self, features: Tensor, captions: Tensor):
        """Forward pass of RNNDecoder.

        Args:
            features (Tensor): Input features with shape (batch, num_pixels, feature_dim).
            captions (Tensor): Input captions with shape (batch, max_caption_length).

        Returns:
            Tensor: Output predictions with shape (batch, max_caption_length, vocab_size).
        """
        B = features.shape[0]
        T = captions.shape[1]

        # 词嵌入
        embeddings = self.embedding(captions)
        # 初始化隐藏状态
        h, c = self.init_hidden_state(features)

        outputs = []
        # 逐词解码
        for t in range(T - 1):
            logits, h, c = self.step(embeddings[:, t], features, h, c)
            outputs.append(logits)

        # 堆叠输出
        return torch.stack(outputs, dim=1)

    def generate_caption(
        self, features: Tensor, word_map: dict[str, int], max_len=30, beam_size=1
    ):
        """Generate captions with greedy decoding or beam search (during test time).

        Args:
            features (Tensor): Input features with shape (batch, num_pixels, feature_dim).
            word_map (dict[str, int]): Word map from token to index.
            max_len (int): Maximum caption length. Default: 30.
            beam_size (int): Beam size for beam search. Default: 1 (greedy decoding).

        Returns:
            list[list[int]]: Generated captions.
        """
        B = features.shape[0]
        features = features.view(B, -1, features.shape[-1])
        device = features.device

        # 获取特殊标记
        start_token = word_map["<start>"]
        end_token = word_map["<end>"]

        return decode(self, features, word_map, max_len, beam_size)


def decode(decoder, features, vocab, max_len, beam_size):
    start, end = vocab["<start>"], vocab["<end>"]
    h, c = decoder.init_hidden_state(features)
    batch = features.shape[0]
    tokens = torch.full((batch, 1, 1), start, device=features.device, dtype=torch.long)
    scores = features.new_zeros((batch, 1))
    for _ in range(max_len - 1):
        width = tokens.shape[1]
        expanded = features.repeat_interleave(width, dim=0)
        logits, h, c = decoder.step(
            decoder.embedding(tokens[:, :, -1].flatten()), expanded, h, c
        )
        logits[:, [start, vocab["<pad>"]]] = -torch.inf
        log_probs = logits.log_softmax(-1).reshape(batch, width, -1)
        finished = tokens[:, :, -1].eq(end)
        log_probs = log_probs.masked_fill(finished.unsqueeze(-1), -torch.inf)
        log_probs[:, :, end] = log_probs[:, :, end].masked_fill(finished, 0)
        candidates = scores.unsqueeze(-1) + log_probs
        vocab_size = logits.shape[-1]
        scores, indices = candidates.flatten(1).topk(
            min(beam_size, width * (vocab_size - 2)), dim=1
        )
        parents = indices // vocab_size
        tokens = tokens.gather(1, parents.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        tokens = torch.cat((tokens, (indices % vocab_size).unsqueeze(-1)), dim=-1)
        flat_parents = (parents + torch.arange(batch, device=features.device)[:, None] * width).flatten()
        h, c = h[flat_parents], c[flat_parents]
        if tokens[:, :, -1].eq(end).all():
            break
    captions = tokens[:, 0].tolist()
    return [cap[:cap.index(end) + 1] if end in cap else cap for cap in captions]
