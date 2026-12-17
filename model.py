import mlx.core as mx
import mlx.nn as nn

class TokenEmbedding(nn.Module):

    def __init__(self, vocab_size, model_dim, max_length=64):
        super().__init__()
        self.table = nn.Embedding(vocab_size, model_dim)
        self.position_table = nn.Embedding(max_length, model_dim)
        self.max_length = max_length

    def __call__(self, token_ids):
        sequence_length = token_ids.shape[-1]
        if sequence_length > self.max_length:
            raise ValueError(f"Input exceeds {self.max_length} tokens")

        position_ids = mx.arange(sequence_length)
        token_vectors = self.table(token_ids)
        position_vectors = self.position_table(position_ids)

        return token_vectors + position_vectors

#SelfAttention Class
#Creates query, key, value, matrices
class SelfAttention(nn.Module):
    def __init__(self, model_dim):
        super().__init__()
        #creates matices of model_dim x model_dim dimensions and initializes their values
        #First parameter is the input dimensions and the second parameter is the output dimensions
        self.query = nn.Linear(model_dim, model_dim)
        self.key = nn.Linear(model_dim, model_dim)
        self.value = nn.Linear(model_dim, model_dim)

        self.scale = model_dim ** -0.5

    #performs attention to the input matrix 'hidden'
    def __call__(self, hidden):
        #performs an affine transformation to the inputs 'hidden'
        queries = self.query(hidden)
        keys = self.key(hidden)
        values = self.value(hidden)

        #calculates attention scores attention scores
        scores = (queries @ keys.T) * self.scale

        #converts attention scores to weighted percentages
        weights = mx.softmax(scores, axis=1)
        
        #applied weighted percentages to values
        return weights @ values

class DecisionHead(nn.Module):
    def __init__(self, model_dim):
        super().__init__()

        #first parameter is the input dimension, second paramter is the output dimensions 
        self.score = nn.Linear(model_dim, 1)

    def __call__(self, contextual, decision_positions):
        marker_vectors = contextual[decision_positions]

        return self.score(marker_vectors).squeeze(-1)

class DecisionModel(nn.Module):
    def __init__(self, vocab_size, model_dim):
        super().__init__()
        self.embedding = TokenEmbedding(vocab_size, model_dim)
        self.block1 = EncoderBlock(model_dim)
        self.block2 = EncoderBlock(model_dim)
        self.final_norm = nn.LayerNorm(model_dim)
        self.head = DecisionHead(model_dim)

    def __call__(self, token_ids, marker_indices):
        hidden = self.embedding(token_ids)
        hidden = self.block1(hidden)
        hidden = self.block2(hidden)
        hidden = self.final_norm(hidden)

        return self.head(hidden, marker_indices)

#Encoder block consists of one self-attention calculation followed by a non-linear feed-forward block
class EncoderBlock(nn.Module):
    def __init__(self, model_dim):
        super().__init__()
        self.attention_norm = nn.LayerNorm(model_dim)
        self.attention = SelfAttention(model_dim)

        self.feed_forward_norm = nn.LayerNorm(model_dim)

        #Expands model_dims into higher dimensions
        self.expand = nn.Linear(model_dim, model_dim * 4)

        #Applies non-linear activation function to expanded model_dimensions
        self.activation = nn.GELU()

        #Contracts expanded model_dimensions back to model_dims
        self.contract = nn.Linear(model_dim * 4, model_dim)

    def __call__(self, hidden):
        normalized = self.attention_norm(hidden)

        #computes attention scores and adds them back to the residual connection
        hidden = hidden + self.attention(normalized)

        normalized = self.feed_forward_norm(hidden)
        update = self.contract(self.activation(self.expand(normalized)))

        return hidden + update

