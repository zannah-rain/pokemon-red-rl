import torch
import torch.nn as nn

# TODO: Implement multi head attention


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim) -> None:
        super(SelfAttention, self).__init__()

        self.keys = nn.Linear(embedding_dim, embedding_dim)
        self.queries = nn.Linear(embedding_dim, embedding_dim)
        self.values = nn.Linear(embedding_dim, embedding_dim)

    
    def forward(self, x) -> torch.Tensor:
        keys = self.keys(x)
        queries = self.queries(x)
        values = self.values(x)
        
        scores_prime = torch.matmul(queries.T, keys)
        scores = nn.functional.softmax(scores_prime, dim=1)

        context_vectors = torch.matmul(values, scores)

        return context_vectors
