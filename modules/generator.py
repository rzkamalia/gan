import torch


class Generator(torch.nn.Module):
    """Generator network.
    """
    def __init__(self, dim: int):
        super(Generator, self).__init__()
        
        self._layer_1 = torch.nn.Linear(dim, 100)
        self._layer_2 = torch.nn.Linear(100, dim)
        self._activation = torch.nn.Sigmoid()
            
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            input (torch.Tensor): Latent vector of shape (batch_size, dim).
        
        Returns:
            torch.Tensor: Generated output of shape (batch_size, dim).
        """
        output = self._layer_1(input)
        output = self._activation(self._layer_2(output))
        return output   # batch_size x dim