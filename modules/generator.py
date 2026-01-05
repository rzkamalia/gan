import torch


class Generator(torch.nn.Module):
    """Generator network.
    """
    def __init__(self, dim: int):
        super(Generator, self).__init__()
        
        self._layer_1 = torch.nn.Linear(dim, 256)
        self._layer_2 = torch.nn.Linear(256, 128)
        self._layer_3 = torch.nn.Linear(128, dim)
        
        self._activation_1 = torch.nn.LeakyReLU()
        self._activation_2 = torch.nn.Tanh()
            
    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            input (torch.Tensor): Latent vector of shape (batch_size, dim).
        
        Returns:
            torch.Tensor: Generated output of shape (batch_size, dim).
        """
        output = self._activation_1(self._layer_1(input))
        output = self._activation_1(self._layer_2(output))
        output = self._activation_2(self._layer_3(output))
        return output   # batch_size x dim