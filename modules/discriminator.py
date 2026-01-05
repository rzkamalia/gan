import torch


class Discriminator(torch.nn.Module):
    """Discriminator network.
    """
    def __init__(self, input_dim: int, output_dim: int):
        super(Discriminator, self).__init__()
        
        self._layer_1 = torch.nn.Linear(input_dim, 256)
        self._layer_2 = torch.nn.Linear(256, 128)
        self._layer_3 = torch.nn.Linear(128, output_dim)

        self._activation_1 = torch.nn.LeakyReLU()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            input (torch.Tensor): Latent vector of shape (batch_size, input_dim).
        
        Returns:
            torch.Tensor: Generated output of shape (batch_size, output_dim).
        """
        output = self._activation_1(self._layer_1(input))
        output = self._activation_1(self._layer_2(output))
        output = self._layer_3(output)
        return output