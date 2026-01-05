import matplotlib.pyplot as plt
import torch

from modules.discriminator import Discriminator
from modules.generator import Generator


class Training(torch.nn.Module):
    """Training complete GAN model.
    """
    def __init__(self, input_dim: int, output_dim: int):
        super(Training, self).__init__()
        self._discriminator = Discriminator(input_dim=input_dim, output_dim=output_dim)
        self._generator = Generator(dim=input_dim)

    def run(self, epochs: int, training_loader: torch.utils.data.DataLoader, validation_loader: torch.utils.data.DataLoader) -> None:
        """Training function for GAN model.

        Args:
            epochs: Number of training epochs.
            training_loader: DataLoader for training data.
            validation_loader: DataLoader for validation data.
        """
        criterion = torch.nn.BCEWithLogitsLoss()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._discriminator.to(device)
        self._generator.to(device)
        
        optimizer_D = torch.optim.Adam(self._discriminator.parameters())
        optimizer_G = torch.optim.Adam(self._generator.parameters())

        d_train_loss = []
        g_train_loss = []

        d_val_loss = []
        g_val_loss = []

        best_avg_g_loss = float('inf')

        for epoch in range(epochs):
            # training
            discriminator_train_loss = 0.0
            generator_train_loss = 0.0

            self._discriminator.train()
            self._generator.train()

            for real_data in training_loader:
                real_data = real_data.to(device)
                real_label = torch.full((real_data.size(0), 1), 0.9).to(device)

                # DISCRIMINATOR TRAINING: log(D(x)) + log(1 - D(G(z)))

                # generate fake data for discriminator training
                fake_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)
                with torch.no_grad():
                    fake_data = self._generator(fake_tensor)
                
                fake_label = torch.zeros(real_data.size(0), 1).to(device)

                self._discriminator.zero_grad()

                real_data = real_data + 0.01 * torch.randn_like(real_data)
                fake_data = fake_data + 0.01 * torch.randn_like(fake_data)

                # real data
                d_real_outputs = self._discriminator(real_data)
                train_loss_d_real = criterion(d_real_outputs, real_label)

                # fake data
                d_fake_outputs = self._discriminator(fake_data)
                train_loss_d_fake = criterion(d_fake_outputs, fake_label)

                train_loss_d = train_loss_d_real + train_loss_d_fake
                train_loss_d.backward()
                
                optimizer_D.step()

                # GENERATOR TRAINING: log(D(G(z)))
                
                # generate noise for generator training
                noise_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)
                
                self._generator.zero_grad()

                generated_data = self._generator(noise_tensor)
                d_outputs_generated = self._discriminator(generated_data)
                train_loss_g = criterion(d_outputs_generated, real_label)
                train_loss_g.backward()
                
                optimizer_G.step()

                # logging
                discriminator_train_loss += train_loss_d.item() # loss.item() returns the mean loss for that batch 
                generator_train_loss += train_loss_g.item()

            discriminator_train_loss /= len(training_loader)
            generator_train_loss /= len(training_loader)

            # validation
            discriminator_val_loss = 0.0
            generator_val_loss = 0.0

            self._discriminator.eval()
            self._generator.eval()

            with torch.no_grad():
                for val_real_data in validation_loader:
                    val_real_data = val_real_data.to(device)
                    val_real_label = torch.full((val_real_data.size(0), 1), 0.9).to(device)

                    # DISCRIMINATOR VALIDATION: log(D(x)) + log(1 - D(G(z)))

                    # generate fake data for discriminator validation
                    val_fake_tensor = torch.randn(val_real_data.size(0), val_real_data.size(1)).to(device)
                    val_fake_data = self._generator(val_fake_tensor)
                    val_fake_label = torch.zeros(val_real_data.size(0), 1).to(device)

                    val_real_data = val_real_data + 0.01 * torch.randn_like(val_real_data)
                    val_fake_data = val_fake_data + 0.01 * torch.randn_like(val_fake_data)

                    # real data
                    d_real_outputs = self._discriminator(val_real_data)
                    val_loss_d_real = criterion(d_real_outputs, val_real_label)

                    # fake data
                    d_fake_outputs = self._discriminator(val_fake_data)
                    val_loss_d_fake = criterion(d_fake_outputs, val_fake_label)

                    val_loss_d = val_loss_d_real + val_loss_d_fake

                    # GENERATOR VALIDATION: log(D(G(z)))

                    # generate noise for generator validation
                    val_noise_tensor = torch.randn(val_real_data.size(0), val_real_data.size(1)).to(device)
                    
                    generated_data = self._generator(val_noise_tensor)
                    val_d_outputs_generated = self._discriminator(generated_data)
                    val_loss_g = criterion(val_d_outputs_generated, val_real_label)
                    
                    # logging
                    discriminator_val_loss += val_loss_d.item()
                    generator_val_loss += val_loss_g.item()

                discriminator_val_loss /= len(validation_loader)
                generator_val_loss /= len(validation_loader)

            # logging and model saving
            d_train_loss.append(discriminator_train_loss)
            g_train_loss.append(generator_train_loss)

            d_val_loss.append(discriminator_val_loss)
            g_val_loss.append(generator_val_loss)

            print("Epoch {}".format(epoch + 1))
            print("Discriminator Train Loss: {:.4f}".format(discriminator_train_loss))
            print("Discriminator Validation Loss: {:.4f}".format(discriminator_val_loss))
            print("Generator Train Loss: {:.4f}".format(generator_train_loss))
            print("Generator Validation Loss: {:.4f}".format(generator_val_loss))

            # save generator when epoch-average loss improves
            if generator_val_loss < best_avg_g_loss:
                best_avg_g_loss = generator_val_loss
                torch.save(self._generator.state_dict(), "models/generator_{}.pt".format(epoch))
                print("Generator model saved at epoch {} (avg_loss: {:.4f})".format(epoch, generator_val_loss))

            print("-----------------------------------------------------\n")

        # save latest discriminator model
        torch.save(self._discriminator.state_dict(), "models/discriminator_latest.pt")    
        print("\nDiscriminator model saved (latest)")
            
        # plot losses
        plt.figure(figsize=(10, 5))
        plt.plot(d_train_loss, label="Discriminator Train Loss")
        plt.plot(g_train_loss, label="Generator Train Loss")
        plt.plot(d_val_loss, label="Discriminator Validation Loss")
        plt.plot(g_val_loss, label="Generator Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training and Validation Loss")
        plt.legend()
        plt.savefig("assets/loss_plot.png")
        plt.close()