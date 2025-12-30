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

    def run(self, epochs: int, training_loader: torch.utils.data.DataLoader) -> None:
        """Training function for GAN model.

        Args:
            epochs: Number of training epochs.
            training_loader: DataLoader for training data.
        """
        criterion = torch.nn.BCELoss()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._discriminator.to(device)
        self._generator.to(device)
        
        optimizer_D = torch.optim.SGD(self._discriminator.parameters())
        optimizer_G = torch.optim.SGD(self._generator.parameters())

        d_real_loss = []
        d_fake_loss = []
        g_loss = []
        d_real_acc = []
        d_fake_acc = []

        for epoch in range(epochs):
            discriminator_real_loss = 0.0
            discriminator_fake_loss = 0.0
            discriminator_real_correct = 0
            discriminator_fake_correct = 0
            generator_loss = 0.0

            self._discriminator.train()
            self._generator.train()

            for real_data, real_label in training_loader:
                real_data = real_data.to(device)
                real_label = real_label.to(device).float().view(-1, 1)

                # generate fake data for discriminator training
                fake_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)
                with torch.no_grad():
                    fake_data = self._generator(fake_tensor)
                    fake_label = torch.zeros(real_data.size(0), 1).to(device)

                # discriminator training
                self._discriminator.zero_grad()

                d_outputs_real = self._discriminator(real_data)
                loss_d_real = criterion(d_outputs_real, real_label)
                loss_d_real.backward()
                
                d_outputs_fake = self._discriminator(fake_data)
                loss_d_fake = criterion(d_outputs_fake, fake_label)
                loss_d_fake.backward()
                
                optimizer_D.step()
                
                # generate noise for generator training
                noise_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)
                
                # generator training
                self._generator.zero_grad()

                generated_data = self._generator(noise_tensor)
                d_outputs_generated = self._discriminator(generated_data)
                loss_g = criterion(d_outputs_generated, real_label)
                loss_g.backward()
                
                optimizer_G.step()

                # logging
                discriminator_real_loss += loss_d_real.item()
                discriminator_fake_loss += loss_d_fake.item()
                generator_loss += loss_g.item()

                discriminator_real_correct += (d_outputs_real > 0.5).float().eq(real_label).sum().item()
                discriminator_fake_correct += (d_outputs_fake > 0.5).float().eq(fake_label).sum().item()

            discriminator_real_acc = 100. * discriminator_real_correct / len(training_loader.dataset)
            discriminator_fake_acc = 100. * discriminator_fake_correct / len(training_loader.dataset)
            discriminator_real_loss /= len(training_loader.dataset)
            discriminator_fake_loss /= len(training_loader.dataset)
            generator_loss /= len(training_loader.dataset)

            # logging and model saving
            d_real_loss.append(discriminator_real_loss)
            d_fake_loss.append(discriminator_fake_loss)
            g_loss.append(generator_loss)
            d_real_acc.append(discriminator_real_acc)
            d_fake_acc.append(discriminator_fake_acc)

            print("Epoch {}".format(epoch + 1))
            print("Discriminator Real Train Loss: {:.4f}".format(discriminator_real_loss))
            print("Discriminator Fake Train Loss: {:.4f}".format(discriminator_fake_loss))
            print("\n")
            print("Generator Train Loss: {:.4f}".format(generator_loss))
            print("\n")
            print("Discriminator Real Train Accuracy: {:.2f}%".format(discriminator_real_acc))
            print("Discriminator Fake Train Accuracy: {:.2f}%".format(discriminator_fake_acc))
            print("\n")

            torch.save(self._discriminator.state_dict(), "models/discriminator_{}.pt".format(epoch))    
            torch.save(self._generator.state_dict(), "models/generator_{}.pt".format(epoch))
            print("-----------------------------------------------------\n")

            # Plot losses
            plt.figure(figsize=(10, 5))
            plt.plot(d_real_loss, label='Discriminator Real Loss')
            plt.plot(d_fake_loss, label='Discriminator Fake Loss')
            plt.plot(g_loss, label='Generator Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Training Loss')
            plt.legend()
            plt.savefig('loss_plot.png')
            plt.close()

            # Plot accuracies
            plt.figure(figsize=(10, 5))
            plt.plot(d_real_acc, label='Discriminator Real Accuracy')
            plt.plot(d_fake_acc, label='Discriminator Fake Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy (%)')
            plt.title('Training Accuracy')
            plt.legend()
            plt.savefig('accuracy_plot.png')
            plt.close()

# with torch.no_grad():
#     for real_data, real_label in validation_loader:
#         real_data = real_data.to(device)
#         real_label = real_label.to(device).float().view(-1, 1)
        
#         # generate fake data for discriminator validation
#         fake_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)
#         fake_data = self._generator(fake_tensor)
#         fake_label = torch.zeros(real_data.size(0), 1).to(device)
    
#         # discriminator validation
#         d_outputs_real = self._discriminator(real_data)
#         loss_d_real = criterion(d_outputs_real, real_label)

#         d_outputs_fake = self._discriminator(fake_data)
#         loss_d_fake = criterion(d_outputs_fake, fake_label)
        
#         # generator validation
#         noise_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)

#         generated_data = self._generator(noise_tensor)
#         d_outputs_generated = self._discriminator(generated_data)
#         loss_g = criterion(d_outputs_generated, real_label)

#         # logging
#         discriminator_real_val_loss += loss_d_real.item()
#         discriminator_fake_val_loss += loss_d_fake.item()
#         generator_val_loss += loss_g.item()

#         discriminator_real_val_correct += (d_outputs_real > 0.5).float().eq(real_label).sum().item()
#         discriminator_fake_val_correct += (d_outputs_fake > 0.5).float().eq(fake_label).sum().item()

# discriminator_real_val_acc = 100. * discriminator_real_val_correct / len(validation_loader.dataset)
# discriminator_fake_val_acc = 100. * discriminator_fake_val_correct / len(validation_loader.dataset)
# discriminator_real_val_loss /= len(validation_loader.dataset)
# discriminator_fake_val_loss /= len(validation_loader.dataset)
# generator_val_loss /= len(validation_loader.dataset)