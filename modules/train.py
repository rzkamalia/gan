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
        criterion = torch.nn.BCELoss()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._discriminator.to(device)
        self._generator.to(device)
        
        optimizer_D = torch.optim.SGD(self._discriminator.parameters())
        optimizer_G = torch.optim.SGD(self._generator.parameters())

        d_train_acc = []
        d_train_loss = []
        g_train_loss = []

        d_val_acc = []
        d_val_loss = []
        g_val_loss = []

        best_descriminator_loss = float('inf')
        best_generator_loss = float('inf')

        for epoch in range(epochs):
            # training
            discriminator_train_correct = 0
            discriminator_train_loss = 0.0
            generator_train_loss = 0.0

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

                combined_data = torch.cat((real_data, fake_data), 0)
                combined_labels = torch.cat((real_label, fake_label), 0)

                # discriminator training
                self._discriminator.zero_grad()

                d_outputs = self._discriminator(combined_data)
                train_loss_d = criterion(d_outputs, combined_labels)
                train_loss_d.backward()
                
                optimizer_D.step()
                
                # generate noise for generator training
                noise_tensor = torch.randn(real_data.size(0), real_data.size(1)).to(device)
                
                # generator training
                self._generator.zero_grad()

                generated_data = self._generator(noise_tensor)
                d_outputs_generated = self._discriminator(generated_data)
                train_loss_g = criterion(d_outputs_generated, real_label)
                train_loss_g.backward()
                
                optimizer_G.step()

                # logging
                discriminator_train_correct += ((d_outputs >= 0.5).float() == combined_labels).sum().item()
                discriminator_train_loss += train_loss_d.item()
                generator_train_loss += train_loss_g.item()

            discriminator_acc = 100. * discriminator_train_correct / (2 * len(training_loader.dataset))
            discriminator_train_loss /= len(training_loader.dataset)
            generator_train_loss /= len(training_loader.dataset)

            # validation
            discriminator_val_correct = 0
            discriminator_val_loss = 0.0
            generator_val_loss = 0.0

            self._discriminator.eval()
            self._generator.eval()

            with torch.no_grad():
                for val_real_data, val_real_label in validation_loader:
                    val_real_data = val_real_data.to(device)
                    val_real_label = val_real_label.to(device).float().view(-1, 1)

                    # generate fake data for discriminator validation
                    val_fake_tensor = torch.randn(val_real_data.size(0), val_real_data.size(1)).to(device)
                    val_fake_data = self._generator(val_fake_tensor)
                    val_fake_label = torch.zeros(val_real_data.size(0), 1).to(device)

                    val_combined_data = torch.cat((val_real_data, val_fake_data), 0)
                    val_combined_labels = torch.cat((val_real_label, val_fake_label), 0)

                    val_d_outputs = self._discriminator(val_combined_data)
                    val_loss_d = criterion(val_d_outputs, val_combined_labels)
                    
                    # generate noise for generator validation
                    val_noise_tensor = torch.randn(val_real_data.size(0), val_real_data.size(1)).to(device)
                    
                    # generator validation
                    generated_data = self._generator(val_noise_tensor)
                    val_d_outputs_generated = self._discriminator(generated_data)
                    val_loss_g = criterion(val_d_outputs_generated, val_real_label)
                    
                    # logging
                    discriminator_val_correct += ((val_d_outputs >= 0.5).float() == val_combined_labels).sum().item()
                    discriminator_val_loss += val_loss_d.item()
                    generator_val_loss += val_loss_g.item()

                discriminator_val_acc = 100. * discriminator_val_correct / (2 * len(validation_loader.dataset))
                discriminator_val_loss /= len(validation_loader.dataset)
                generator_val_loss /= len(validation_loader.dataset)

            # logging and model saving
            d_train_acc.append(discriminator_acc)
            d_train_loss.append(discriminator_train_loss)
            g_train_loss.append(generator_train_loss)

            d_val_acc.append(discriminator_val_acc)
            d_val_loss.append(discriminator_val_loss)
            g_val_loss.append(generator_val_loss)

            print("Epoch {}".format(epoch + 1))
            print("Discriminator Train Loss: {:.4f}".format(discriminator_train_loss))
            print("Discriminator Validation Loss: {:.4f}".format(discriminator_val_loss))
            print("Generator Train Loss: {:.4f}".format(generator_train_loss))
            print("Generator Validation Loss: {:.4f}".format(generator_val_loss))
            print("\n")
            print("Discriminator Train Accuracy: {:.2f}%".format(discriminator_acc))
            print("Discriminator Validation Accuracy: {:.2f}%".format(discriminator_val_acc))

            if discriminator_val_loss < best_descriminator_loss:
                best_descriminator_loss = discriminator_val_loss
                torch.save(self._discriminator.state_dict(), "models/discriminator_{}.pt".format(epoch))    
                print("\nDiscriminator model saved at epoch {}".format(epoch))
            
            if generator_val_loss < best_generator_loss:
                best_generator_loss = generator_val_loss
                torch.save(self._generator.state_dict(), "models/generator_{}.pt".format(epoch))
                print("Generator model saved at epoch {}".format(epoch))
            
            print("-----------------------------------------------------\n")

            # Plot losses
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

            # Plot accuracies
            plt.figure(figsize=(10, 5))
            plt.plot(d_train_acc, label="Discriminator Train Accuracy")
            plt.plot(d_val_acc, label="Discriminator Validation Accuracy")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy (%)")
            plt.title("Training and Validation Accuracy")
            plt.legend()
            plt.savefig("assets/accuracy_plot.png")
            plt.close()