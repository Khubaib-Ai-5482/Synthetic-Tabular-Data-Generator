import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import torch
import torch.nn as nn

file_path = input("Enter File Path:")
Target = input("Enter Target Column:")

df = pd.read_csv(file_path)

X = df.drop(columns=Target)
y = df[Target]

num_col = X.select_dtypes(include="number").columns

scaler = StandardScaler()
x_scaled = scaler.fit_transform(X[num_col])

gmm = GaussianMixture(n_components=5 , random_state=42)
gmm.fit(x_scaled)

X_synth_gmm = gmm.sample(len(X))[0]
X_synth_gmm = scaler.inverse_transform(X_synth_gmm)
synthetic_df_gmm = pd.DataFrame(X_synth_gmm , columns=num_col)
y_synth_gmm = np.random.choice(y, len(y))
synthetic_df_gmm[Target] = y_synth_gmm
synthetic_df_gmm.to_csv("synthetic_gmm.csv", index=False)
print("GNN FILE SAVE SUCCESSFULLY")

class Generator(nn.Module):
    def __init__(self,noise_dim,data_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(noise_dim,128),
            nn.ReLU(),
            nn.Linear(128,256),
            nn.ReLU(),
            nn.Linear(256,data_dim)
        )

    def forward(self,z):
        return self.net(z)
    
class Discriminator(nn.Module):
    def __init__(self, data_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(data_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

noise_dim = 16
data_dim = x_scaled.shape[1]

G = Generator(noise_dim, data_dim)
D = Discriminator(data_dim)

criterion = nn.BCELoss()
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002)
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002)

X_tensor = torch.tensor(x_scaled, dtype=torch.float32)

for epoch in range(2000):
    real_labels = torch.ones(len(X_tensor), 1)
    fake_labels = torch.zeros(len(X_tensor), 1)

    z = torch.randn(len(X_tensor), noise_dim)
    fake_data = G(z)

    d_real = D(X_tensor)
    d_fake = D(fake_data.detach())
    d_loss = criterion(d_real, real_labels) + criterion(d_fake, fake_labels)
    opt_D.zero_grad()
    d_loss.backward()
    opt_D.step()

    d_fake = D(fake_data)
    g_loss = criterion(d_fake, real_labels)
    opt_G.zero_grad()
    g_loss.backward()
    opt_G.step()

    if epoch % 500 == 0:
        print(f"Epoch {epoch} ,D Loss: {d_loss.item():},G Loss: {g_loss.item():}")

z = torch.randn(len(X_tensor), noise_dim)
synthetic_data = G(z).detach().numpy()
synthetic_data = scaler.inverse_transform(synthetic_data)
synthetic_df_gan = pd.DataFrame(synthetic_data, columns=num_col)
y_synth_gan = np.random.choice(y, len(y))
synthetic_df_gan[Target] = y_synth_gan
synthetic_df_gan.to_csv("synthetic_gan.csv", index=False)
print("GAN Synthetic Data saved")