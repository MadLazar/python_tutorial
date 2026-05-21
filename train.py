# %%
import torch
from torch.utils.data import DataLoader
from mnist_datasets import MNISTLoader
from network import TrainDataset, ClassNet, train_model
import pandas as pd

# %%
# load the MNIST digit dataset
loader = MNISTLoader(folder="dataset")

# checks
images, labels = loader.load()
images = torch.from_numpy(images)
labels = torch.from_numpy(labels).long()

assert len(images) == 60000 and len(labels) == 60000

# load the training dataset
train_dat = TrainDataset(loader)

# batch the data
dat_batched = DataLoader(train_dat, batch_size=5)

# %%
net = ClassNet()

epoch_data, loss_data = train_model(dat_batched, net)

# %%
# save results
df = pd.DataFrame({"epoch": epoch_data, "loss": loss_data})
df.to_csv("training_results.csv", index=False)

# %%
