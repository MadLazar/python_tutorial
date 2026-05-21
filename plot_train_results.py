# %%
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# %%

dat = pd.read_csv("training_results.csv")

epoch_dat = dat["epoch"].to_numpy()
loss_dat = dat["loss"].to_numpy()

epoch_dat_avg = epoch_dat.reshape(20, -1).mean(axis=1)
loss_dat_avg = loss_dat.reshape(20, -1).mean(axis=1)
# %%

plt.plot(epoch_dat, loss_dat)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss over Epochs")

plt.savefig("plots/training_loss.png")
# %%

plt.plot(epoch_dat_avg, loss_dat_avg, "o--")
plt.xlabel("Epoch Number")
plt.ylabel("Cross Entropy")
plt.title("Cross Entropy (avgd per epoch)")

plt.savefig("plots/training_loss_avg.png")
# %%
