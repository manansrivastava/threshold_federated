# client.py

import flwr as fl
import torch
from model import FLModel
from utils import compute_divergence
from config import LOCAL_EPOCHS
from data_loader import load_datasets

device = torch.device("cpu")

trainloaders, valloaders = load_datasets()

class FLClient(fl.client.NumPyClient):
    def __init__(self, cid):
        self.cid = int(cid)
        self.model = FLModel().to(device)
        self.trainloader = trainloaders[self.cid]
        self.valloader = valloaders[self.cid]

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = dict(zip(self.model.state_dict().keys(), parameters))
        self.model.load_state_dict({k: torch.tensor(v) for k, v in state_dict.items()}, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        global_weights = parameters.copy()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        loss_fn = torch.nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(LOCAL_EPOCHS):
            for x, y in self.trainloader:
                optimizer.zero_grad()
                outputs = self.model(x)
                loss = loss_fn(outputs, y)
                loss.backward()
                optimizer.step()

        # Validation loss
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for x, y in self.valloader:
                outputs = self.model(x)
                loss = loss_fn(outputs, y)
                total_loss += loss.item()

        val_loss = total_loss / len(self.valloader)

        updated_weights = self.get_parameters(config)
        divergence = compute_divergence(updated_weights, global_weights)

        return updated_weights, len(self.trainloader.dataset), {
            "val_loss": float(val_loss),
            "divergence": float(divergence)
        }

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        return 0.0, len(self.valloader.dataset), {}

def client_fn(cid: str):
    return FLClient(cid)

if __name__ == "__main__":
    fl.client.start_numpy_client(server_address="localhost:8080", client=FLClient("0"))