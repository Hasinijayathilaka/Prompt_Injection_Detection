import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split


# Dataset wrapper
class PromptDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encodings = self.tokenizer(text, truncation=True, padding='max_length', max_length=self.max_length, return_tensors='pt')
        item = {key: val.squeeze(0) for key, val in encodings.items()}
        item['labels'] = torch.tensor(label)
        return item

# Federated client simulation
class Client:
    def __init__(self, id, dataset, tokenizer, device):
        self.id = id
        self.dataset = dataset
        self.device = device
        self.tokenizer = tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2).to(device)
        self.optimizer = AdamW(self.model.parameters(), lr=5e-5)
        self.dataloader = DataLoader(dataset, batch_size=8, shuffle=True)
        self.scheduler = None

    def train(self, epochs=3):
        self.model.train()
        num_training_steps = epochs * len(self.dataloader)
        self.scheduler = get_scheduler("linear", optimizer=self.optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

        for epoch in range(epochs):
            total_loss = 0
            for batch in self.dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(**batch)
                loss = outputs.loss
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                total_loss += loss.item()
            avg_loss = total_loss / len(self.dataloader)
            print(f"    Local Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    def get_weights(self):
        return {k: v.cpu() for k, v in self.model.state_dict().items()}

    def set_weights(self, weights):
        self.model.load_state_dict(weights)

# Aggregate weights from all clients
def federated_averaging(weights_list):
    avg_weights = {}
    for key in weights_list[0].keys():
        avg_weights[key] = torch.stack([client_weights[key] for client_weights in weights_list], dim=0).mean(dim=0)
    return avg_weights

# Evaluate the global model on test data
def evaluate(model, dataloader, device):
    model.eval()
    preds, true_labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits
            predictions = torch.argmax(logits, dim=-1)
            preds.extend(predictions.cpu().numpy())
            true_labels.extend(batch['labels'].cpu().numpy())
    acc = accuracy_score(true_labels, preds)
    prec, rec, f1, _ = precision_recall_fscore_support(true_labels, preds, average='binary')
    return acc, prec, rec, f1

# Main federated training loop
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load dataset CSV
    df = pd.read_csv("prompt_injection_dataset.csv")
    # Encode labels: benign=0, malicious=1
    df['label_enc'] = df['label'].apply(lambda x: 0 if x == 'benign' else 1)

    # Split dataset into train + test sets
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label_enc'], random_state=42)

    # Simulate 3 clients by splitting train data
    clients_data = np.array_split(train_df, 3)

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    clients = []
    for i, client_df in enumerate(clients_data):
        dataset = PromptDataset(client_df['prompt'].tolist(), client_df['label_enc'].tolist(), tokenizer)
        client = Client(id=i+1, dataset=dataset, tokenizer=tokenizer, device=device)
        clients.append(client)

    # Global test dataset
    test_dataset = PromptDataset(test_df['prompt'].tolist(), test_df['label_enc'].tolist(), tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=8)

    global_model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2).to(device)

    rounds = 10
    local_epochs = 5

    for r in range(rounds):
        print(f"\n🌍 Round {r+1}")

        # Distribute global weights to clients
        global_weights = global_model.state_dict()
        for client in clients:
            client.set_weights(global_weights)

        # Clients train locally
        client_weights = []
        for client in clients:
            print(f"  👤 Client {client.id}")
            client.train(epochs=local_epochs)
            client_weights.append(client.get_weights())

        # Federated averaging
        avg_weights = federated_averaging(client_weights)

        # Update global model
        global_model.load_state_dict(avg_weights)

        # Evaluate global model
        acc, prec, rec, f1 = evaluate(global_model, test_loader, device)
        print(f"✅ Test Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

if __name__ == "__main__":
    main()
