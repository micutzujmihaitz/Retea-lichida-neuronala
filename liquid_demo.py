# Demo-ul din ghidul „Building Your First Liquid Neural Network”, copiat NESCHIMBAT
# (pașii 1–6 din PDF). Nu modificați acest fișier: analiza geometrică din
# analiza_geometrica.py îl importă și se bazează pe faptul că rămâne identic cu ghidul.
import torch
import torch.nn as nn
import math

# Make results reproducible
torch.manual_seed(42)

# 1. Generate synthetic sensor data (sine wave + noise)
t = torch.linspace(0, 8 * math.pi, 400)
clean_wave = torch.sin(t)
noisy_wave = clean_wave + 0.08 * torch.randn_like(clean_wave)

# 2. Create input sequences (20 steps) and targets (the next step)
seq_len = 20
X, Y = [], []
for i in range(len(noisy_wave) - seq_len):
    X.append(noisy_wave[i : i + seq_len])
    Y.append(noisy_wave[i + seq_len])

# Shape: (num_samples, seq_len, 1) and (num_samples, 1)
X = torch.stack(X).unsqueeze(-1)
Y = torch.stack(Y).unsqueeze(-1)

# Split into training (80%) and testing (20%) sets
split = int(0.8 * len(X))
X_train, Y_train = X[:split], Y[:split]
X_test, Y_test = X[split:], Y[split:]


class LiquidCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # f(x, h): combines current input and previous memory
        self.ff = nn.Linear(input_size + hidden_size, hidden_size)
        # Learnable base time constant (tau) and target state (A)
        self.tau = nn.Parameter(torch.ones(hidden_size))
        self.A = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x, h, dt=0.1):
        # Concatenate input x and hidden state h
        combined = torch.cat([x, h], dim=-1)
        # Compute dynamic reactivity f(x, h) using tanh + sigmoid-like scaling
        f_xh = torch.sigmoid(self.ff(combined))

        # Ensure tau stays strictly positive
        tau = torch.nn.functional.softplus(self.tau) + 0.1

        # Compute dh/dt from the Liquid Time-Constant equation
        dh_dt = -(1.0 / tau + f_xh) * h + f_xh * self.A

        # Update hidden state using Euler's method
        h_new = h + dt * dh_dt
        return h_new


class LiquidNet(nn.Module):
    def __init__(self, input_size=1, hidden_size=16, output_size=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = LiquidCell(input_size, hidden_size)
        self.readout = nn.Linear(hidden_size, output_size)

    def forward(self, x_seq):
        batch_size, seq_len, _ = x_seq.size()
        # Start with an empty memory of zeros
        h = torch.zeros(batch_size, self.hidden_size)

        # Feed the sequence into the liquid cell one time step at a time
        for step in range(seq_len):
            h = self.cell(x_seq[:, step, :], h, dt=0.1)

        # Predict the next value from the final liquid memory
        return self.readout(h)


# Initialize model, loss function, and optimizer
model = LiquidNet(input_size=1, hidden_size=16, output_size=1)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# Training loop
epochs = 150
for epoch in range(1, epochs + 1):
    model.train()
    optimizer.zero_grad()                   # 1. Clear old gradients
    predictions = model(X_train)            # 2. Forward pass
    loss = criterion(predictions, Y_train)  # 3. Calculate error
    loss.backward()                         # 4. Backpropagation
    optimizer.step()                        # 5. Update weights

    if epoch % 30 == 0:
        print(f"Epoch {epoch:3d} | Training Loss: {loss.item():.5f}")

model.eval()
with torch.no_grad():
    test_preds = model(X_test)
    test_loss = criterion(test_preds, Y_test)

print(f"\nTest MSE Loss: {test_loss.item():.5f}")
print("Sample Predictions vs. Actual Values:")
for i in range(5):
    pred_val = test_preds[i].item()
    true_val = Y_test[i].item()
    print(f"  Step {i+1}: Predicted = {pred_val:+.3f} | Actual = {true_val:+.3f}")
