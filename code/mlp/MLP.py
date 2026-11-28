import torch

class MLP(torch.nn.Module): 
    # normalizer
    # 2 hidden layers @ 256 neurons each
    # output layer @ 1 neuron
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.normalizer = torch.nn.BatchNorm1d(input_size)
        self.fc1 = torch.nn.Linear(input_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, hidden_size)
        self.fc3 = torch.nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.normalizer(x)
        x = torch.nn.functional.relu(self.fc1(x))
        x = torch.nn.functional.relu(self.fc2(x))
        x = self.fc3(x)
        return x
    
    def predict(self, x):
        with torch.no_grad():
            return self.forward(x)
        
    def save(self, filename):
        torch.save(self.state_dict(), filename)

    def load(self, filename):
        self.load_state_dict(torch.load(filename))

    def train(self, x, y, epochs, learning_rate):
        # also keep the training loss
        self.training_loss = []
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        self.criterion = torch.nn.MSELoss()
        for epoch in range(epochs):
            y_pred = self.forward(x)
            loss = self.criterion(y_pred, y)
            self.training_loss.append(loss.item())
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            if epoch % 10 == 0:
                print('Epoch ', epoch, ' loss ', loss.item())

    def test(self, x, y):
        with torch.no_grad():
            y_pred = self.forward(x)
            loss = self.criterion(y_pred, y)
            return loss.item()

