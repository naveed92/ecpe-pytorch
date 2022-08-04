"""Basic torch encoder template"""

class Encoder(nn.Module):
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        pass
    
    def loss(self, x, y):
        pass
    
    def predict(self, x):
        pass
    
class SentEncoder(nn.Module):
    
    def __init__(self):
        super().__init__()
    
    def forward(self, x):
        pass
    
    def loss(self, x, y):
        pass
    
    def predict(self, x):
        pass