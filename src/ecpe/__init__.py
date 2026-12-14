"""Emotion-Cause Pair Extraction (ECPE) models, data loading and training in PyTorch.

Start with `ecpe.dataloader.EcpeDataloaderFactory`, which loads a corpus and builds
PyTorch data loaders for every model, then pick a model from `ecpe.models` and a trainer
from `ecpe.trainers`:

```python
import torch

from ecpe.dataloader import EcpeDataloaderFactory
from ecpe.models import E2E
from ecpe.trainers import End2EndTrainer

factory = EcpeDataloaderFactory(lang="en", data_dir="data")
train_loader, test_loader = factory.build_pair_dataloader_e2e(fold_id=1)

model = E2E(factory.emb_matrix, first="emotion")
optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
result = End2EndTrainer(model, optimizer).fit(train_loader, test_loader, epochs=15)
```

The corpora are fetched with `python -m ecpe.download` and whole experiments are run with
`python -m ecpe.train`. Installation, results and the evaluation protocol are described
in the [README](https://github.com/naveed92/ecpe-pytorch#readme).
"""

__version__ = "0.2.0"
