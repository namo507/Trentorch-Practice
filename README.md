# TrenTorch practice

Predict the shape of a result before running the tensor operation. Then check the values by hand. Choosing distinct numbers makes it easy to see which dimension the operation used.

This README contains an illustrative exercise and a proposed format for future solutions. There are no standalone solution files yet.

## Worked example · Which axis disappears?

Suppose two observations each have three features. We want one mean **per feature**, so the result should have three entries.

```text
              Feature A   Feature B   Feature C
Observation 1     1           2           3
Observation 2     5           8          15
```

```mermaid
flowchart TD
    A["Input shape 2 × 3"] --> B{"Which values should stay separate?"}
    B -->|Features| C["Average down each column"]
    B -->|Observations| D["Average across each row"]
    C --> E["Three means · 3, 5, 9"]
    D --> F["Two means · 2, 28/3"]
```

The first column averages to `(1 + 5) / 2 = 3`. The second and third give `5` and `9`. In PyTorch, reducing dimension 0 gives the three feature means. Keeping that dimension produces a row that can be subtracted from every observation.

```python
import torch

x = torch.tensor([[1., 2., 3.], [5., 8., 15.]])
means = x.mean(dim=0, keepdim=True)
centered = x - means

assert means.shape == (1, 3)
assert torch.equal(means, torch.tensor([[3., 5., 9.]]))
assert torch.allclose(centered.mean(dim=0), torch.zeros(3))
```

Run the snippet in a Python session with PyTorch installed. The final check captures the point of centering. Each feature should now average to zero.

## A format for the next problem

State the input and expected shape, work through a tiny example, write the tensor operation and check a property of its output. Try a single observation as an edge case. With `keepdim=True` the mean still has shape `(1, 3)` and the centered row contains three zeros.
