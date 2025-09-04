## 🏋️ Training Instructions

The **motif caller** is trained on pickle files, with the input (`x`) and output (`y`) column names defined in `training_loop.py` (inside the `main` function).

- **Input (`x`):** Squiggle data (list of floats).  
- **Output (`y`):** List of integers corresponding to motif numbers (starting from 1).  

A **sample dataset** is included in the repository.  
- The column `Spacer_Sequence` serves as the `y` output that the model learns to predict.

### 🔧 Running Training
Use `process.py` to launch and configure training.  
You can view all available parameters with:


```bash
python process.py --help
```

### Notes
1. When running with different size motifs, the downsampling factors in nn.py (the stride of the convolutional layers) will need to be adjusted accordingly.
2. For using a different motif library, the n_classes that the model outputs will have to be appropiately changed to reflect the right training scenario - https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html
