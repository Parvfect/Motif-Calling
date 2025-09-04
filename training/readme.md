🏋️ Training Instructions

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
