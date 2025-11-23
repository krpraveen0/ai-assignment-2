# Neural Architecture Search using Genetic Algorithm

This repository implements Neural Architecture Search (NAS) using Genetic Algorithm (GA) for CIFAR-10 dataset with two key modifications:

## Prerequisites

- Python 3.8 - 3.11
- PyTorch and torchvision
- macOS, Linux, or Windows

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
# On macOS/Linux:
source .venv/bin/activate

# On Windows:
.venv\Scripts\activate
```

### 2. Install Dependencies

**For CPU-only (recommended for M1/M2 Mac):**
```bash
pip install torch torchvision
```

**For NVIDIA GPU with CUDA 11.8:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**For NVIDIA GPU with CUDA 12.1:**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 3. Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Running the Assignment

### Execute NAS with Genetic Algorithm

```bash
python nas_run.py
```

This will:
- Download CIFAR-10 dataset (first run only)
- Initialize population of 6 CNN architectures
- Evolve for 3 generations using genetic algorithm
- Save results in `outputs/run_X/` directory

### Configuration

You can modify parameters in `nas_run.py`:

```python
ga = GeneticAlgorithm(
    population_size=6,   # Number of architectures per generation
    generations=3,       # Number of evolutionary generations
    mutation_rate=0.3,   # Probability of mutation
    crossover_rate=0.7   # Probability of crossover
)
```

For demo purposes (M2 Mac), we use:
- Training samples: 1000
- Validation samples: 200
- Epochs per architecture: 10

**For full-scale experiments on GPU:**
- Training samples: 50000 (full CIFAR-10)
- Validation samples: 10000
- Epochs per architecture: 100
- Population size: 20-50
- Generations: 10-20

## Output Files

After execution, results are saved in `outputs/run_X/`:

```
outputs/run_1/
├── nas_run.log          # Complete execution log with Q1A & Q1B outputs
├── generation_0.jsonl   # Population architectures (generation 0)
├── generation_1.jsonl   # Population architectures (generation 1)
├── generation_2.jsonl   # Population architectures (generation 2)
└── best_arch.pkl        # Best architecture found
```

### Log File Contents

The `nas_run.log` file contains:

**Q1A - Roulette-Wheel Selection:**
- Fitness scores for each architecture
- Adjusted fitness values (handles negative fitness)
- Selection probabilities (proportional to fitness)
- Cumulative probabilities

**Q1B - Weighted Fitness Function:**
- Convolutional layer parameters count
- Fully connected layer parameters count
- Weighted penalty calculation (λ_conv × Conv + λ_fc × FC)
- Final fitness score (Accuracy - Penalty)

## Project Structure

```
nas-ga-basic/
├── model_cnn.py              # CNN model builder
├── model_ga.py               # Genetic Algorithm (MODIFIED)
├── nas_run.py                # Main execution script
├── assignment_report.tex     # LaTeX report for submission
├── SUBMISSION_GUIDE.md       # Detailed submission instructions
├── README.md                 # This file
├── data/                     # CIFAR-10 dataset (auto-downloaded)
└── outputs/                  # Results directory
    └── run_X/
        ├── nas_run.log
        ├── generation_*.jsonl
        └── best_arch.pkl
```

## Expected Runtime

**On M2 Mac (CPU):**
- Per architecture evaluation: ~1-2 minutes
- Per generation (6 architectures): ~6-12 minutes
- Complete run (3 generations): ~20-40 minutes

**On GPU (NVIDIA with CUDA):**
- Per architecture evaluation: ~10-30 seconds
- Per generation (6 architectures): ~1-3 minutes
- Complete run (3 generations): ~3-10 minutes

## Troubleshooting

### Issue: CIFAR-10 download fails
```bash
# Manually download and extract to ./data/cifar-10-batches-py/
```

### Issue: Out of memory
```bash
# Reduce batch size in nas_run.py:
train_loader = DataLoader(train_subset, batch_size=128, shuffle=True)
val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)
```

### Issue: Process killed on M1/M2 Mac
```bash
# Reduce training samples:
train_subset = Subset(trainset, range(500))
val_subset = Subset(valset, range(100))
```


## References

- StackOverflow: [Roulette Wheel Selection Algorithm](https://stackoverflow.com/questions/298301/roulette-wheel-selection-algorithm)
- Python `random.choices()` documentation
- PyTorch CNN tutorial

## License

MIT License

## Authors

Praveen Kumar - g25ait1119

## Acknowledgments

This implementation demonstrates Neural Architecture Search concepts for educational demonstraction as proof of concept in one of our subject at IITJ PGDAI course. The code uses reduced dataset sizes and simplified configurations for faster execution on consumer hardware. Also initial code for this repo was taken from the https://github.com/ayan-cs/nas-ga-basic .
