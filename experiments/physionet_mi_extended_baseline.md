# EEGMamba: Extended PhysioNet-MI Baseline Experiment

**Researcher:** Chotan Sharma
**Institution:** Grand Valley State University
**Computational environment:** Clipper HPC
**Experiment date:** December 20-21, 2026
**Baseline training job:** 862447
**Repository branch:** quick-example-fix

## 1. Research Objectives

The objective of this experiment is to establish an extended
50-epoch EEGMamba training baseline for cross-subject motor
imagery classification using the PhysioNet-MI dataset.

This experiment extends the earlier four-epoch reproducibility
investigation by evaluating training behavior over a longer
training schedule.

The primary research objectives are:

1. Establish a verified 50-epoch baseline using the existing
   EEGMamba architecture and classification head.
2. Examine training convergence and validation performance.
3. Identify the best validation epoch using Cohen's kappa.
4. Verify model, optimizer, scheduler, training history,
   and random number generator checkpoint structures.
5. Investigate unexpected checkpoint verification failures
   using source-code analysis and independent experiments.
6. Preserve experimental evidence through SHA-256 fingerprints.
7. Establish a reference baseline for future experiments
   involving lightweight classification heads and
   data-efficient transfer learning.

The experiment uses the existing EEGMamba implementation.
No new model architecture is proposed or evaluated in this
baseline experiment.

The final test evaluation was intentionally skipped.
Consequently, the reported performance represents validation
results rather than independent test-set performance.

This experiment is an independent implementation and
evaluation of EEGMamba. It does not establish exact
reproduction of the original published results.

## 2. Dataset Acquisition and Preparation

### 2.1 Original Dataset Availability Problem

The EEGMamba repository provides model implementation,
training procedures, and dataset preprocessing code.
However, the actual PhysioNet-MI dataset was not included
in the repository.

The original implementation also contains dataset paths
specific to the original developers' computing environment.
These paths were not available on the GVSU Clipper HPC system.

Therefore, the original implementation could not directly
access the required dataset in our computing environment.

### 2.2 Independent Dataset Acquisition

To resolve this problem, the EEG Motor Movement/Imagery
Database (EEGMMIDB), version 1.0.0, was independently
downloaded from the official PhysioNet repository.

Official dataset source:

https://physionet.org/content/eegmmidb/1.0.0/

The dataset contains EEG recordings from 109 subjects
using 64 EEG channels.

For motor imagery classification, six recording runs
were selected from each subject:

- Run 04
- Run 06
- Run 08
- Run 10
- Run 12
- Run 14

This resulted in 654 selected EDF recording files.

The selected recordings represent four motor imagery
classes:

- Left fist imagery
- Right fist imagery
- Both fists imagery
- Both feet imagery

### 2.3 Dataset Storage on Clipper HPC

Raw dataset directory:

    /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/raw/

Processed dataset directory:

    /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/processed/

The approximate storage requirements were:

| Dataset component | Storage |
|---|---:|
| Selected raw EEG recordings | 1.6 GB |
| Processed LMDB dataset | 3.8 GB |

The dataset was stored separately from the EEGMamba
Git repository to avoid uploading large research data
files to GitHub.

### 2.4 Dataset Preprocessing

The existing EEGMamba preprocessing implementation was
adapted to the Clipper computing environment.

The adapted preprocessing script is:

    preprocessing/preprocessing_for_finetuning/preprocessing_physio_clipper.py

The preprocessing procedure includes:

1. Reading the selected EDF recordings.
2. Standardizing EEG channel ordering.
3. Applying the existing channel interpolation procedure.
4. Applying average EEG referencing.
5. Applying a 0.3 Hz high-pass filter.
6. Applying a 60 Hz notch filter.
7. Resampling EEG recordings to 200 Hz.
8. Extracting four-second motor imagery segments.
9. Converting EEG signal values to microvolts.
10. Reshaping each sample into a model-compatible format.
11. Assigning the corresponding motor imagery class labels.
12. Storing processed samples in an LMDB database.

The final input shape for each EEG sample is:

    (64, 4, 200)

This represents:

- 64 EEG channels.
- Four one-second temporal patches per channel.
- 200 signal values per temporal patch.

Each sample therefore contains 51,200 EEG signal values.

### 2.5 Subject-Level Dataset Partitioning

The processed dataset was divided into training,
validation, and test partitions using separate subjects.

| Partition | Subject IDs | Subjects | Samples |
|---|---|---:|---:|
| Training | S001-S070 | 70 | 6300 |
| Validation | S071-S089 | 19 | 1734 |
| Test | S090-S109 | 20 | 1803 |
| Total | S001-S109 | 109 | 9837 |

No subject appears in more than one partition.

This subject-level separation is important because EEG
signals vary considerably between individuals. Evaluating
the model using different subjects helps investigate
cross-subject generalization.

### 2.6 Class Distribution

The processed dataset contains the following class counts:

| Partition | Class 0 | Class 1 | Class 2 | Class 3 | Total |
|---|---:|---:|---:|---:|---:|
| Training | 1593 | 1557 | 1581 | 1569 | 6300 |
| Validation | 435 | 432 | 434 | 433 | 1734 |
| Test | 451 | 449 | 450 | 453 | 1803 |
| Total | 2479 | 2438 | 2465 | 2455 | 9837 |

The class distribution is approximately balanced across
all three partitions.

### 2.7 Dataset Preparation Audit

The dataset preparation investigation identified 9838
candidate motor imagery annotations.

The final processed dataset contains 9837 samples.

One candidate segment from subject S104, recording R08,
could not provide the complete required four-second
window because the recording ended before the requested
segment was complete.

This accounts for the observed difference of one sample
according to the preprocessing investigation.

The processed dataset was also checked for:

- Subject-level partition separation.
- Duplicate sample keys.
- LMDB sample readability.
- Expected sample dimensions.
- Class distribution consistency.

### 2.8 Integration with EEGMamba

The adapted dataset loading implementation is:

    datasets/physio_dataset_clipper.py

The dataset loader was modified to address repeated
LMDB environment opening in the local software environment.

The processed dataset is supplied to the training
implementation through the datasets_dir argument.

The extended baseline experiment uses:

    finetune_main_clipper.py

The training implementation therefore accesses our
locally prepared PhysioNet-MI dataset rather than
the original developers' environment-specific paths.

### 2.9 Research Interpretation and Limitations

The independently downloaded dataset is the publicly
available PhysioNet EEG Motor Movement/Imagery Database.

However, our processed dataset was generated locally.
It is not a copy of the original developers' processed
dataset files.

Identical preprocessing outputs, subject partitions,
and experimental conditions relative to the original
published research have not been independently established.

Consequently, this experiment should be described as
an independent EEGMamba implementation and evaluation
using PhysioNet-MI, rather than an exact reproduction
of the original published experimental results.

The test partition was prepared but was not evaluated
during this extended baseline training experiment.

## 3. Experimental Configuration

### 3.1 Experiment Identification

| Parameter | Value |
|---|---|
| Experiment | Extended 50-epoch baseline |
| Training job ID | 862447 |
| Training date | December 20, 2026 |
| Dataset | PhysioNet-MI |
| Task | Four-class motor imagery classification |
| Training script | finetune_main_clipper.py |
| Slurm script | train_physio_baseline.slurm |
| Git branch | quick-example-fix |
| Git commit | 71ab90984f3795500e539781f8f478ad51346057 |

The experiment was initialized as a fresh training run
using pretrained EEGMamba backbone weights.

It was not resumed from any of the earlier four-epoch
reproducibility experiments.

### 3.2 Training Hyperparameters

| Hyperparameter | Value |
|---|---:|
| Random seed | 3407 |
| Training epochs | 50 |
| Batch size | 32 |
| Number of classes | 4 |
| Backbone initial learning rate | 0.0001 |
| Classifier initial learning rate | 0.0005 |
| Minimum learning rate | 0.000001 |
| Weight decay | 0.05 |
| Gradient clipping threshold | 1.0 |
| Dropout | 0.1 |
| Label smoothing | 0.1 |
| Data loader workers | 0 |
| Training batches per epoch | 197 |
| Validation batches per epoch | 55 |
| Optimizer | AdamW |
| Learning rate scheduler | CosineAnnealingLR |
| Classifier | all_patch_reps |

### 3.3 Pretrained Model Configuration

The pretrained foundation model weights were loaded from:

    pretrained_weights/pretrained_weights.pth

The following configuration settings were used:

| Setting | Value |
|---|---|
| use_pretrained_weights | True |
| frozen | False |
| multi_lr | True |
| skip_test | True |
| resume | None |
| stop_after_epoch | None |
| cuda | 0 |

The backbone was not frozen. The training configuration
therefore permitted full backbone fine-tuning.

The classification head was initialized as part of the
downstream classification model.

The multi_lr setting assigns different initial learning
rates to the backbone and classification head.

### 3.4 Optimization Strategy

The AdamW optimizer contains two parameter groups:

| Parameter group | Initial learning rate | Weight decay |
|---|---:|---:|
| Backbone | 0.0001 | 0.05 |
| Classification head | 0.0005 | 0.05 |

The classification head uses an initial learning rate
five times greater than that of the pretrained backbone.

This configuration allows the newly initialized
classification head to adapt at a higher learning rate
while fine-tuning the pretrained backbone at a lower
learning rate.

The training objective uses cross-entropy loss with
label smoothing of 0.1.

Gradient clipping is applied with a maximum gradient
norm of 1.0.

### 3.5 Learning Rate Scheduling

The learning rate scheduler uses cosine annealing.

The scheduler is updated after each optimizer update,
rather than only once per training epoch.

The expected total number of optimizer updates is:

    50 epochs x 197 batches = 9850 updates

The scheduler configuration is:

| Scheduler parameter | Value |
|---|---:|
| T_max | 9850 |
| eta_min | 0.000001 |
| Backbone initial learning rate | 0.0001 |
| Classifier initial learning rate | 0.0005 |

Both parameter groups reach the minimum learning rate
of 0.000001 at the end of the configured training schedule.

### 3.6 Validation and Best-Model Selection

Validation was performed after every training epoch.

The recorded validation metrics include:

- Balanced accuracy.
- Cohen's kappa.
- Weighted F1 score.
- Confusion matrix for model evaluation.

Cohen's kappa is the primary metric used to select
the best model checkpoint.

The best-model checkpoint is updated when the current
validation kappa exceeds the previously recorded best
validation kappa, with the first evaluated model
establishing the initial reference.

Training continues for the full 50 epochs regardless
of when the best validation performance occurs.

No early stopping procedure was used.

### 3.7 Checkpoint and Metrics Storage

The experiment output directory is:

    checkpoints/physio_baseline_862447/

The training procedure maintains three primary artifacts:

| Artifact | Purpose |
|---|---|
| best_model.pth | Best model selected using validation kappa |
| latest_checkpoint.pth | Latest complete training checkpoint |
| training_metrics.csv | Recorded epoch-level training metrics |

The latest checkpoint includes model weights, optimizer
state, scheduler state, best-model information, training
configuration, metrics history, and RNG states.

The final test evaluation was skipped to avoid using
test performance for baseline model selection.

### 3.8 Random Seed and Reproducibility

The configured random seed is 3407.

The training implementation initializes random number
generators for Python, NumPy, PyTorch, and CUDA.

However, setting random seeds does not guarantee
bitwise-identical GPU training results.

The earlier four-epoch reproducibility investigation
identified numerical differences between independently
executed training runs despite matching recorded
validation metrics.

The current extended baseline uses one random seed
and one training execution.

Therefore, this experiment establishes a verified
reference baseline but does not quantify variability
across independent training runs or random seeds.

## 4. Model Architecture and Parameter Distribution

### 4.1 Existing EEGMamba Architecture

The extended baseline uses the existing EEGMamba
downstream classification architecture.

The relevant model implementation files are:

    models/eegmamba.py
    models/model_for_physio.py

The downstream model consists of two major components:

1. A pretrained EEGMamba backbone.
2. A task-specific motor imagery classification head.

The backbone extracts EEG representations, while the
classification head converts these representations
into four-class prediction logits.

No architectural modifications were introduced during
the extended baseline experiment.

### 4.2 Backbone Configuration

The downstream EEGMamba backbone uses the following
architecture settings:

| Architecture parameter | Value |
|---|---:|
| Input dimension | 200 |
| Output dimension | 200 |
| Model dimension | 200 |
| Feedforward dimension | 800 |
| Configured sequence length | 30 |
| Number of encoder layers | 12 |
| Configured attention heads | 8 |
| Mamba implementation | Mamba2 |
| Mamba head dimension | 50 |
| State dimension | 64 |

These values describe the existing model configuration.
They do not imply that every configured argument is
actively used by the Mamba encoder.

The backbone processes EEG patches using temporal
and spectral representations, positional information,
and the Mamba-based encoder.

The original backbone output projection is replaced
with an identity operation in the downstream model.

### 4.3 Input and Feature Representation

Each processed EEG sample has the following shape:

    (64, 4, 200)

For a batch containing B samples, the input shape is:

    (B, 64, 4, 200)

The patch embedding produces a 200-dimensional
representation for each channel-time patch.

The 64 EEG channels and four temporal patches produce:

    64 x 4 = 256 patch representations

The encoder processes the flattened channel-time
sequence of 256 patch representations.

The downstream backbone output is organized as:

    (B, 64, 4, 200)

The classification head flattens these representations:

    64 x 4 x 200 = 51200 features

### 4.4 Existing Baseline Classification Head

The selected classifier is:

    all_patch_reps

The classifier contains the following operations:

1. Flatten the channel-time patch representations.
2. Linear transformation from 51200 to 800 features.
3. ELU activation.
4. Dropout with probability 0.1.
5. Linear transformation from 800 to 200 features.
6. ELU activation.
7. Dropout with probability 0.1.
8. Linear transformation from 200 to 4 output logits.

The classifier therefore has three linear layers.

### 4.5 Classification Head Parameter Calculation

For a fully connected linear layer, the parameter
count includes both weights and biases.

The parameter count is calculated as:

    Parameters = input_features x output_features
                 + output_features

| Linear layer | Weight parameters | Bias parameters | Total |
|---|---:|---:|---:|
| 51200 to 800 | 40960000 | 800 | 40960800 |
| 800 to 200 | 160000 | 200 | 160200 |
| 200 to 4 | 800 | 4 | 804 |
| Total | 41120800 | 1004 | 41121804 |

The ELU activation, dropout, and flattening operations
do not introduce trainable parameters.

The classification head therefore contains
41,121,804 parameters.

### 4.6 Complete Model Parameter Distribution

The baseline checkpoint contains 121 model state
tensors with a total of 44,399,047 scalar values.

The model parameter distribution is:

| Model component | Parameter count | Percentage |
|---|---:|---:|
| EEGMamba backbone | 3277243 | 7.38% |
| Classification head | 41121804 | 92.62% |
| Complete model | 44399047 | 100.00% |

The classification head contains approximately
12.55 times as many parameters as the backbone.

The first classifier weight tensor alone contains:

    51200 x 800 = 40960000 parameters

This single weight tensor represents approximately
92.25% of the complete downstream model parameters.

### 4.7 Parameter Tensor Distribution

The independent optimizer mapping investigation
identified the following parameter tensor distribution:

| Model component | Registered tensors | Initialized optimizer states |
|---|---:|---:|
| Backbone | 115 | 114 |
| Classification head | 6 | 6 |
| Total | 121 | 120 |

One registered backbone parameter does not have an
initialized AdamW optimizer state:

    backbone.patch_embedding.mask_encoding

This parameter contains 200 scalar values.

The missing optimizer state is investigated in detail
in the later checkpoint verification sections.

The registered parameter count should not be confused
with the number of parameters actively receiving
gradients during downstream classification.

### 4.8 Existing Alternative Classification Heads

The existing downstream model implementation already
provides four classifier configurations.

Their parameter counts can be calculated directly
from the corresponding layer dimensions.

| Existing classifier | Classifier parameters | Total model parameters |
|---|---:|---:|
| all_patch_reps | 41121804 | 44399047 |
| all_patch_reps_twolayer | 10241004 | 13518247 |
| all_patch_reps_onelayer | 204804 | 3482047 |
| avgpooling_patch_reps | 804 | 3278047 |

These alternative classifiers are already present
in the existing EEGMamba implementation.

They are not newly proposed architectures.

The alternative parameter counts are analytical
calculations based on the existing source code.
They have not yet been independently verified by
instantiating and training each alternative model.

Only the all_patch_reps classifier was evaluated
in this extended baseline experiment.

### 4.9 Research Motivation for Lightweight Classifiers

The parameter distribution demonstrates that most
downstream model parameters belong to the classifier
rather than the pretrained EEGMamba backbone.

This observation motivates further investigation of
more parameter-efficient classification strategies.

Potential research questions include:

1. Can a smaller classification head preserve or
   improve cross-subject validation performance?
2. Can classifier parameter reduction decrease
   training memory and computational requirements?
3. Does a smaller classifier improve generalization
   when fewer training subjects are available?
4. Can temporal or spatial feature aggregation
   preserve useful EEG information without flattening
   every channel-time representation?

The existing alternative classification heads should
be evaluated before proposing a new architecture.

This comparison will help establish whether a new
classification design provides benefits beyond
the alternatives already available in EEGMamba.

### 4.10 Architecture Analysis Limitations

A large classification head does not independently
prove that the model is overfitting.

Parameter count alone does not establish training
speed, GPU memory consumption, or classification
performance.

The earlier reproducibility investigation identified
larger numerical weight differences in the classifier
than in the backbone. However, this observation does
not establish that classifier size caused those
differences.

Controlled experiments are required to determine
the relationship between classifier architecture,
parameter efficiency, reproducibility, and
cross-subject generalization.

No architectural novelty or performance improvement
is claimed at this stage.

## 5. Computational Environment

### 5.1 High-Performance Computing Platform

The extended baseline experiment was conducted on
the Grand Valley State University Clipper HPC system.

The experiment used the Slurm workload manager to
request computational resources and execute training
on an allocated GPU compute node.

The training job was submitted using:

    train_physio_baseline.slurm

The repository directory was:

    /mnt/projects/duant_project/chotan_project/EEGMamba

The Conda environment directory was:

    /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

### 5.2 GPU Hardware Configuration

The training job executed on compute node g050.

The GPU configuration recorded in the training log was:

| Hardware parameter | Value |
|---|---|
| Compute node | g050 |
| GPU model | NVIDIA H100 NVL |
| Allocated GPUs | 1 |
| Reported GPU memory capacity | 95830 MiB |
| Approximate GPU memory capacity | 93.58 GiB |
| NVIDIA driver version | 610.43.02 |
| Driver-reported CUDA version | 13.3 |
| MIG mode | Disabled |

The reported GPU memory capacity represents the
available device capacity, not the peak GPU memory
consumed during training.

### 5.3 Software Environment

The following software versions were recorded in
the baseline training log:

| Software component | Version |
|---|---|
| Miniconda module | miniconda3/25.5.1 |
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu118 |
| mamba-ssm | 2.3.2.post1 |
| causal-conv1d | 1.6.2.post1 |

The PyTorch version suffix cu118 indicates a
PyTorch build targeting CUDA 11.8.

The CUDA version reported by nvidia-smi describes
the CUDA compatibility supported by the installed
NVIDIA driver.

These two version numbers describe different
components of the computing environment and
should not be interpreted as contradictory.

### 5.4 Slurm Resource Allocation

The baseline training job requested the following
computational resources:

| Resource | Requested allocation |
|---|---|
| Slurm account | duant |
| Partition | short-gpu |
| Compute nodes | 1 |
| Tasks | 1 |
| CPU cores per task | 4 |
| GPU resource | gpu:nvidia_h100_nvl:1 |
| Host memory | 32 GiB |
| Maximum execution time | 1 hour |

The training job ID was 862447.

The Slurm output log was stored at:

    logs/physio-baseline-862447.out

### 5.5 Actual Training Resource Consumption

The Slurm accounting results reported:

| Execution parameter | Observed result |
|---|---|
| Job ID | 862447 |
| Job state | COMPLETED |
| Exit code | 0:0 |
| Allocated node | g050 |
| Elapsed time | 00:20:31 |
| Batch MaxRSS | 7402960 KiB |
| Approximate batch MaxRSS | 7.06 GiB |
| Requested host memory | 32 GiB |
| Requested wall time | 60 minutes |

The job completed successfully without exceeding
the requested execution time or host memory allocation.

The elapsed time was 1231 seconds.

The proportion of requested wall time used was:

    1231 / 3600 x 100 = 34.19 percent

The approximate ratio of batch MaxRSS to requested
host memory was:

    7.06 / 32 x 100 = 22.06 percent

MaxRSS represents the maximum resident set size
reported by Slurm for the batch step.

It is a host memory measurement and must not be
interpreted as GPU memory consumption.

### 5.6 Training Execution Timeline

The training log recorded the following timestamps:

| Event | Local cluster time |
|---|---|
| Training job started | Dec 20, 2026, 10:55:39 EST |
| Training job finished | Dec 20, 2026, 11:16:07 EST |

The difference between these timestamps is
20 minutes and 28 seconds.

Slurm accounting reported a total elapsed time
of 20 minutes and 31 seconds.

The two measurements have different reporting
boundaries and differ by approximately three seconds.

The first training epoch required approximately
52.84 seconds.

Subsequent epochs generally required approximately
21 seconds each.

The first epoch was substantially slower than
later epochs. Initialization and warm-up overhead
are possible explanations, but their individual
contributions were not measured.

### 5.7 Generated Artifact Storage

The completed baseline experiment generated
the following persistent training artifacts:

| Artifact | Approximate size |
|---|---:|
| best_model.pth | 170 MiB |
| latest_checkpoint.pth | 678 MiB |
| training_metrics.csv | 7.4 KiB |
| Total reported directory size | 848 MiB |

The latest checkpoint is larger than the standalone
best-model checkpoint because it stores additional
training information, including:

- Final model weights.
- Embedded best-model weights.
- AdamW optimizer states.
- Scheduler state.
- Training configuration.
- Metrics history.
- Random number generator states.

The checkpoint implementation uses temporary files
and atomic replacement when saving artifacts.

Temporary checkpoint creation can increase peak
storage requirements beyond the final persistent
artifact size.

No temporary checkpoint files remained after
successful completion and verification.

### 5.8 Computational Measurement Limitations

The recorded execution time and host memory
consumption describe one baseline training run.

The experiment did not systematically measure:

- Peak GPU memory consumption.
- GPU utilization throughout training.
- GPU energy consumption.
- Floating-point operation counts.
- Inference latency.
- Runtime variability across repeated executions.

Consequently, the current computational measurements
provide an initial reference rather than a complete
performance benchmark.

Future classifier comparison experiments should use
consistent hardware, software, and resource settings
and collect comparable computational measurements.

Resource efficiency improvements must be established
through controlled measurements rather than inferred
solely from parameter counts.

## 6. Training and Validation Results

### 6.1 Training Completion

The extended baseline training experiment successfully
completed all 50 configured training epochs.

| Training completion parameter | Result |
|---|---:|
| Configured epochs | 50 |
| Completed epochs | 50 |
| Training batches per epoch | 197 |
| Validation batches per epoch | 55 |
| Total optimizer updates | 9850 |
| Total scheduler updates | 9850 |
| Recorded epoch history entries | 50 |
| Slurm exit code | 0:0 |

The final checkpoint and metrics CSV both contain
the complete 50-epoch training history.

The final test evaluation was intentionally skipped.

### 6.2 Evaluation Metrics

Three primary metrics were used to evaluate
validation performance:

1. Balanced accuracy.
2. Cohen's kappa.
3. Weighted F1 score.

Balanced accuracy calculates the average recall
across all four motor imagery classes.

Cohen's kappa measures classification agreement
while accounting for agreement expected by chance.

Weighted F1 combines class-level precision and
recall while weighting each class according to
its number of validation samples.

Cohen's kappa was used as the primary criterion
for selecting the best model.

### 6.3 Best Validation Performance

The best validation performance occurred at epoch 11.

| Metric | Best recorded value |
|---|---:|
| Best epoch | 11 |
| Training loss | 0.3541116416454315 |
| Validation balanced accuracy | 0.5466673021542333 |
| Validation Cohen's kappa | 0.3956050096185315 |
| Validation weighted F1 | 0.546715991502862 |

The best validation balanced accuracy was
approximately 54.67 percent.

The best validation weighted F1 was approximately
54.67 percent.

All three recorded validation metrics achieved
their maximum values at epoch 11 in this run.

The corresponding model weights were preserved in:

    checkpoints/physio_baseline_862447/best_model.pth

### 6.4 Final Epoch Performance

The final training epoch was epoch 50.

| Metric | Final recorded value |
|---|---:|
| Final epoch | 50 |
| Training loss | 0.350046306848526 |
| Validation balanced accuracy | 0.5363226400533859 |
| Validation Cohen's kappa | 0.3817795296750137 |
| Validation weighted F1 | 0.5352134719152323 |
| Backbone learning rate | 0.000001 |
| Classifier learning rate | 0.000001 |

The final model and complete training state were
preserved in:

    checkpoints/physio_baseline_862447/latest_checkpoint.pth

The final model is distinct from the best model
selected at epoch 11.

### 6.5 Selected Epoch Comparison

The following table summarizes selected epochs
from the recorded training history.

| Epoch | Training loss | Balanced accuracy | Kappa | Weighted F1 |
|---:|---:|---:|---:|---:|
| 1 | 1.23687315 | 0.53914010 | 0.38558141 | 0.53985900 |
| 8 | 0.36248454 | 0.54209898 | 0.38947696 | 0.54149743 |
| 11 | 0.35411164 | 0.54666730 | 0.39560501 | 0.54671599 |
| 50 | 0.35004631 | 0.53632264 | 0.38177953 | 0.53521347 |

The values in this comparison table are rounded
for readability.

The complete numerical history is preserved in
training_metrics.csv.

New best-model checkpoints were selected at
epochs 1, 8, and 11.

No subsequent epoch exceeded the validation kappa
recorded at epoch 11.

### 6.6 Best Versus Final Model Comparison

| Metric | Best epoch 11 | Final epoch 50 | Final minus best |
|---|---:|---:|---:|
| Training loss | 0.35411164 | 0.35004631 | -0.00406533 |
| Balanced accuracy | 0.54666730 | 0.53632264 | -0.01034466 |
| Cohen's kappa | 0.39560501 | 0.38177953 | -0.01382548 |
| Weighted F1 | 0.54671599 | 0.53521347 | -0.01150252 |

The final balanced accuracy was approximately
1.03 percentage points lower than the best
validation balanced accuracy.

The final model achieved a lower training loss
but also lower validation performance than
the best model.

This observation demonstrates the importance
of preserving the best validation checkpoint
rather than automatically selecting the final
training epoch.

### 6.7 Best Validation Confusion Matrix

The confusion matrix recorded at epoch 11 was:

| Actual / Predicted | Class 0 | Class 1 | Class 2 | Class 3 |
|---|---:|---:|---:|---:|
| Class 0 | 258 | 49 | 64 | 64 |
| Class 1 | 45 | 230 | 87 | 70 |
| Class 2 | 80 | 68 | 225 | 61 |
| Class 3 | 59 | 70 | 69 | 235 |

Rows represent actual class labels.

Columns represent predicted class labels.

The diagonal elements represent correctly
classified validation samples.

The total number of correctly classified
validation samples was:

    258 + 230 + 225 + 235 = 948

The total validation sample count was 1734.

The ordinary classification accuracy calculated
from this confusion matrix is:

    948 / 1734 x 100 = approximately 54.67 percent

Ordinary accuracy and balanced accuracy are
different metrics, although their values are
very similar for this approximately balanced
validation dataset.

### 6.8 Class-Level Recall at the Best Epoch

Class-level recall is calculated by dividing
the number of correctly classified samples
for a class by the total number of actual
samples belonging to that class.

| Class | Correct predictions | Actual samples | Recall |
|---|---:|---:|---:|
| Class 0 | 258 | 435 | 59.31% |
| Class 1 | 230 | 432 | 53.24% |
| Class 2 | 225 | 434 | 51.84% |
| Class 3 | 235 | 433 | 54.27% |

Class 0 achieved the highest recall.

Class 2 achieved the lowest recall.

These results indicate differences in classification
performance across the four motor imagery classes.

The causes of these differences have not yet
been independently investigated.

### 6.9 Final Epoch Confusion Matrix

The confusion matrix recorded at epoch 50 was:

| Actual / Predicted | Class 0 | Class 1 | Class 2 | Class 3 |
|---|---:|---:|---:|---:|
| Class 0 | 259 | 46 | 54 | 76 |
| Class 1 | 49 | 238 | 67 | 78 |
| Class 2 | 87 | 77 | 195 | 75 |
| Class 3 | 61 | 73 | 61 | 238 |

The total number of correctly classified
validation samples was:

    259 + 238 + 195 + 238 = 930

Compared with epoch 11, the final model correctly
classified 18 fewer validation samples overall.

This is a net difference in correct predictions.
It does not establish which individual samples
changed their predicted labels.

### 6.10 Comparison with Earlier Four-Epoch Experiments

The earlier reproducibility investigation evaluated
three training executions using a four-epoch
training configuration.

All three executions achieved the same recorded
best validation metrics at epoch 3.

| Metric | Earlier four-epoch baseline | Extended baseline |
|---|---:|---:|
| Best epoch | 3 | 11 |
| Balanced accuracy | 0.54030043 | 0.54666730 |
| Cohen's kappa | 0.38714384 | 0.39560501 |
| Weighted F1 | 0.53877765 | 0.54671599 |

The extended baseline achieved approximately
0.64 percentage points higher best validation
balanced accuracy.

The absolute improvement in validation kappa
was approximately 0.00846.

The absolute improvement in weighted F1
was approximately 0.00794.

However, the four-epoch and 50-epoch experiments
used different total cosine annealing schedules.

Therefore, this comparison does not isolate
training duration as the sole cause of the
observed performance differences.

### 6.11 Interpretation and Evaluation Limitations

The extended baseline establishes a recorded
reference performance for the existing EEGMamba
all_patch_reps classifier.

The results indicate that the highest validation
performance occurred before the end of the
configured training schedule.

The results do not establish statistical
significance or expected performance across
different random seeds.

The validation dataset was repeatedly evaluated
during training and used for best-model selection.

Consequently, the best validation metrics must
not be presented as independent test performance.

The test partition was not evaluated during
this extended baseline experiment.

The earlier smoke-test investigation did evaluate
the test partition. Therefore, the test partition
should not be described as completely untouched
throughout the entire research project.

Future controlled experiments are required to
evaluate performance variability, classifier
efficiency, and cross-subject generalization.

## 7. Training Convergence Analysis

### 7.1 Observed Training Loss Reduction

The extended baseline experiment demonstrated a
substantial reduction in the recorded training loss.

| Epoch | Training loss |
|---:|---:|
| 1 | 1.2368731498718262 |
| 8 | 0.36248454451560974 |
| 11 | 0.3541116416454315 |
| 47 | 0.3500291109085083 |
| 50 | 0.350046306848526 |

The lowest recorded training loss occurred at
epoch 47.

The percentage reduction in training loss between
epoch 1 and epoch 50 is approximately:

    (1.23687315 - 0.35004631) / 1.23687315
    x 100 = 71.70 percent

The training loss decreased substantially during
the early training period and approached a relatively
stable value during later epochs.

This observation motivates an examination of the
training objective and its theoretical lower bound.

### 7.2 Cross-Entropy Loss with Label Smoothing

The training configuration uses cross-entropy loss
with label smoothing of 0.1.

Without label smoothing, the target probability
distribution for an example belonging to class 0
would be:

    [1.0, 0.0, 0.0, 0.0]

Label smoothing modifies this target distribution
by combining the original one-hot target with a
uniform probability distribution.

For PyTorch cross-entropy label smoothing:

    q = (1 - epsilon) * y + epsilon / K

where:

- q is the smoothed target probability distribution.
- y is the original one-hot target distribution.
- epsilon is the label smoothing coefficient.
- K is the number of classes.

The current experiment uses:

    epsilon = 0.1
    K = 4

The target probability for the correct class is:

    (1 - 0.1) + 0.1 / 4 = 0.925

The target probability for each incorrect class is:

    0.1 / 4 = 0.025

The resulting smoothed target distribution for
an example belonging to class 0 is:

    [0.925, 0.025, 0.025, 0.025]

The probabilities sum to one.

Label smoothing discourages the model from assigning
all predicted probability to a single class.

### 7.3 Theoretical Minimum Cross-Entropy Loss

Cross-entropy between a target probability
distribution q and a predicted distribution p
is defined as:

    H(q, p) = -sum(q_i * ln(p_i))

For a fixed target distribution, the minimum
cross-entropy occurs when the predicted distribution
matches the target distribution.

The minimum is therefore the entropy of the
smoothed target distribution:

    H(q) = -sum(q_i * ln(q_i))

For the current four-class configuration:

    H(q) = -(0.925 * ln(0.925)
             + 3 * 0.025 * ln(0.025))

The theoretical minimum is approximately:

    0.34878038491802865

This calculation assumes standard unweighted
cross-entropy with the configured label smoothing.

Consequently, the theoretical minimum training
loss is not zero under this training objective.

### 7.4 Observed Loss Versus Theoretical Minimum

| Reference | Cross-entropy loss |
|---|---:|
| Theoretical minimum | 0.34878038491802865 |
| Epoch 1 | 1.2368731498718262 |
| Epoch 11 | 0.3541116416454315 |
| Epoch 47 | 0.3500291109085083 |
| Epoch 50 | 0.350046306848526 |

The difference between the final recorded training
loss and the theoretical minimum is approximately:

    0.350046306848526 - 0.34878038491802865
    = 0.00126592193049735

The final training loss is approximately 0.36
percent above the theoretical minimum.

This result indicates that the recorded training
objective approached its theoretical lower bound.

It does not establish that every individual
training prediction exactly matches the smoothed
target distribution.

The reported epoch loss is an average of batch
losses recorded during training, rather than a
separate evaluation of the final model on the
entire training dataset.

### 7.5 Training Loss and Validation Performance

The reduction in training loss did not produce
a corresponding continuous improvement in
validation performance.

| Epoch | Training loss | Validation balanced accuracy |
|---:|---:|---:|
| 1 | 1.23687315 | 0.53914010 |
| 8 | 0.36248454 | 0.54209898 |
| 11 | 0.35411164 | 0.54666730 |
| 50 | 0.35004631 | 0.53632264 |

The best validation performance occurred at
epoch 11.

Although the final training loss was lower than
the loss at epoch 11, the final validation
balanced accuracy was approximately 1.03
percentage points lower.

This demonstrates that optimization of the
training objective and improvement in validation
performance are not necessarily equivalent.

### 7.6 Possible Generalization Limitations

The observed training behavior is consistent
with possible overfitting or limited cross-subject
generalization.

The training and validation partitions contain
different EEG subjects.

The model may learn representations that are
effective for the training subjects but less
effective for previously unseen validation subjects.

Possible contributing factors include:

- High classification head parameter count.
- Individual differences in EEG signal patterns.
- Differences between training and validation
  subject distributions.
- Training hyperparameter selection.
- Limited diversity of training subjects.
- Limitations of the existing feature aggregation
  and classification strategy.

These factors represent research hypotheses,
not independently established causes.

The current experiment does not isolate their
individual effects.

### 7.7 Relationship to Classifier Architecture

The existing all_patch_reps classification head
contains 41121804 parameters, representing
approximately 92.62 percent of the complete
downstream model parameters.

This large classification head provides substantial
capacity for learning task-specific relationships.

However, the current experiment does not establish
whether this capacity improves or reduces
cross-subject generalization.

Comparisons with the existing smaller classifier
configurations are necessary to investigate
this relationship.

Future experiments should evaluate classifier
parameter count, training loss, validation metrics,
and computational resource consumption under
controlled experimental conditions.

### 7.8 Convergence Analysis Limitations

Training accuracy was not recorded in the current
epoch-level metrics history.

Validation cross-entropy loss was also not
recorded in the metrics CSV.

Therefore, an exact training-validation accuracy
gap or loss gap cannot be calculated from the
available metrics history.

The near-minimum training loss provides evidence
of successful optimization of the recorded
training objective.

It does not independently establish:

- Perfect training classification accuracy.
- Convergence to a global parameter-space optimum.
- Statistical significance of validation changes.
- The precise cause of limited generalization.
- Superiority of a smaller classification head.

The experiment uses one random seed and one
extended training execution.

Additional controlled experiments are required
to evaluate the reproducibility of the observed
training behavior.

### 7.9 Convergence Analysis Conclusion

The extended baseline successfully optimized
the configured label-smoothed cross-entropy
training objective.

The final recorded training loss approached the
theoretical minimum of approximately 0.34878.

However, the highest validation performance
occurred at epoch 11 rather than epoch 50.

These observations establish a research motivation
for investigating generalization, classification
head efficiency, and data-efficient transfer
learning in subsequent experiments.

They do not establish architectural causation
or demonstrate a new research contribution
without further experimental evidence.

## 8. Original Checkpoint Verification Failure

### 8.1 Checkpoint Verification Objective

Following successful completion of the extended
baseline training experiment, an independent
checkpoint verification procedure was developed.

The purpose was to verify the structural integrity
and internal consistency of the generated training
artifacts.

The verification procedure was designed to inspect:

- Checkpoint file existence and completeness.
- Checkpoint schema and format version.
- Model tensor counts, shapes, and data types.
- Model weight numerical validity.
- Best-model checkpoint consistency.
- Optimizer parameter groups and states.
- Learning rate scheduler configuration.
- Recorded training history.
- Best-model selection consistency.
- CSV and checkpoint metric consistency.
- Random number generator state structures.
- SHA-256 artifact integrity.

The verification procedure did not require
additional model training.

### 8.2 Original Verification Implementation

The original verification implementation used:

    verify_physio_baseline_checkpoint.py
    verify_physio_baseline.slurm

The original Python verification script contained
332 lines.

The script loaded the saved checkpoint artifacts
onto the CPU using PyTorch checkpoint loading.

The verification procedure was designed to inspect
the existing artifacts without modifying their
stored contents.

### 8.3 Original Verification Job

The original verification job was submitted
after successful completion of baseline training.

| Verification parameter | Value |
|---|---|
| Training job ID | 862447 |
| Verification job ID | 863092 |
| Verification date | December 20, 2026 |
| Slurm partition | short-cpu |
| Compute node | c001 |
| CPU cores | 4 |
| Requested host memory | 8 GiB |
| Requested wall time | 10 minutes |
| Python version | 3.10.20 |
| Job state | FAILED |
| Exit code | 1:0 |
| Elapsed time | 00:03:51 |
| Batch MaxRSS | 2481812 KiB |

The verification log was preserved at:

    logs/baseline-verify-863092.out

The observed batch MaxRSS was approximately
2.37 GiB.

The verification job failed because of a Python
assertion error, rather than a reported Slurm
timeout or out-of-memory termination.

### 8.4 Successfully Completed Initial Checks

Before encountering the assertion failure,
the original verification procedure successfully
completed 18 individual checks.

These checks established that:

- All three required training artifacts existed.
- No temporary checkpoint files remained.
- All 15 checkpoint fields matched the expected schema.
- The checkpoint format version was 1.
- The completed training epoch was 50.
- The best validation epoch was 11.
- The training batches per epoch equaled 197.
- The saved training configuration matched the runtime log.
- The final model contained 121 state tensors.
- The model state keys matched.
- The model contained 44399047 scalar tensor values.
- Model tensor shapes and data types were consistent.
- Final and best model weights were finite.
- Standalone and embedded best-model weights matched exactly.
- The optimizer contained two parameter groups.
- The optimizer contained 121 unique parameter IDs.

The initial successful checks provided evidence
that several important checkpoint components
were structurally consistent.

However, they did not establish that the complete
checkpoint verification procedure had passed.

### 8.5 Original Assertion Failure

The original verifier terminated with the
following error:

    AssertionError: Optimizer state exists for every parameter ID

The traceback identified the failing verification
condition at line 168 of the original Python script.

The original assertion assumed that every parameter
registered in the optimizer must have a corresponding
initialized optimizer state.

The failure indicated that the saved optimizer
state did not satisfy this assumption.

At this stage, the cause of the discrepancy
had not yet been established.

### 8.6 Initial Research Interpretation

The assertion failure raised several possible
explanations:

1. An incomplete or inconsistent optimizer checkpoint.
2. A registered parameter that did not receive gradients.
3. A parameter that was excluded from the active
   downstream computation.
4. An incorrect assumption in the verification script.

These explanations were treated as hypotheses
requiring further investigation.

The original assertion failure alone was not
sufficient evidence to conclude that the training
checkpoint was corrupted.

Similarly, the successful initial checks were
not sufficient to dismiss the optimizer discrepancy.

### 8.7 Verification Checks Not Reached

Because the Python script terminated at the
optimizer assertion, subsequent verification
checks were not completed during this job.

The remaining checks included:

- Detailed optimizer state verification.
- Optimizer update counter verification.
- Optimizer moment tensor verification.
- Final optimizer learning rate verification.
- Scheduler configuration and update verification.
- Complete training history verification.
- Best-model selection verification.
- CSV and checkpoint metric consistency.
- Random number generator state verification.
- SHA-256 artifact integrity verification.

The original failed job therefore represented
an incomplete verification procedure.

It did not establish that the remaining checkpoint
components had failed their respective checks.

### 8.8 Investigation Strategy

Rather than immediately removing or weakening
the failing assertion, a systematic investigation
was conducted.

The investigation strategy consisted of:

1. Inspecting the saved optimizer parameter groups.
2. Counting registered parameter IDs.
3. Counting initialized optimizer states.
4. Identifying missing or unexpected state IDs.
5. Examining optimizer update counters.
6. Independently mapping optimizer IDs to named
   model parameters.
7. Inspecting the relevant model and trainer
   source code.
8. Establishing the reason for the missing state.
9. Correcting the verifier using the established
   evidence.
10. Repeating the complete checkpoint verification.
11. Confirming the original artifact SHA-256 hashes.

The investigation was designed to distinguish
a genuine checkpoint defect from an invalid
verification assumption.

### 8.9 Preservation of Original Research Evidence

The original failed verification log was retained
as part of the research evidence.

A backup of the original verification script
was also preserved before the targeted correction.

The original training artifacts were retained
throughout the investigation.

Preserving the original failure provides a
transparent record of the debugging process
and the evidence used to justify the subsequent
verification correction.

### 8.10 Original Failure Conclusion

The original checkpoint verification job failed
because the saved optimizer state did not satisfy
the verifier's assumption that every registered
parameter ID must have an initialized state.

The cause required further investigation.

No conclusion about optimizer corruption was
justified solely by the original assertion failure.

The subsequent diagnostic investigation,
independent parameter mapping, and source-code
analysis are documented in the following sections.

## 9. Optimizer Diagnostic Investigation

### 9.1 Diagnostic Investigation Objective

Following the original checkpoint verification
failure, a separate diagnostic procedure was
developed to inspect the saved optimizer state.

The primary objective was to determine why the
number of initialized optimizer states did not
match the number of registered parameter IDs.

The diagnostic investigation was performed without
retraining the model or modifying the original
checkpoint artifacts.

### 9.2 Diagnostic Implementation

The following diagnostic files were created:

    inspect_physio_optimizer.py
    inspect_physio_optimizer.slurm

The Python diagnostic script contained 85 lines.

The Slurm submission script contained 34 lines.

The diagnostic procedure loaded the latest
checkpoint onto the CPU and inspected the saved
optimizer and model state dictionaries.

The inspected checkpoint was:

    checkpoints/physio_baseline_862447/latest_checkpoint.pth

The diagnostic procedure examined:

- Registered optimizer parameter IDs.
- Unique optimizer parameter IDs.
- Initialized optimizer state IDs.
- Missing optimizer state IDs.
- Unexpected optimizer state IDs.
- Parameter group membership.
- Learning rates and weight decay.
- Optimizer update counters.
- Model state tensor names and shapes.

The diagnostic procedure was read-only.

### 9.3 Diagnostic Job Execution

The optimizer diagnostic job was submitted
using the short-cpu partition.

| Execution parameter | Value |
|---|---|
| Diagnostic job ID | 863255 |
| Execution date | December 21, 2026 |
| Slurm partition | short-cpu |
| Compute node | c001 |
| CPU cores | 4 |
| Requested host memory | 8 GiB |
| Requested wall time | 10 minutes |
| Job state | COMPLETED |
| Exit code | 0:0 |
| Elapsed time | 00:02:59 |
| Batch MaxRSS | 889476 KiB |

The approximate batch MaxRSS was 0.85 GiB.

The diagnostic output was preserved at:

    logs/optimizer-inspect-863255.out

The diagnostic job completed successfully.

### 9.4 Registered Parameter and State Counts

The saved optimizer contained the following
parameter and state counts:

| Diagnostic measurement | Result |
|---|---:|
| Registered parameter IDs | 121 |
| Unique registered parameter IDs | 121 |
| Initialized optimizer states | 120 |
| Missing optimizer state IDs | 1 |
| Unexpected optimizer state IDs | 0 |

The missing optimizer state ID was:

    [0]

No unexpected optimizer state IDs were identified.

This established that the original verification
failure involved exactly one registered parameter
without an initialized optimizer state.

The remaining 120 registered parameter IDs had
corresponding initialized optimizer states.

### 9.5 Optimizer Parameter Group Analysis

The saved AdamW optimizer contained two
parameter groups.

| Parameter group | Registered IDs | Initialized states | Missing states |
|---|---:|---:|---:|
| Group 0 | 115 | 114 | 1 |
| Group 1 | 6 | 6 | 0 |
| Total | 121 | 120 | 1 |

The missing optimizer state belonged to group 0.

The missing parameter ID was 0.

Group 1 contained initialized optimizer states
for every registered parameter ID.

The trainer source code and subsequent independent
mapping established that group 0 corresponds to
the EEGMamba backbone and group 1 corresponds
to the classification head.

### 9.6 Final Optimizer Hyperparameters

Both optimizer parameter groups contained the
following final hyperparameter values:

| Parameter group | Final learning rate | Weight decay |
|---|---:|---:|
| Group 0 | 0.000001 | 0.05 |
| Group 1 | 0.000001 | 0.05 |

The final learning rates matched the minimum
learning rate specified by the cosine annealing
schedule.

The recorded weight decay matched the configured
training value.

### 9.7 Optimizer Update Counter Analysis

The expected number of optimizer updates was:

    50 epochs x 197 batches = 9850 updates

The diagnostic procedure inspected the update
counters of all initialized optimizer states.

| Optimizer step count | Number of initialized states |
|---:|---:|
| 9850 | 120 |

Every initialized optimizer state contained
the expected update counter of 9850.

No alternative update counter values were
identified among the initialized states.

This provided evidence that the initialized
optimizer states were consistent with the
configured training schedule.

The missing state could not be assigned an
update counter because no corresponding
optimizer state entry existed.

### 9.8 Initial Model Parameter Identification

The diagnostic procedure also displayed the
ordered model state tensor names and shapes.

The first model state tensor was:

    backbone.patch_embedding.mask_encoding

Its shape was:

    (200,)

This observation suggested that optimizer
parameter ID 0 might correspond to the
mask encoding parameter.

However, optimizer parameter IDs are serialized
identifiers associated with optimizer parameter
group ordering.

They are not inherently equivalent to indices
in the model state dictionary.

Model state dictionary ordering alone was
therefore insufficient to establish the
parameter identity conclusively.

An independent reconstruction of the model
and optimizer parameter groups was required.

### 9.9 Optimizer State Coverage

The proportion of registered parameter tensors
with initialized optimizer states was:

    120 / 121 x 100 = approximately 99.17 percent

The proportion without initialized optimizer
states was:

    1 / 121 x 100 = approximately 0.83 percent

These percentages describe registered parameter
tensor counts, not scalar parameter counts.

The diagnostic results established that the
optimizer discrepancy was limited to one
registered parameter ID.

The results did not yet establish whether the
missing state was expected behavior.

### 9.10 Diagnostic Investigation Limitations

The diagnostic procedure successfully identified
the missing optimizer state ID and its parameter
group membership.

It also confirmed that all initialized optimizer
states contained the expected update counter.

However, the diagnostic procedure did not:

- Independently reconstruct the optimizer groups.
- Conclusively map serialized optimizer IDs to
  named model parameters.
- Perform a forward or backward training pass.
- Directly inspect gradients during training.
- Establish the source-code reason for the
  missing optimizer state.
- Complete all checkpoint verification checks.

The successful diagnostic job must therefore
be distinguished from successful completion
of the full checkpoint verification procedure.

### 9.11 Diagnostic Investigation Conclusion

The optimizer diagnostic investigation narrowed
the original verification failure to exactly
one missing optimizer state.

The saved optimizer contained 121 unique
registered parameter IDs and 120 initialized
optimizer states.

The only missing optimizer state ID was 0.

The discrepancy occurred in optimizer group 0.

All 120 initialized optimizer states contained
the expected update counter of 9850.

No unexpected optimizer state IDs were identified.

The ordered model state dictionary suggested
that the missing state might correspond to
backbone.patch_embedding.mask_encoding.

However, this identification required independent
verification before correcting the original
checkpoint verification assertion.

The independent parameter mapping investigation
is documented in Section 10.

## 10. Independent Parameter Mapping

### 10.1 Independent Mapping Objective

The initial optimizer diagnostic investigation
identified one missing optimizer state with ID 0.

The ordered model state dictionary suggested that
this ID might correspond to the mask encoding
parameter.

However, model state dictionary ordering alone
was insufficient to establish this correspondence.

An independent parameter mapping procedure was
developed to identify the named model parameter
associated with each serialized optimizer ID.

### 10.2 Independent Mapping Implementation

The following verification files were created:

    verify_physio_optimizer_mapping.py
    verify_physio_optimizer_mapping.slurm

The Python mapping script contained 193 lines.

The Slurm submission script contained 37 lines.

The mapping procedure used the saved training
configuration and the existing downstream model
implementation to reconstruct the model and
optimizer parameter groups.

The inspected checkpoint was:

    checkpoints/physio_baseline_862447/latest_checkpoint.pth

The procedure did not modify the original
checkpoint or perform additional training.

### 10.3 Mapping Job Execution

| Execution parameter | Value |
|---|---|
| Mapping job ID | 863266 |
| Execution date | December 21, 2026 |
| Slurm partition | short-gpu |
| Compute node | g051 |
| GPU model | NVIDIA H100 NVL |
| Allocated GPUs | 1 |
| CPU cores | 4 |
| Requested host memory | 8 GiB |
| Requested wall time | 10 minutes |
| Python version | 3.10.20 |
| Job state | COMPLETED |
| Exit code | 0:0 |
| Elapsed time | 00:00:20 |
| Batch MaxRSS | 2489024 KiB |

The approximate batch MaxRSS was 2.37 GiB.

The mapping output was preserved at:

    logs/optimizer-mapping-863266.out

The job used a GPU compute node to provide
the compatible execution environment required
by the existing EEGMamba implementation.

The checkpoint and reconstructed model were
loaded onto the CPU.

No GPU training was performed.

### 10.4 Model Reconstruction Procedure

The mapping script reconstructed the downstream
model using the saved training configuration.

The saved configuration established that:

- The optimizer was AdamW.
- Multiple learning rates were enabled.
- The backbone was not frozen.
- The classifier was all_patch_reps.

The mapping script disabled redundant loading
of the original pretrained foundation weights
during model reconstruction.

The complete saved model state was then loaded
using strict model state loading.

Strict loading completed successfully.

This established compatibility between the
saved model state and the reconstructed model
architecture.

The reconstruction setting did not modify
the original checkpoint configuration.

### 10.5 Optimizer Reconstruction Procedure

The mapping procedure reproduced the parameter
group construction used by the training
implementation.

Named model parameters were separated into
two groups:

1. Parameters whose names contain backbone.
2. All remaining model parameters.

The first group represents the EEGMamba backbone.

The second group represents the classification head.

The AdamW optimizer was reconstructed using
the original parameter grouping strategy.

The initial learning rates were:

| Parameter group | Initial learning rate |
|---|---:|
| Backbone | 0.0001 |
| Classification head | 0.0005 |

The configured weight decay was 0.05.

The reconstructed optimizer parameter ID lists
were compared with the corresponding saved
optimizer parameter ID lists.

Both parameter group counts and ID ordering
matched successfully.

### 10.6 Independent Parameter Mapping Method

The mapping procedure associated each live
model parameter object with its parameter name.

The reconstructed optimizer parameter groups
provided the ordered parameter objects.

The serialized optimizer parameter groups
provided the corresponding ordered IDs.

The mapping associated these IDs with named
model parameters using the verified group
ordering.

For each registered parameter, the procedure
recorded:

- Serialized optimizer parameter ID.
- Named model parameter.
- Parameter tensor shape.
- Gradient requirement setting.
- Optimizer state initialization status.

All 121 registered optimizer parameter IDs
were successfully mapped.

This procedure provided stronger evidence
than assuming that optimizer IDs were identical
to model state dictionary indices.

### 10.7 Confirmed Missing Parameter Identity

The independent mapping established the
following correspondence:

| Parameter attribute | Verified value |
|---|---|
| Optimizer parameter ID | 0 |
| Parameter group | Backbone |
| Parameter name | backbone.patch_embedding.mask_encoding |
| Parameter shape | (200,) |
| Scalar parameter count | 200 |
| requires_grad | True |
| Optimizer state | Not initialized |

The mask encoding parameter was the only
registered parameter without an initialized
optimizer state.

All remaining parameter IDs from 1 through 120
had initialized optimizer states.

The reconstructed gradient requirement setting
also established that the missing parameter
was not excluded by the backbone freezing
configuration.

However, requires_grad being True does not
guarantee that a parameter participates in
the forward computation or receives a gradient.

### 10.8 Optimizer State Shape Verification

The mapping procedure independently compared
the optimizer moment tensors with their
corresponding named model parameters.

For every initialized optimizer state,
the procedure verified:

- First moment tensor shape.
- Second moment tensor shape.
- First moment tensor data type.
- Second moment tensor data type.
- Optimizer update counter.

All optimizer moment tensor shapes matched
their corresponding model parameter shapes.

All optimizer moment tensor data types matched
their corresponding model parameter data types.

All 120 initialized optimizer states contained
the expected update counter of 9850.

This provided additional evidence of consistency
between the saved optimizer states and the
reconstructed model parameters.

### 10.9 Independent Mapping Results

| Verification measurement | Result |
|---|---:|
| Registered parameter tensors | 121 |
| Successfully mapped parameter IDs | 121 |
| Initialized optimizer states | 120 |
| Missing optimizer states | 1 |
| Unexpected optimizer state IDs | 0 |
| Expected optimizer updates | 9850 |
| Missing parameter scalar values | 200 |

The final mapping result identified:

    Missing optimizer IDs: [0]

    Missing parameter name:
    backbone.patch_embedding.mask_encoding

    Missing parameter shape: (200,)

The mapping log concluded with:

    ===== OPTIMIZER MAPPING VERIFICATION PASSED =====

The mapping job completed successfully with
Slurm exit code 0:0.

### 10.10 Scalar Parameter Context

The complete downstream model contains
44399047 scalar parameter values.

The mask encoding parameter contains
200 scalar parameter values.

Its proportion of the complete model
parameter count is approximately:

    200 / 44399047 x 100 = 0.00045046 percent

This percentage describes the size of the
parameter tensor relative to the complete model.

It does not establish that an optimizer state
discrepancy is acceptable merely because the
corresponding parameter is small.

The discrepancy must be explained through
the model computation and optimizer behavior.

### 10.11 Independent Mapping Limitations

The independent mapping depends on reconstructing
the same model architecture and optimizer
parameter registration order used during training.

Serialized optimizer IDs do not inherently
contain model parameter names.

The mapping procedure verified correspondence
using the existing model implementation and
saved training configuration.

The mapping procedure did not:

- Perform a model forward pass.
- Perform a backward gradient computation.
- Execute an optimizer update.
- Resume the original training experiment.
- Independently recompute validation metrics.
- Modify the original checkpoint artifacts.

The mapping established the identity of the
missing optimizer state.

It did not directly measure the gradient of
the mask encoding parameter during training.

The source-code explanation for the missing
state is investigated in Section 11.

### 10.12 Independent Mapping Conclusion

The independent parameter mapping investigation
successfully mapped all 121 registered optimizer
parameter IDs to named model parameters.

The only missing optimizer state corresponded to:

    backbone.patch_embedding.mask_encoding

The parameter contained 200 scalar values
and was registered in the backbone optimizer
parameter group.

All remaining optimizer states matched their
corresponding model parameter shapes and
data types.

All initialized states contained the expected
9850 optimizer updates.

These results established the parameter identity
required for the subsequent source-code root
cause analysis.

The original verification assertion was not
corrected solely on the basis of the initial
diagnostic observation.

The correction was supported by independent
parameter mapping and analysis of the existing
model computation.

## 11. Source-Code Root Cause Analysis

### 11.1 Root Cause Investigation Objective

The independent parameter mapping investigation
established that optimizer parameter ID 0
corresponds to:

    backbone.patch_embedding.mask_encoding

The parameter was registered in the optimizer
with requires_grad enabled, but it did not have
an initialized optimizer state.

The objective of the source-code investigation
was to explain this discrepancy using the
existing model and trainer implementations.

### 11.2 Relevant Source Files

The investigation examined the following files:

    models/model_for_physio.py
    models/eegmamba.py
    finetune_trainer_clipper.py

Each file provides a different part of the
explanation.

| Source file | Investigation purpose |
|---|---|
| models/model_for_physio.py | Downstream classification forward path |
| models/eegmamba.py | Mask encoding definition and conditional usage |
| finetune_trainer_clipper.py | Gradient settings and optimizer registration |

The source-code investigation did not require
modification of the model architecture.

### 11.3 Downstream Classification Forward Path

The downstream classification model is defined
in models/model_for_physio.py.

The forward method calls the EEGMamba backbone
using the following statement:

    feats = self.backbone(x)

This statement occurs at line 55 in the
inspected source version.

The downstream classification model passes
the EEG input tensor to the backbone without
providing a mask argument.

The resulting backbone features are then
processed by the classification head.

This establishes that the downstream
classification forward path does not
explicitly request masked input processing.

### 11.4 EEGMamba Backbone Forward Method

The EEGMamba backbone is implemented in:

    models/eegmamba.py

The backbone forward method is defined as:

    def forward(self, x, mask=None):

The default value of the mask argument is None.

The backbone passes this argument to its
patch embedding module:

    hidden_states = self.patch_embedding(x, mask=mask)

Because the downstream classification model
does not provide a mask argument, the default
value of None is passed to the patch embedding
module.

The relevant backbone forward implementation
was inspected at lines 42 through 49.

### 11.5 Mask Encoding Parameter Definition

The PatchEmbedding module defines the mask
encoding parameter at line 65 of the inspected
models/eegmamba.py source version:

    self.mask_encoding = nn.Parameter(
        torch.zeros(in_dim), requires_grad=False
    )

The statement is reformatted here for readability.

The parameter is initialized with zero values
when the module is constructed.

The initial gradient requirement is False.

The configured input dimension is 200.

Therefore, the mask encoding parameter contains
200 scalar values and has shape:

    (200,)

The parameter remains a registered model
parameter even when requires_grad is False.

Its registration explains why it appears in
the model state dictionary.

The constructor initialization does not establish
that the saved pretrained or downstream parameter
values are necessarily all zero.

### 11.6 Conditional Mask Encoding Usage

The PatchEmbedding forward implementation
contains the following conditional logic:

    if mask == None:
        mask_x = x
    else:
        mask_x = x.clone()
        mask_x[mask == 1] = self.mask_encoding

The relevant implementation was inspected
at lines 87 through 93 of models/eegmamba.py.

When the mask argument is None, the input
tensor is used directly.

The mask encoding parameter is not referenced
in this execution branch.

When a mask is supplied, the implementation
copies the input tensor and replaces selected
positions using the mask encoding parameter.

The mask encoding parameter therefore has
a conditional role in the model computation.

It is not required by the unmasked downstream
classification forward path used in the
extended baseline experiment.

### 11.7 Trainer Gradient Configuration

The downstream training implementation
constructs optimizer parameter groups using
named model parameters.

The relevant logic in
finetune_trainer_clipper.py is:

    backbone_params = []
    other_params = []

    for name, param in self.model.named_parameters():
        if "backbone" in name:
            backbone_params.append(param)

            if params.frozen:
                param.requires_grad = False
            else:
                param.requires_grad = True
        else:
            other_params.append(param)

The baseline training configuration specifies:

    frozen = False

Consequently, the trainer enables gradient
computation for the registered backbone
parameters.

This includes:

    backbone.patch_embedding.mask_encoding

The trainer therefore overrides the original
requires_grad=False setting defined by the
PatchEmbedding constructor.

This behavior explains why the independent
mapping procedure reported requires_grad=True
for the mask encoding parameter.

### 11.8 AdamW Parameter Group Registration

The baseline experiment uses AdamW with
multiple learning rates enabled.

The trainer constructs the optimizer using
the following parameter grouping logic:

    self.optimizer = torch.optim.AdamW([
        {
            'params': backbone_params,
            'lr': self.params.lr
        },
        {
            'params': other_params,
            'lr': self.params.lr * 5
        }
    ], weight_decay=self.params.weight_decay)

The statement is reformatted here for readability.

The backbone parameter group includes the
mask encoding parameter.

The optimizer therefore registers this parameter
even though the downstream classification
forward path does not use it.

Registration in an optimizer does not guarantee
that a parameter receives a gradient or has
initialized optimizer state.

### 11.9 Gradient Requirement Versus Gradient Availability

The requires_grad attribute indicates whether
PyTorch should track differentiable operations
involving a tensor for gradient computation.

However, enabling requires_grad does not force
a parameter to participate in every forward
computation.

For a parameter to receive a gradient through
the training loss, it must participate in
a differentiable computation connected to
that loss.

During the unmasked downstream classification
forward path, the mask encoding parameter is
not referenced by the active patch embedding
branch.

Consequently, the expected gradient for this
unused parameter is None.

A gradient value of None is different from
an initialized gradient tensor containing zeros.

This distinction is important because PyTorch
optimizers handle these two conditions differently.

### 11.10 AdamW Lazy State Initialization

AdamW maintains parameter-specific optimizer
state for parameters that participate in
optimization.

The relevant state entries include:

- step: optimizer update counter.
- exp_avg: exponential moving average of gradients.
- exp_avg_sq: exponential moving average of
  squared gradients.

AdamW initializes these state entries when
a parameter with an available gradient is
processed during an optimizer update.

A registered parameter whose gradient remains
None is skipped by the optimizer.

Consequently, a parameter can exist in the
optimizer parameter groups without having
an entry in the optimizer state dictionary.

This behavior is commonly described as lazy
optimizer state initialization.

The absence of optimizer state for an unused
registered parameter is therefore not inherently
a checkpoint defect.

### 11.11 Complete Source-Code Explanation

The evidence-supported explanation for the
missing optimizer state is summarized below.

1. The PatchEmbedding module defines the
   mask encoding parameter.

2. The downstream trainer registers the
   parameter in the backbone optimizer group.

3. The frozen=False configuration enables
   requires_grad for the parameter.

4. The downstream classification model calls
   the backbone without a mask argument.

5. The backbone uses its default mask=None
   argument.

6. The patch embedding module executes the
   unmasked computation branch.

7. The active branch does not reference
   the mask encoding parameter.

8. The unused parameter is therefore expected
   to receive no gradient through the
   downstream classification loss.

9. AdamW skips parameters whose gradients
   are None.

10. No parameter-specific optimizer state
    is initialized for the mask encoding
    parameter.

This explanation is consistent with the
observed optimizer checkpoint structure.

### 11.12 Relationship to Observed Diagnostic Evidence

| Observed evidence | Source-code explanation |
|---|---|
| 121 registered parameter IDs | All model parameters were registered |
| 120 initialized optimizer states | One registered parameter was unused |
| Missing optimizer state ID 0 | Independent mapping identified mask_encoding |
| Missing parameter shape (200,) | PatchEmbedding input dimension is 200 |
| requires_grad=True | Trainer overrides the constructor setting |
| Missing AdamW state | Unmasked computation does not use mask_encoding |
| All other states contain 9850 updates | Remaining states match the training schedule |

The diagnostic results, independent parameter
mapping, and source-code investigation provide
mutually consistent evidence.

The missing optimizer state is consistent
with the expected behavior of the existing
downstream classification implementation.

### 11.13 Identification of the Original Verifier Defect

The original verification procedure assumed
that every registered optimizer parameter ID
must have an initialized optimizer state.

This assumption does not account for
parameters that are registered but unused
during the active model computation.

The original assertion was therefore too
restrictive for the verified downstream
training configuration.

The appropriate verification condition must
distinguish the known unused parameter from
unexpected missing optimizer states.

The verifier should require that:

- Optimizer parameter ID 0 is the only
  expected missing state.
- No unexpected optimizer state IDs exist.
- Every other registered parameter ID has
  an initialized optimizer state.
- Exactly 120 initialized optimizer states
  are present.

This targeted correction preserves the
ability to detect additional missing or
unexpected optimizer states.

It does not simply ignore optimizer state
discrepancies.

### 11.14 Source-Code Investigation Limitations

The root cause explanation is supported by
the inspected source code and saved optimizer
state evidence.

The investigation did not directly record
the mask encoding gradient during the
original training execution.

No additional forward or backward gradient
probe was performed as part of the independent
mapping investigation.

Therefore, the expected gradient behavior
is established through source-code reasoning
and consistency with the observed optimizer
state, rather than direct gradient measurement.

The identified missing optimizer ID is
specific to the verified model architecture,
parameter registration order, and downstream
training configuration.

A different architecture, parameter grouping
strategy, or masked training procedure may
produce different optimizer state requirements.

The corrected verification condition should
not be treated as a universal rule for all
EEGMamba training configurations.

### 11.15 Root Cause Analysis Conclusion

The original optimizer state discrepancy
was explained by the conditional use of
the mask encoding parameter in the existing
EEGMamba implementation.

The parameter is registered in the optimizer
and has requires_grad enabled by the trainer.

However, the unmasked downstream classification
forward path does not use this parameter.

The expected absence of a gradient explains
why AdamW did not initialize parameter-specific
optimizer state for this parameter.

The source-code analysis and independent
mapping evidence justify a targeted correction
to the original checkpoint verifier.

No model architecture modification, optimizer
checkpoint repair, or additional training
was required.

The verifier correction and subsequent
successful verification are documented
in Section 12.

## 12. Verifier Correction and Successful Verification

### 12.1 Verifier Correction Objective

The optimizer diagnostic investigation,
independent parameter mapping, and source-code
analysis established an evidence-supported
explanation for the missing optimizer state.

The original verifier incorrectly assumed
that every registered optimizer parameter
must have an initialized optimizer state.

The correction objective was to accommodate
the verified unused mask encoding parameter
while preserving strict verification of
all remaining optimizer states.

The correction did not require changes to
the trained model or saved checkpoint artifacts.

### 12.2 Preservation of the Original Verifier

Before modifying the original verification
script, a backup was preserved at:

    verify_physio_baseline_checkpoint.py.bak

The original failed verification log was
also retained:

    logs/baseline-verify-863092.out

These files preserve the original verification
implementation and its observed failure.

The backup allows the corrected implementation
to be compared with the original version.

### 12.3 Original Verification Condition

The original verifier required an initialized
optimizer state for every registered parameter ID.

The assertion failed with:

    AssertionError: Optimizer state exists for every parameter ID

The failing condition occurred at line 168
of the original Python verification script.

The original condition did not distinguish
unused registered parameters from unexpected
missing optimizer states.

### 12.4 Evidence-Based Correction

The independent mapping investigation
established that optimizer parameter ID 0
corresponds to:

    backbone.patch_embedding.mask_encoding

The source-code investigation established
that this parameter is not used by the
unmasked downstream classification path.

The verifier was therefore corrected to
permit exactly one expected missing state,
corresponding to optimizer parameter ID 0.

The corrected implementation was:

    # Independently verified by optimizer mapping job 863266.
    # ID 0 maps to backbone.patch_embedding.mask_encoding.
    # Downstream classification does not supply a mask, so AdamW
    # does not initialize optimizer state for this unused parameter.

    expected_missing_ids = {0}

    missing_ids = set(parameter_ids) - set(states)
    unexpected_ids = set(states) - set(parameter_ids)

    check(missing_ids == expected_missing_ids,
          "Only the verified mask parameter lacks optimizer state")

    check(not unexpected_ids,
          "No unexpected optimizer state IDs")

    check(set(states) == set(parameter_ids) - expected_missing_ids,
          "Optimizer states match all expected active parameter IDs")

    check(len(states) == 120,
          "Optimizer contains exactly 120 initialized states")

The correction explicitly records the
independent mapping job that supports
the expected missing parameter identity.

### 12.5 Preservation of Verification Strictness

The corrected implementation requires
all four optimizer state conditions to pass.

| Verification condition | Expected result |
|---|---|
| Missing optimizer state IDs | Exactly {0} |
| Unexpected optimizer state IDs | None |
| Initialized optimizer state IDs | All registered IDs except 0 |
| Initialized optimizer state count | Exactly 120 |

The correction does not permit arbitrary
missing optimizer states.

For example, a missing state belonging to
another backbone parameter or classifier
parameter would violate the corrected
verification conditions.

An unexpected optimizer state ID would
also cause verification failure.

The correction is therefore targeted to
the independently verified experimental
configuration.

### 12.6 Verification Script Modification Review

The original and corrected verification
scripts were compared.

| Script measurement | Value |
|---|---:|
| Original script lines | 332 |
| Corrected script lines | 351 |
| Net additional lines | 19 |

The original two-line optimizer assertion
was replaced by a 21-line correction block.

The source comparison confirmed that
the modification was limited to the
targeted optimizer state verification logic.

The original script backup was preserved.

The corrected Python script passed
syntax compilation checks.

The existing Slurm verification script
did not require modification.

The corrected verifier retained the
remaining checkpoint verification conditions.

### 12.7 Corrected Verification Job Execution

The corrected verification procedure was
submitted using the existing CPU-based
Slurm verification script:

    verify_physio_baseline.slurm

The verified experiment directory was:

    checkpoints/physio_baseline_862447

| Execution parameter | Value |
|---|---|
| Corrected verification job ID | 863271 |
| Execution date | December 21, 2026 |
| Slurm partition | short-cpu |
| Compute node | c001 |
| CPU cores | 4 |
| Requested host memory | 8 GiB |
| Requested wall time | 10 minutes |
| Python version | 3.10.20 |
| Job state | COMPLETED |
| Exit code | 0:0 |
| Elapsed time | 00:01:51 |
| Batch MaxRSS | 1345296 KiB |

The approximate batch MaxRSS was 1.28 GiB.

The verification output was preserved at:

    logs/baseline-verify-863271.out

The corrected verification job completed
successfully without additional training.

### 12.8 Complete Verification Results

The corrected verification procedure
successfully completed 49 individual
verification checks.

The complete verification results are
organized below by checkpoint component.

#### Artifact Existence and Checkpoint Schema

- Artifact exists: latest_checkpoint.pth.
- Artifact exists: best_model.pth.
- Artifact exists: training_metrics.csv.
- No temporary checkpoint files.
- All 15 checkpoint fields match expected schema.
- Checkpoint format version is 1.
- Completed epoch is 50.
- Best validation epoch is 11.
- Training batches per epoch equal 197.
- Complete training configuration matches runtime log.

All 10 checks passed.

#### Model State Verification

- Final model contains 121 state tensors.
- All model state keys match.
- Final model contains 44399047 tensor values.
- All model tensors have consistent shapes and dtypes.
- Final and best model weights are finite.
- Standalone and embedded best weights match exactly.

All 6 checks passed.

#### Optimizer State Verification

- Optimizer contains two parameter groups.
- Optimizer contains 121 unique parameter IDs.
- Only the verified mask parameter lacks optimizer state.
- No unexpected optimizer state IDs.
- Optimizer states match all expected active parameter IDs.
- Optimizer contains exactly 120 initialized states.
- Optimizer update counters equal 9850.
- Optimizer moment tensors are finite and consistent.
- Final optimizer learning rates and weight decay match.

All 9 checks passed.

#### Learning Rate Scheduler Verification

- Scheduler T_max equals 9850.
- Scheduler completed 9850 updates.
- Scheduler minimum learning rate matches.
- Scheduler initial learning rates match.
- Scheduler final learning rates match.

All 5 checks passed.

#### Training History and Best-Model Verification

- Training history contains 50 records.
- Training history contains consecutive epochs 1-50.
- Maximum validation kappa occurs at epoch 11.
- best_acc matches the expected value.
- best_kappa matches the expected value.
- best_f1 matches the expected value.
- All recorded metrics are finite.
- All best-model selection flags are correct.
- Best validation confusion matrix matches training log.

All 9 checks passed.

#### CSV and Checkpoint Consistency

- CSV and checkpoint contain the same number of epochs.
- CSV and checkpoint metric fields match.
- Every CSV metric matches checkpoint history.

All 3 checks passed.

#### Random Number Generator State Verification

- All four RNG sources are present.
- Python RNG state structure is valid.
- NumPy RNG fields match expected schema.
- NumPy RNG algorithm and state dimensions match.
- PyTorch CPU RNG tensor is present.
- One CUDA RNG state is present.
- CUDA RNG tensor structure is valid.

All 7 checks passed.

### 12.9 Verification Check Summary

| Verification category | Passed checks |
|---|---:|
| Artifact existence and checkpoint schema | 10 |
| Model state verification | 6 |
| Optimizer state verification | 9 |
| Learning rate scheduler verification | 5 |
| Training history and best-model verification | 9 |
| CSV and checkpoint consistency | 3 |
| Random number generator state verification | 7 |
| Total | 49 |

The final Python verification result was:

    ===== FINAL RESULT =====
    PASS: All baseline checkpoint verification checks completed

No assertion failures were reported by
the corrected verification procedure.

### 12.10 Verified Best-Model Metrics

The corrected verification procedure
confirmed the recorded best-model metrics.

| Metric | Verified checkpoint value |
|---|---:|
| Best validation epoch | 11 |
| Balanced accuracy | 0.5466673021542333 |
| Cohen's kappa | 0.3956050096185315 |
| Weighted F1 score | 0.546715991502862 |

The verifier confirmed that the maximum
recorded validation kappa occurred at
epoch 11.

The recorded best-model selection flags
were consistent with the strict kappa-based
selection procedure.

These checks established internal consistency
of the recorded validation results.

They did not independently recompute
validation predictions or metrics.

### 12.11 Verified Optimizer and Scheduler Configuration

The corrected verifier confirmed the
following optimizer and scheduler values:

| Configuration item | Verified value |
|---|---|
| Registered optimizer parameter IDs | 121 |
| Initialized optimizer states | 120 |
| Expected missing optimizer ID | 0 |
| Optimizer updates per initialized state | 9850 |
| Backbone initial learning rate | 0.0001 |
| Classifier initial learning rate | 0.0005 |
| Backbone final learning rate | 0.000001 |
| Classifier final learning rate | 0.000001 |
| Weight decay | 0.05 |
| Scheduler T_max | 9850 |
| Scheduler completed updates | 9850 |
| Scheduler minimum learning rate | 0.000001 |

The optimizer and scheduler values were
consistent with the configured 50-epoch
training experiment.

### 12.12 Original Artifact Integrity Verification

Following successful completion of the
Python verification procedure, the Slurm
script checked the original SHA-256
fingerprints of all three training artifacts.

The results were:

    checkpoints/physio_baseline_862447/best_model.pth: OK
    checkpoints/physio_baseline_862447/latest_checkpoint.pth: OK
    checkpoints/physio_baseline_862447/training_metrics.csv: OK

All three original artifact fingerprints
matched successfully.

The successful hash checks established
that the artifact contents matched their
previously recorded SHA-256 fingerprints.

The verification correction therefore
did not require alteration or repair of
the original training artifacts.

The Slurm verification log concluded with:

    ===== BASELINE VERIFICATION COMPLETED =====

The complete artifact and research evidence
fingerprints are documented in Section 13.

### 12.13 Original and Corrected Verification Comparison

| Verification measurement | Original | Corrected |
|---|---|---|
| Job ID | 863092 | 863271 |
| Job state | FAILED | COMPLETED |
| Exit code | 1:0 | 0:0 |
| Elapsed time | 00:03:51 | 00:01:51 |
| Batch MaxRSS | 2481812 KiB | 1345296 KiB |
| Individual successful checks | 18 | 49 |
| Expected missing state handled | No | Yes |
| Complete Python verification | No | Yes |
| Artifact SHA-256 checks | Not reached | All 3 passed |

The corrected job completed the verification
checks that were not reached during the
original failed execution.

The runtime and host memory measurements
are reported as observed job measurements.

The difference between these two executions
does not establish a general performance
improvement caused by the verifier correction.

### 12.14 Successful Verification Limitations

The successful verification procedure
established structural integrity and
internal consistency of the inspected
checkpoint artifacts.

However, the verification procedure did not:

- Independently recompute validation predictions.
- Independently recompute validation metrics.
- Evaluate the held-out test partition.
- Resume training from the extended baseline checkpoint.
- Establish bitwise reproducibility across training runs.
- Directly measure the original training gradients.
- Establish the superiority of the existing classifier
  over alternative classifier architectures.

The RNG checks established the presence
and expected structures of the saved
random number generator states.

They did not independently establish
successful restoration of these states
for the extended baseline checkpoint.

The corrected verifier is specific to
the inspected experimental configuration.

Successful verification should not be
interpreted as proof of every possible
property of the trained model.

### 12.15 Successful Verification Conclusion

The original checkpoint verification
failure was resolved through a systematic
diagnostic and source-code investigation.

The missing optimizer state was independently
mapped to the unused mask encoding parameter.

The original verifier was corrected to
permit exactly this expected missing state
while preserving strict verification of
all remaining optimizer states.

The corrected verification job completed
successfully with 49 individual checks
passing.

All three original training artifact
SHA-256 fingerprints matched successfully.

No additional model training, architecture
modification, or checkpoint repair was
required to resolve the original failure.

The extended baseline checkpoint artifacts
passed the defined structural and internal
consistency verification procedure.

The complete research evidence and
SHA-256 integrity records are documented
in Section 13.

## 13. Research Evidence and SHA-256 Integrity

### 13.1 Research Evidence Preservation Objective

The extended baseline investigation generated
training artifacts and verification logs across
multiple computational jobs.

The evidence preservation objective was to
retain the original experimental records,
including unsuccessful verification attempts,
and establish file integrity fingerprints.

Preserving both successful and unsuccessful
results supports research transparency and
subsequent investigation.

The original training artifacts were retained
without modification during the diagnostic
and verification procedures.

### 13.2 Research Evidence Inventory

The following five computational job logs
were preserved:

| Job ID | Investigation | Final status |
|---|---|---|
| 862447 | Extended baseline training | COMPLETED |
| 863092 | Original checkpoint verification | FAILED |
| 863255 | Optimizer diagnostic investigation | COMPLETED |
| 863266 | Independent parameter mapping | COMPLETED |
| 863271 | Corrected checkpoint verification | COMPLETED |

The corresponding log files are:

    logs/physio-baseline-862447.out
    logs/baseline-verify-863092.out
    logs/optimizer-inspect-863255.out
    logs/optimizer-mapping-863266.out
    logs/baseline-verify-863271.out

The original training artifacts are:

    checkpoints/physio_baseline_862447/best_model.pth
    checkpoints/physio_baseline_862447/latest_checkpoint.pth
    checkpoints/physio_baseline_862447/training_metrics.csv

The integrity manifest covers eight files
consisting of five computational job logs
and three training artifacts.

### 13.3 Training Artifact Preservation

The original training artifacts were preserved
in the experiment-specific checkpoint directory:

    checkpoints/physio_baseline_862447/

| Artifact | Approximate displayed size |
|---|---:|
| best_model.pth | 170 MiB |
| latest_checkpoint.pth | 678 MiB |
| training_metrics.csv | 7.4 KiB |

The displayed total directory allocation
was approximately 848 MiB.

The standalone best-model checkpoint contains
the selected model weights associated with
the best validation epoch.

The latest checkpoint contains the final
model state and additional information
required by the resumable training design.

The CSV file contains the recorded training
and validation metrics for all 50 epochs.

The diagnostic and verification procedures
did not require replacement of these files.

### 13.4 Computational Log Preservation

The computational logs preserve the observed
execution history of the investigation.

| Log file | Approximate displayed size |
|---|---:|
| physio-baseline-862447.out | 54 KiB |
| baseline-verify-863092.out | 1.6 KiB |
| optimizer-inspect-863255.out | 7.1 KiB |
| optimizer-mapping-863266.out | 15 KiB |
| baseline-verify-863271.out | 2.9 KiB |

The original failed verification log was
retained rather than replaced by the
successful verification result.

The failed log documents the initial
verification assertion and provides
the starting point for the subsequent
optimizer investigation.

The diagnostic and mapping logs preserve
the evidence used to justify the targeted
verifier correction.

The corrected verification log preserves
the successful checkpoint verification
and artifact integrity results.

### 13.5 SHA-256 Integrity Verification Method

SHA-256 is a cryptographic hash function
that produces a 256-bit digest from
file contents.

The digest is commonly represented as
a 64-character hexadecimal string.

A recorded SHA-256 fingerprint can be
compared with a newly calculated fingerprint
to determine whether the inspected file
contents match the recorded reference.

The Linux sha256sum utility was used
to calculate and verify the research
evidence fingerprints.

The verification procedure reads the
file contents without modifying the files.

A matching fingerprint provides strong
evidence of file content consistency
relative to the recorded reference.

### 13.6 Original Training Artifact Fingerprints

The original training artifact fingerprints
were recorded before the corrected
checkpoint verification procedure.

The recorded SHA-256 fingerprints were:

#### Standalone Best-Model Checkpoint

    7f0de5e2b96fae11266d0f48e92ba153c82dd15ac4727620fda0aaedc86b894d

File:

    checkpoints/physio_baseline_862447/best_model.pth

#### Latest Training Checkpoint

    43984c42843afce6547374ba9313c2391497517a590651ee08c38f111b39488c

File:

    checkpoints/physio_baseline_862447/latest_checkpoint.pth

#### Training Metrics CSV

    7bfd7951a42672df82bc0cc647cb850a5294d66df06efda32a4469feae6654ac

File:

    checkpoints/physio_baseline_862447/training_metrics.csv

The corrected verification job 863271
successfully matched all three previously
recorded fingerprints.

These results established that the
training artifact contents matched
their recorded reference fingerprints
after the verifier correction.

### 13.7 Computational Log Fingerprints

SHA-256 fingerprints were also calculated
for the five preserved computational logs.

#### Extended Baseline Training Log

    c5f258534b83331e02d055bda6a525a377eada9f72b531b57e44c03a20cde790

File:

    logs/physio-baseline-862447.out

#### Original Failed Verification Log

    5b9e1891a802fa14e51b26a7bcabefb33e02451b6383f04c9c583ab72fae021a

File:

    logs/baseline-verify-863092.out

#### Optimizer Diagnostic Log

    8eae9007b0917b34648e03afdfcfe7b8d1985f994b22baf2e60964e291ab46a4

File:

    logs/optimizer-inspect-863255.out

#### Independent Parameter Mapping Log

    d4030b9eaae6b4d87c6d414fb3da9f5c0db6cfce3ebd0223d65a018646bbb076

File:

    logs/optimizer-mapping-863266.out

#### Corrected Verification Log

    921fd2746c794d8efe00f687a6aa5dc2d54186b9e2487dc55f0733b0ba7b9110

File:

    logs/baseline-verify-863271.out

These computational log fingerprints
establish reference values for subsequent
file integrity verification.

Unlike the original training artifact
fingerprints, the log fingerprints were
recorded during the later evidence
preservation procedure.

They do not independently establish
that the logs remained unchanged from
the moment of their original creation.

### 13.8 Research Evidence Integrity Manifest

The complete integrity manifest was
created at:

    experiments/physionet_mi_extended_baseline.sha256

The manifest contains eight SHA-256
fingerprint and file path records.

The manifest uses paths relative to
the EEGMamba repository root.

Its contents were inspected before
performing the complete integrity check.

The manifest can be used to verify
the preserved evidence without manually
entering each individual fingerprint.

### 13.9 Complete Manifest Verification

The following command was executed
from the EEGMamba repository root:

    sha256sum -c experiments/physionet_mi_extended_baseline.sha256

The observed results were:

    logs/physio-baseline-862447.out: OK
    logs/baseline-verify-863092.out: OK
    logs/optimizer-inspect-863255.out: OK
    logs/optimizer-mapping-863266.out: OK
    logs/baseline-verify-863271.out: OK
    checkpoints/physio_baseline_862447/best_model.pth: OK
    checkpoints/physio_baseline_862447/latest_checkpoint.pth: OK
    checkpoints/physio_baseline_862447/training_metrics.csv: OK

All eight research evidence files
matched their recorded fingerprints.

| Evidence category | Verified files | Matching fingerprints |
|---|---:|---:|
| Computational logs | 5 | 5 |
| Training artifacts | 3 | 3 |
| Total | 8 | 8 |

The complete manifest verification
was successful.

### 13.10 Research Evidence and Version Control

The existing repository configuration
excludes the logs and checkpoints
directories from Git tracking.

The large training artifacts and
computational logs remain stored in
the Clipper project filesystem.

The SHA-256 manifest and experimental
documentation can be tracked in Git
without adding the large checkpoint
files to the repository.

The verification and diagnostic scripts
can also be preserved through version
control.

The integrity manifest is not a substitute
for the original research evidence files.

A repository clone containing the manifest
alone cannot verify the evidence unless
the corresponding files are available
at the expected paths.

GitHub synchronization of the new
experimental documentation and scripts
remained pending at this documentation
stage.

### 13.11 Evidence Integrity Limitations

Successful SHA-256 verification establishes
file content consistency relative to
the recorded fingerprints.

It does not independently establish:

- Scientific correctness of the experiment.
- Accuracy of every recorded log statement.
- Authenticity of the original file contents.
- Independent predictive performance.
- Exact numerical reproducibility.
- Successful restoration of a training checkpoint.
- Long-term availability of the evidence files.

The integrity manifest is not a backup
of the original research evidence.

The manifest also does not provide
an independently authenticated timestamp
or digital signature.

The original evidence files must remain
available for future integrity verification.

The manifest covers the eight explicitly
listed evidence files.

It does not establish integrity of every
file in the repository, dataset, or
computational environment.

### 13.12 Research Evidence Integrity Conclusion

The extended baseline investigation
preserved five computational job logs
and three original training artifacts.

The original failed verification log
was retained alongside the successful
diagnostic, mapping, and corrected
verification results.

The corrected verification job confirmed
that all three training artifact
fingerprints matched their previously
recorded reference values.

A complete eight-file SHA-256 integrity
manifest was subsequently created
and successfully verified.

All eight evidence files matched their
recorded fingerprints.

The preserved evidence and integrity
manifest support research transparency,
traceability, and subsequent verification.

The research findings and experimental
limitations are summarized in Section 14.

## 14. Research Findings and Limitations

### 14.1 Research Findings Overview

The extended baseline experiment established
a documented experimental foundation for
future EEGMamba research using the
PhysioNet-MI dataset.

The investigation addressed the following
research areas:

- Dataset preparation and subject separation.
- Extended downstream model training.
- Training convergence and validation performance.
- Model architecture and parameter distribution.
- Checkpoint structural integrity.
- Optimizer state consistency.
- Research evidence preservation.

The experiment evaluated the existing
EEGMamba implementation rather than
introducing a new model architecture.

### 14.2 Dataset Preparation Findings

The PhysioNet-MI dataset was prepared
using a subject-separated evaluation design.

The processed dataset contained:

| Dataset partition | Subjects | Samples |
|---|---:|---:|
| Training | 70 | 6300 |
| Validation | 19 | 1734 |
| Test | 20 | 1803 |
| Total | 109 | 9837 |

The training, validation, and test partitions
contained distinct subject groups.

The dataset preparation investigation
confirmed the expected sample dimensions,
class distributions, and LMDB accessibility.

The processed dataset provides a consistent
foundation for subsequent controlled
classification experiments.

However, the locally prepared dataset
should not be assumed to be identical
to the original EEGMamba authors'
processed datasets or evaluation partitions.

### 14.3 Extended Baseline Training Findings

The extended baseline training experiment
completed successfully under Slurm job 862447.

The experiment used:

- The existing pretrained EEGMamba backbone.
- The existing all_patch_reps classifier.
- Full backbone fine-tuning.
- AdamW optimization.
- Cosine annealing learning rate scheduling.
- A 50-epoch training schedule.
- Random seed 3407.

The training procedure completed all
50 configured epochs.

Each epoch contained 197 training batches.

The expected total number of optimizer
updates was 9850.

All 120 initialized optimizer states
contained the expected update counter.

The experiment demonstrated that the
existing downstream training implementation
could complete the extended training
schedule in the configured Clipper
computational environment.

### 14.4 Validation Performance Findings

The best recorded validation performance
occurred at epoch 11.

| Validation metric | Best epoch 11 | Final epoch 50 |
|---|---:|---:|
| Balanced accuracy | 0.5466673022 | 0.5363226401 |
| Cohen's kappa | 0.3956050096 | 0.3817795297 |
| Weighted F1 score | 0.5467159915 | 0.5352134719 |

The best validation balanced accuracy
was approximately 54.67 percent.

The final validation balanced accuracy
was approximately 53.63 percent.

The difference was approximately
1.03 percentage points.

The best-model selection procedure
successfully retained the model associated
with the highest recorded validation kappa.

These results establish a reference
validation performance for the existing
all_patch_reps classifier under the
specified experimental configuration.

They do not establish final held-out
test performance.

### 14.5 Training Convergence Findings

The recorded training loss decreased
substantially during the extended
baseline experiment.

| Training measurement | Recorded value |
|---|---:|
| Epoch 1 training loss | 1.2368731499 |
| Epoch 50 training loss | 0.3500463068 |
| Approximate loss reduction | 71.70 percent |
| Lowest recorded training loss epoch | 47 |
| Best validation epoch | 11 |

The configured label smoothing value
was 0.1.

For four output classes, the theoretical
minimum cross-entropy associated with
the smoothed target distribution is
approximately 0.3487803849.

The final recorded training loss was
approximately 0.0012659219 above this
theoretical reference.

The training loss approached the
theoretical label-smoothed cross-entropy
minimum while validation performance
remained substantially below perfect
classification.

This observation motivates further
investigation of cross-subject
generalization.

The recorded loss represents the mean
of batch losses collected during training.

It is not an independent evaluation
of the final model on the complete
training partition.

The experiment does not establish that
the optimization process reached a
global optimum.

### 14.6 Model Parameter Distribution Findings

The existing downstream EEGMamba model
contained 44399047 scalar parameters.

The parameter distribution was:

| Model component | Scalar parameters | Percentage |
|---|---:|---:|
| EEGMamba backbone | 3277243 | 7.38 |
| Classification head | 41121804 | 92.62 |
| Total | 44399047 | 100.00 |

The classification head contained
approximately 12.55 times as many
parameters as the EEGMamba backbone.

The first classification linear layer
contained 40960000 weight values,
excluding its bias values.

This single weight tensor represented
approximately 92.25 percent of the
complete downstream model parameter count.

The parameter distribution establishes
that the existing classification head
dominates the total parameter count.

This finding motivates investigation
of more parameter-efficient classification
architectures.

However, parameter dominance alone
does not establish that the classification
head causes poor generalization.

It also does not establish that a
smaller classifier will improve accuracy.

### 14.7 Checkpoint and Optimizer Findings

The extended baseline experiment
generated the following training artifacts:

    best_model.pth
    latest_checkpoint.pth
    training_metrics.csv

The original checkpoint verifier
identified a discrepancy between
registered optimizer parameter IDs
and initialized optimizer states.

The subsequent investigation established:

| Optimizer measurement | Verified result |
|---|---:|
| Registered parameter IDs | 121 |
| Initialized optimizer states | 120 |
| Missing optimizer state IDs | 1 |
| Unexpected optimizer state IDs | 0 |
| Update counter per initialized state | 9850 |

The independent parameter mapping
identified the missing optimizer state
as belonging to:

    backbone.patch_embedding.mask_encoding

The source-code investigation established
that this parameter is not used by the
unmasked downstream classification
forward path.

The expected absence of a gradient
provides an explanation for the missing
AdamW optimizer state.

The original verification assertion
was corrected using this independently
established parameter identity.

The corrected verification procedure
completed successfully with 49 individual
verification checks passing.

The investigation demonstrated the
importance of distinguishing registered
model parameters from parameters that
participate in active optimization.

### 14.8 Research Evidence Integrity Findings

The original training artifacts and
computational job logs were preserved.

The corrected verification job confirmed
that all three training artifact
fingerprints matched their previously
recorded SHA-256 reference values.

The complete research evidence manifest
contained eight file fingerprints.

All eight fingerprints matched during
the complete manifest verification.

These results support the traceability
and file content integrity of the
preserved experimental evidence.

They do not independently establish
the scientific validity of every
experimental result.

### 14.9 Relationship to Previous Reproducibility Experiments

The previous three-way reproducibility
investigation compared uninterrupted,
resumed, and independently repeated
four-epoch training executions.

Those experiments produced identical
recorded validation metrics and
confusion matrices across the three
executions.

However, numerical differences existed
in the model weights and optimizer states.

The earlier experiments therefore did
not establish exact numerical or
bitwise reproducibility.

The extended baseline experiment used
a fresh 50-epoch training schedule.

The best recorded validation results
were:

| Metric | Previous four-epoch experiments | Extended baseline |
|---|---:|---:|
| Best balanced accuracy | 0.5403004335 | 0.5466673022 |
| Best Cohen's kappa | 0.3871438378 | 0.3956050096 |
| Best weighted F1 | 0.5387776468 | 0.5467159915 |

The extended baseline produced a modest
increase in the best recorded validation
metrics.

However, the four-epoch and 50-epoch
experiments used different cosine
annealing schedules.

The comparison does not isolate the
effect of increasing the number of
training epochs.

The extended baseline was also not
independently repeated or resumed.

Consequently, the earlier reproducibility
findings should not be interpreted as
proof of reproducibility for this
specific 50-epoch experiment.

### 14.10 Computational Feasibility Findings

The extended baseline training job
completed using one NVIDIA H100 NVL GPU.

| Computational measurement | Observed result |
|---|---|
| Training job elapsed time | 00:20:31 |
| Requested wall time | 1 hour |
| Requested host memory | 32 GiB |
| Approximate batch MaxRSS | 7.06 GiB |
| Approximate persistent artifact allocation | 848 MiB |

The experiment completed within the
requested computational resource limits.

The observed runtime provides an initial
reference for planning future experiments
using the same computational environment.

However, the experiment did not measure
peak GPU memory consumption throughout
training.

The recorded MaxRSS represents host
memory usage rather than GPU memory usage.

The observed runtime and memory values
should not be interpreted as general
hardware-independent performance estimates.

### 14.11 Potential Generalization Limitation

The extended baseline experiment
exhibited a substantial reduction in
training loss without a corresponding
sustained improvement in validation
performance.

The best validation epoch occurred
before the final training epoch.

This pattern is consistent with a
possible limitation in cross-subject
generalization.

Possible contributing factors include:

- High classification head parameter count.
- Limited training subject diversity.
- Inter-subject EEG variability.
- Optimization and regularization settings.
- Differences between pretrained
  representations and downstream task
  requirements.

These factors represent research
hypotheses rather than established
causal explanations.

The experiment did not independently
isolate or evaluate these factors.

Training classification accuracy and
validation loss were not recorded.

Therefore, an exact training-validation
accuracy gap cannot be calculated.

The observed training and validation
behavior motivates further controlled
experimentation but does not conclusively
establish overfitting.

### 14.12 Experimental Limitations

The extended baseline experiment has
the following limitations.

#### Single Random Seed

The experiment used random seed 3407.

No repeated 50-epoch experiments with
different random seeds were performed.

The variability of the recorded results
across independent training executions
has not been established.

#### Single Subject Partition

The experiment used one fixed
subject-separated dataset partition.

Alternative subject partitions and
cross-validation folds were not evaluated.

The sensitivity of the results to
subject partition selection remains unknown.

#### Validation-Based Model Selection

The best model was selected using
validation Cohen's kappa.

The held-out test partition was not
evaluated during this extended baseline
experiment.

An earlier smoke test evaluated the
test partition.

Therefore, the test partition should
not be described as completely unseen
throughout the broader research project.

Future model development should avoid
using test results for architecture
or hyperparameter selection.

#### No Independent Metric Recalculation

The corrected verifier established
consistency of the recorded metrics
across the inspected artifacts.

It did not independently regenerate
validation predictions or recalculate
the validation metrics from those
predictions.

#### No Alternative Classifier Evaluation

The extended baseline evaluated only
the existing all_patch_reps classifier.

Alternative classifier parameter counts
were calculated analytically.

Their predictive performance, training
runtime, and memory requirements were
not experimentally compared.

#### No Statistical Significance Analysis

The experiment did not establish
confidence intervals or statistical
significance for the observed
validation performance differences.

The reported metrics are descriptive
results from the specified experiment.

#### No Extended Baseline Resume Experiment

The latest checkpoint contains the
information expected by the resumable
training implementation.

However, the extended baseline checkpoint
was not independently restored and used
to resume training.

Successful structural verification does
not establish successful resumption.

#### No Direct Gradient Measurement

The explanation for the missing
mask encoding optimizer state was
supported by independent parameter
mapping and source-code analysis.

The original training gradients were
not directly recorded.

#### No Exact Published Benchmark Reproduction

The experiment used a locally prepared
PhysioNet-MI dataset and a specified
subject-separated evaluation protocol.

Exact equivalence to the original
EEGMamba authors' benchmark configuration
has not been established.

The results should be described as an
independent downstream baseline rather
than an exact reproduction of a
published benchmark.

### 14.13 Established Findings Versus Research Hypotheses

| Research statement | Evidence status |
|---|---|
| The 50-epoch training experiment completed | Established |
| Best validation balanced accuracy was approximately 54.67 percent | Recorded and internally verified |
| Best validation epoch was 11 | Established from recorded history |
| Training loss decreased by approximately 71.70 percent | Established from recorded history |
| The classifier contains approximately 92.62 percent of model parameters | Established by parameter analysis |
| The missing optimizer state maps to mask_encoding | Independently verified |
| The unused parameter explains the missing optimizer state | Supported by source-code analysis |
| The checkpoint passed the defined structural verification | Established |
| All eight evidence fingerprints matched | Established |
| The existing classifier causes overfitting | Not established |
| A smaller classifier improves generalization | Untested hypothesis |
| Pretraining improves data efficiency | Untested hypothesis |
| The extended baseline is exactly reproducible | Not established |
| The extended baseline achieves superior test performance | Not established |
| The proposed research direction is novel | Not established |

This distinction prevents preliminary
observations from being presented as
confirmed causal findings.

### 14.14 Research Findings Conclusion

The extended baseline investigation
established a documented and structurally
verified experimental reference for
EEGMamba downstream motor imagery
classification.

The experiment identified a substantial
classification head parameter count
and a potential limitation in
cross-subject generalization.

These observations provide motivation
for controlled investigation of
parameter-efficient classification
heads and data-efficient transfer
learning.

The investigation did not establish
the superiority of a new architecture,
a causal explanation for validation
performance limitations, or a novel
research contribution.

The next research stage should evaluate
alternative configurations under
consistent experimental conditions
while preserving subject separation,
validation-based model selection,
and transparent evidence reporting.

The proposed future research directions
are documented in Section 15.

## 15. Future Research Directions

### 15.1 Research Motivation

The extended baseline investigation
identified two important observations.

First, the existing all_patch_reps
classification head contains approximately
92.62 percent of the complete downstream
model parameters.

Second, the training loss approached
the theoretical label-smoothed cross-entropy
minimum without a corresponding sustained
improvement in validation performance.

These observations motivate further
investigation of parameter efficiency
and cross-subject generalization.

They do not establish that the existing
classification head causes poor
generalization or that reducing its
parameter count will improve accuracy.

Controlled experiments are required
to investigate these hypotheses.

### 15.2 Proposed Research Direction

The provisional research title is:

    Efficient EEGMamba:
    Lightweight Classification Heads and
    Data-Efficient Transfer Learning for
    Cross-Subject Motor Imagery Decoding

The proposed research will investigate
whether pretrained EEGMamba representations
can support effective motor imagery
classification with fewer downstream
parameters and fewer labeled training
subjects.

The research title and scope remain
provisional until the literature review
and preliminary comparative experiments
have been completed.

### 15.3 Proposed Research Questions

The following research questions will
guide the next experimental stage.

RQ1:

How does classification head architecture
affect predictive performance and
parameter efficiency when using the
existing EEGMamba backbone?

RQ2:

Can a lightweight classification head
maintain or improve cross-subject motor
imagery classification performance
relative to the existing all_patch_reps
baseline?

RQ3:

How does pretrained EEGMamba performance
change as the number of labeled training
subjects decreases?

RQ4:

How do full fine-tuning, frozen-backbone
training, and parameter-efficient
fine-tuning compare under limited
training data conditions?

RQ5:

What trade-offs exist between predictive
performance, parameter count, training
runtime, memory consumption, and
inference efficiency?

These questions represent proposed
research objectives rather than
established experimental findings.

### 15.4 Existing Classification Head Comparison

The existing downstream model implementation
provides four classification head options.

The first research priority is to
evaluate these existing alternatives
before introducing a new architecture.

The analytically calculated parameter
counts are:

| Classifier | Head parameters | Total model parameters |
|---|---:|---:|
| all_patch_reps | 41121804 | 44399047 |
| all_patch_reps_twolayer | 10241004 | 13518247 |
| all_patch_reps_onelayer | 204804 | 3482047 |
| avgpooling_patch_reps | 804 | 3278047 |

The total parameter counts assume the
same 3277243-parameter EEGMamba backbone
and four output classes.

The existing all_patch_reps classifier
will serve as the reference configuration.

The alternative classifier parameter
counts have been calculated analytically.

Their instantiated parameter counts
should be independently verified before
the comparative training experiments.

No predictive performance results are
currently available for these three
alternative classification heads.

### 15.5 Proposed Controlled Comparison Protocol

The initial classifier comparison
should preserve the extended baseline
configuration wherever practical.

The proposed controlled settings are:

| Experimental setting | Proposed value |
|---|---|
| Dataset | PhysioNet-MI |
| Training subjects | 70 |
| Validation subjects | 19 |
| Test subjects | 20 |
| Input dimensions | 64 x 4 x 200 |
| Output classes | 4 |
| Training epochs | 50 |
| Batch size | 32 |
| Initial backbone learning rate | 0.0001 |
| Initial classifier learning rate | 0.0005 |
| Optimizer | AdamW |
| Weight decay | 0.05 |
| Label smoothing | 0.1 |
| Dropout | 0.1 where applicable |
| Backbone initialization | Existing pretrained weights |
| Backbone fine-tuning | Enabled |
| Scheduler | Cosine annealing |
| Model selection | Maximum validation kappa |
| Test evaluation during development | Disabled |

The initial comparison should change
the classification head while retaining
the remaining applicable training
configuration.

Some classifier implementations have
different activation and dropout
structures.

Consequently, this comparison evaluates
the existing classifier configurations
as complete architectural alternatives.

It does not isolate parameter count
as the only architectural difference.

The common optimization configuration
provides a controlled initial comparison.

It does not guarantee that the same
hyperparameters are optimal for every
classifier architecture.

Subsequent architecture-specific
hyperparameter optimization should
use comparable validation-based
search budgets.

### 15.6 Repeated Training Experiments

The extended baseline experiment
used a single random seed.

Future comparative experiments should
include multiple independent training
executions.

An initial proposed seed configuration
is:

    3407
    42
    123

These seeds are provisional experimental
design choices.

The same seed set should be applied
to each classifier configuration.

The existing 50-epoch baseline may
serve as the seed-3407 reference
provided that the relevant experimental
conditions remain consistent.

For each configuration, the following
results should be reported:

- Individual run results.
- Mean validation balanced accuracy.
- Mean validation Cohen's kappa.
- Mean validation weighted F1 score.
- Standard deviation across runs.
- Best-model selection epoch.
- Training runtime.
- Parameter count.
- Computational resource measurements.

Three random seeds provide an initial
estimate of training variability.

They do not necessarily provide
sufficient statistical power for
strong comparative conclusions.

Additional repetitions should be
considered when performance differences
are small or variability is substantial.

### 15.7 Proposed Lightweight Classifier Investigation

The existing average-pooling classifier
reduces the complete channel and temporal
patch representation to a single
200-dimensional feature vector.

This design substantially reduces
the classification head parameter count.

However, global pooling may discard
information associated with individual
EEG channels and temporal patches.

The existing classifier comparison
should determine whether this potential
information loss affects predictive
performance.

If justified by the experimental
results and literature review,
additional lightweight classifier
designs may be investigated.

Potential designs include:

- Temporal pooling with channel
  information retained.
- Spatial pooling with temporal
  information retained.
- Learnable attention-based pooling.
- Compact spatial-temporal feature
  aggregation.

These designs are research candidates.

They have not been implemented or
experimentally evaluated as part of
the extended baseline investigation.

### 15.8 Analytical Lightweight Classifier Examples

The EEGMamba backbone produces a
feature representation with dimensions:

    B x 64 x 4 x 200

Here, B represents the batch size.

The remaining dimensions represent
64 EEG channels, four temporal patches,
and 200 features per patch.

The following analytical examples
assume a single linear output layer
with four output classes.

#### Temporal Pooling

Averaging across the four temporal
patches produces:

    B x 64 x 200

Flattening the remaining dimensions
produces 12800 features per sample.

The linear classifier parameter count
would be:

    12800 x 4 + 4 = 51204

This design retains channel-specific
feature representations while averaging
the temporal patch dimension.

#### Spatial Pooling

Averaging across the 64 EEG channels
produces:

    B x 4 x 200

Flattening the remaining dimensions
produces 800 features per sample.

The linear classifier parameter count
would be:

    800 x 4 + 4 = 3204

This design retains temporal patch
representations while averaging the
channel dimension.

#### Global Pooling

Averaging across both the channel
and temporal patch dimensions produces:

    B x 200

The linear classifier parameter count
is:

    200 x 4 + 4 = 804

This corresponds to the parameter
count of the existing average-pooling
classification head.

#### Attention-Based Pooling

Learnable attention-based pooling
may provide a mechanism for assigning
different importance to channel or
temporal representations.

Its parameter count depends on the
specific attention architecture.

No definitive parameter count can
be established until the design
has been specified.

These analytical examples do not
establish predictive performance,
computational efficiency, or
research novelty.

### 15.9 Proposed Data-Efficient Transfer Learning

A second major research direction
is to investigate performance under
reduced labeled training data.

The existing training partition
contains 70 subjects.

The proposed initial training subject
configurations are:

| Training fraction | Training subjects |
|---|---:|
| 10 percent | 7 |
| 20 percent | 14 |
| 40 percent | 28 |
| 60 percent | 42 |
| 80 percent | 56 |
| 100 percent | 70 |

Training subsets should be selected
at the subject level rather than
by randomly mixing individual samples
across subjects.

The validation and test subject
partitions should remain fixed during
the initial comparison.

The selected training subject IDs
should be recorded for every experiment.

Repeated subject subset selections
should be used to reduce dependence
on a particular group of subjects.

Where practical, nested training
subsets should be constructed within
each subject sampling repetition.

This allows smaller training subsets
to remain contained within the
corresponding larger subsets.

The actual sample counts and class
distributions should be recorded
for each training subset.

The proposed experiments should
distinguish variability caused by
training initialization from variability
caused by subject subset selection.

### 15.10 Proposed Transfer Learning Comparisons

The data-efficient transfer learning
investigation should compare the
following training strategies.

#### Random Initialization

Train the downstream model without
loading pretrained backbone weights.

This provides a reference for assessing
the contribution of pretraining.

#### Pretrained Full Fine-Tuning

Initialize the backbone using the
existing pretrained EEGMamba weights
and enable backbone fine-tuning.

This corresponds to the extended
baseline transfer learning strategy.

#### Frozen Pretrained Backbone

Initialize the backbone using the
pretrained weights and freeze its
parameters.

Train only the downstream classifier.

This evaluates the usefulness of
the pretrained representations without
backbone parameter updates.

#### Parameter-Efficient Fine-Tuning

Investigate selected trainable backbone
components or low-rank adaptation
methods if justified by the preceding
experimental results.

Possible low-rank adaptation ranks
include 4, 8, and 16.

These ranks are preliminary design
candidates rather than finalized
experimental settings.

The compatibility of parameter-efficient
fine-tuning methods with the existing
Mamba-based implementation must be
investigated before implementation.

The existing command-line Boolean
argument handling should also be
reviewed before conducting frozen
or randomly initialized experiments.

The effective configuration must be
verified from the runtime log rather
than inferred solely from command-line
argument text.

### 15.11 Training Budget Considerations

Reducing the number of training
subjects also reduces the number
of training batches per epoch.

Consequently, a fixed 50-epoch schedule
does not provide the same number of
optimizer updates across different
training subset sizes.

The learning rate scheduler duration
may also change with the number of
training batches.

Future data-efficiency experiments
should explicitly document whether
comparisons use:

- A fixed number of training epochs.
- A fixed number of optimizer updates.
- A fixed computational budget.

These approaches address different
research questions.

A fixed-epoch comparison evaluates
performance after a consistent number
of passes through the available data.

A fixed-update comparison provides
a more consistent optimization step
budget but may repeatedly expose
smaller training subsets to the model.

The initial protocol should be
specified before examining comparative
performance results.

### 15.12 Proposed Evaluation Metrics

Future experiments should evaluate
both predictive performance and
computational efficiency.

Predictive performance measurements
should include:

- Balanced accuracy.
- Cohen's kappa.
- Weighted F1 score.
- Macro F1 score.
- Per-class recall.
- Confusion matrices.
- Subject-level performance.
- Training classification accuracy.
- Training and validation loss.

Computational efficiency measurements
should include:

- Total model parameters.
- Trainable model parameters.
- Classification head parameters.
- Training runtime.
- Time per epoch.
- Peak host memory.
- Peak GPU memory.
- Checkpoint storage requirements.
- Inference latency.
- Inference throughput.

GPU memory should be measured directly
using an appropriate GPU memory
measurement procedure.

Slurm MaxRSS should continue to be
reported separately as host memory.

Inference measurements should use
consistent hardware, batch sizes,
warm-up procedures, and synchronization.

Parameter reduction alone should not
be interpreted as proof of faster
training or inference.

### 15.13 Statistical Evaluation and Generalization

Future comparative experiments should
report uncertainty alongside average
performance measurements.

Repeated training runs should be
used to characterize variability
across random initializations.

Subject-level evaluation should be
used to characterize variability
across held-out subjects.

Where appropriate, confidence intervals
should be estimated using procedures
that account for the subject-level
dependence of EEG samples.

Individual EEG windows from the same
subject should not automatically
be treated as statistically independent
observations.

Paired comparisons should be considered
when different models are evaluated
on the same subjects.

Statistical procedures and primary
evaluation metrics should be specified
before final comparative evaluation.

The required number of training
repetitions should be reconsidered
after preliminary variability estimates
become available.

### 15.14 Test Partition Protection

The existing test partition contains
20 subjects and 1803 samples.

The extended baseline experiment
did not evaluate this partition.

However, an earlier smoke test
evaluated the test partition.

This previous exposure must remain
documented.

Future classifier selection, architecture
development, and hyperparameter tuning
should use the training and validation
partitions only.

The final experimental protocol and
model configurations should be fixed
before the planned final test evaluation.

If a completely untouched final
evaluation is required, an additional
independent dataset or appropriately
reserved evaluation cohort should
be considered.

Repeated test-driven model selection
should be avoided.

### 15.15 Additional Baseline Comparisons

A broader comparative investigation
may include other established EEG
classification architectures.

Potential comparison candidates include:

- EEGNet.
- CBraMod.
- Other relevant motor imagery
  classification architectures.

The final selection should be based
on the literature review, implementation
availability, and compatibility with
the proposed evaluation protocol.

Where feasible, competing models
should be evaluated using the same
subject partitions and comparable
training conditions.

Published results obtained using
different datasets, preprocessing
procedures, or subject partitions
should not be treated as directly
equivalent experimental comparisons.

### 15.16 Literature Review and Research Novelty

The proposed lightweight classifier
and data-efficient transfer learning
directions require a systematic
literature investigation.

The literature review should examine:

- EEG foundation models.
- Mamba-based EEG architectures.
- Motor imagery classification.
- Cross-subject EEG generalization.
- Lightweight classification heads.
- Spatial and temporal pooling.
- Parameter-efficient fine-tuning.
- Low-data EEG transfer learning.

The review should identify existing
methods, reported limitations, and
unresolved research questions.

Particular attention should be given
to whether the proposed classifier
designs or transfer learning strategies
have already been investigated.

The existence of a smaller classifier
does not establish a novel research
contribution.

Research novelty must be evaluated
relative to the relevant existing
literature and experimental evidence.

### 15.17 Proposed Research Execution Sequence

The next research stage should
proceed incrementally.

Phase 1:

Verify the parameter counts and
forward compatibility of all four
existing classifier configurations.

Phase 2:

Conduct an initial controlled
50-epoch comparison of the existing
classification heads.

Phase 3:

Repeat the classifier comparison
using multiple random seeds.

Phase 4:

Analyze predictive performance,
parameter efficiency, computational
requirements, and subject-level
generalization.

Phase 5:

Complete the targeted literature
review and determine whether a new
lightweight classifier is justified.

Phase 6:

If justified, implement and evaluate
selected lightweight classifier
candidates.

Phase 7:

Conduct data-efficient transfer
learning experiments using reduced
training subject subsets.

Phase 8:

Investigate frozen-backbone and
parameter-efficient fine-tuning
strategies where appropriate.

Phase 9:

Finalize the experimental protocol
and conduct the planned final
evaluation.

Phase 10:

Consolidate the experimental evidence,
statistical analysis, limitations,
and research conclusions.

Each phase should preserve its
configuration, execution logs,
metrics, and relevant integrity
records.

The sequence may be revised based
on experimental findings, literature
evidence, computational constraints,
and faculty guidance.

### 15.18 Future Research Conclusion

The extended baseline experiment
provides a documented starting point
for investigating efficient EEGMamba
downstream classification.

The immediate research priority is
to compare the existing classifier
architectures before introducing
a new model design.

Subsequent experiments may investigate
lightweight feature aggregation and
data-efficient transfer learning.

The proposed research should evaluate
predictive performance together with
parameter efficiency, computational
requirements, and cross-subject
generalization.

No superiority, causal explanation,
or research novelty is claimed at
this stage.

The reproducibility files and execution
commands for the completed extended
baseline investigation are documented
in Section 16.

## 16. Reproducibility Files and Execution Commands

### 16.1 Reproducibility Documentation Objective

This section consolidates the source files,
computational environment, dataset locations,
execution commands, and experimental evidence
associated with the extended baseline
investigation.

The objective is to support transparent
inspection and future experimental repetition.

The documented procedures do not constitute
a guarantee of exact numerical or bitwise
reproducibility.

The commands in this section are retained
as execution references.

### 16.2 Repository Information

The EEGMamba implementation was maintained
in the following Git repository:

    https://github.com/ChotanSharma/EEGMamba.git

The Clipper repository location was:

    /mnt/projects/duant_project/chotan_project/EEGMamba

The working Git branch was:

    quick-example-fix

The recorded Git commit at the time
of extended baseline training was:

    71ab90984f3795500e539781f8f478ad51346057

The training submission script was
present as an untracked local file
when the baseline experiment was executed.

Consequently, the recorded Git commit
alone does not identify every local
file used during the experiment.

The new training, diagnostic, and
verification scripts should be preserved
in a subsequent documentation commit.

### 16.3 Clipper Connection and Environment

The Clipper login command was:

    ssh sharmach@port.clipper.gvsu.edu

The repository working directory
can be selected using:

    cd /mnt/projects/duant_project/chotan_project/EEGMamba

The Conda environment can be activated
using:

    module load miniconda3/25.5.1

    source "$(conda info --base)/etc/profile.d/conda.sh"

    conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

The recorded software versions were:

| Software | Recorded version |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.7.1+cu118 |
| mamba-ssm | 2.3.2.post1 |
| causal-conv1d | 1.6.2.post1 |

The software environment can be
inspected using:

    python --version

    python -m pip show torch mamba-ssm causal-conv1d

    conda list

GPU availability can be inspected
from an allocated GPU compute node
using:

    nvidia-smi

The Mamba-dependent model imports
may require an appropriate GPU-enabled
computational environment.

GPU training and model reconstruction
should be performed through the
appropriate Clipper compute allocation.

The listed software versions are
not a complete environment lockfile.

Exact recreation of every installed
dependency has not been established.

### 16.4 Dataset and Pretrained Weight Locations

The raw PhysioNet-MI dataset was
obtained from:

    https://physionet.org/content/eegmmidb/1.0.0/

The local raw dataset directory was:

    /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/raw

The processed dataset directory was:

    /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/processed

The processed dataset contained
the following LMDB files:

    data.mdb
    lock.mdb

The pretrained EEGMamba weights
were located at:

    pretrained_weights/pretrained_weights.pth

The dataset and pretrained weight
files must be available before
repeating the training experiment.

The eight-file research evidence
manifest does not include fingerprints
for the raw dataset, processed dataset,
or pretrained foundation weights.

A future reproducibility package
should consider recording additional
dataset and pretrained weight
integrity fingerprints.

### 16.5 Core Implementation Files

The following implementation files
were relevant to the extended
baseline experiment.

| File | Purpose |
|---|---|
| finetune_main_clipper.py | Downstream training entry point and configuration |
| finetune_trainer_clipper.py | Training, validation, model selection, and checkpoint management |
| training_checkpoint_clipper.py | Atomic checkpoint saving and RNG state management |
| models/model_for_physio.py | PhysioNet downstream model and classifier definitions |
| models/eegmamba.py | EEGMamba backbone and patch embedding |
| datasets/physio_dataset_clipper.py | PhysioNet dataset loading |
| preprocessing/preprocessing_for_finetuning/preprocessing_physio_clipper.py | Adapted PhysioNet preprocessing |

The model architecture was not
modified during the extended
baseline investigation.

The verifier correction was applied
to the experiment-specific checkpoint
verification script rather than
the training implementation.

### 16.6 Extended Baseline Research Files

The following files were created
or updated for the extended baseline
investigation.

| File | Purpose |
|---|---|
| train_physio_baseline.slurm | Extended baseline training submission |
| verify_physio_baseline.slurm | Checkpoint verification submission |
| verify_physio_baseline_checkpoint.py | Structural and internal consistency verification |
| inspect_physio_optimizer.py | Optimizer state diagnostic inspection |
| inspect_physio_optimizer.slurm | Optimizer diagnostic submission |
| verify_physio_optimizer_mapping.py | Independent optimizer parameter mapping |
| verify_physio_optimizer_mapping.slurm | Independent mapping submission |
| experiments/physionet_mi_extended_baseline.sha256 | Eight-file evidence integrity manifest |
| experiments/physionet_mi_extended_baseline.md | Extended baseline experimental documentation |

The original checkpoint verifier
was also preserved locally as:

    verify_physio_baseline_checkpoint.py.bak

The backup preserves the original
verification condition that produced
the initial assertion failure.

The backup should not be confused
with the corrected verification script.

### 16.7 Baseline Training Submission

The extended baseline training
experiment was submitted using:

    sbatch train_physio_baseline.slurm

The actual training job ID was:

    862447

The training submission requested:

| Resource | Requested value |
|---|---|
| Slurm account | duant |
| Partition | short-gpu |
| GPU | One NVIDIA H100 NVL |
| Nodes | 1 |
| Tasks | 1 |
| CPUs per task | 4 |
| Host memory | 32 GiB |
| Wall time | 1 hour |

The submission script created an
experiment-specific model directory
using the assigned Slurm job ID.

The directory naming convention was:

    checkpoints/physio_baseline_${SLURM_JOB_ID}

The original experiment directory was:

    checkpoints/physio_baseline_862447

A subsequent submission will receive
a different Slurm job ID and should
generate a separate experiment directory.

The original experiment directory
should not be overwritten.

### 16.8 Effective Baseline Training Command

The following command represents
the effective training configuration
used by the baseline submission script.

    python -u finetune_main_clipper.py \
        --downstream_dataset PhysioNet-MI \
        --datasets_dir /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/processed \
        --foundation_dir pretrained_weights/pretrained_weights.pth \
        --model_dir "$MODEL_DIR" \
        --cuda 0 \
        --epochs 50 \
        --batch_size 32 \
        --num_of_classes 4 \
        --num_workers 0 \
        --lr 0.0001 \
        --seed 3407 \
        --weight_decay 0.05 \
        --optimizer AdamW \
        --clip_value 1 \
        --dropout 0.1 \
        --label_smoothing 0.1 \
        --classifier all_patch_reps \
        --skip_test

The MODEL_DIR variable was defined
by the Slurm submission script.

The effective runtime configuration
also included the following defaults:

    multi_lr=True
    frozen=False
    use_pretrained_weights=True
    resume=None
    stop_after_epoch=None

The effective runtime configuration
was recorded in the training log
and checkpoint.

The existing Boolean command-line
argument implementation should be
reviewed before attempting to change
pretraining or freezing behavior.

The baseline was a fresh training
execution rather than a resumed
four-epoch experiment.

### 16.9 Job Monitoring and Accounting

A submitted Slurm job can be monitored
using:

    squeue -j JOB_ID

Here, JOB_ID must be replaced with
the actual assigned job identifier.

The original training job was
inspected using its recorded job ID.

A consolidated accounting query for
the five investigation jobs is:

    sacct -j 862447,863092,863255,863266,863271 \
        --format=JobID,JobName,Partition,State,ExitCode,Elapsed,MaxRSS,NodeList

The computational job records were:

| Job ID | Purpose | State | Exit code |
|---|---|---|---|
| 862447 | Extended baseline training | COMPLETED | 0:0 |
| 863092 | Original checkpoint verification | FAILED | 1:0 |
| 863255 | Optimizer diagnostic | COMPLETED | 0:0 |
| 863266 | Independent optimizer mapping | COMPLETED | 0:0 |
| 863271 | Corrected checkpoint verification | COMPLETED | 0:0 |

Historical accounting records may
depend on the cluster's accounting
retention policy.

The preserved computational logs
provide additional execution evidence.

### 16.10 Training Result Inspection

The original training log can be
inspected using:

    less logs/physio-baseline-862447.out

The generated training artifacts
can be inspected using:

    ls -lh checkpoints/physio_baseline_862447/

The recorded training metrics
can be inspected using:

    cat checkpoints/physio_baseline_862447/training_metrics.csv

The CSV contains the recorded
metrics for all 50 epochs.

The best validation epoch was 11.

The final completed training
epoch was 50.

The test evaluation was intentionally
disabled for this experiment.

### 16.11 Original Verification Failure Reference

The original checkpoint verification
job was submitted using:

    sbatch verify_physio_baseline.slurm

At that time, the verification
Python script contained the original
optimizer state assertion.

The actual failed job ID was:

    863092

The preserved failure log is:

    logs/baseline-verify-863092.out

The original verification script
was preserved locally as:

    verify_physio_baseline_checkpoint.py.bak

The original failed verification
can be inspected using:

    cat logs/baseline-verify-863092.out

The original assertion failure
should be interpreted in the context
of the subsequent optimizer diagnostic
and source-code investigation.

Submitting the current corrected
verification script will not reproduce
the original assertion condition.

Reproducing the historical failure
would require the original verifier
in an appropriately isolated execution.

The corrected verifier should not
be replaced merely to recreate
the historical failure.

### 16.12 Optimizer Diagnostic Execution

The optimizer diagnostic job
was submitted using:

    sbatch inspect_physio_optimizer.slurm

The actual diagnostic job ID was:

    863255

The diagnostic Python script
inspected the original latest
training checkpoint.

The corresponding diagnostic command
is:

    python -u inspect_physio_optimizer.py \
        checkpoints/physio_baseline_862447/latest_checkpoint.pth

The preserved diagnostic log
can be inspected using:

    cat logs/optimizer-inspect-863255.out

The diagnostic investigation
identified 121 registered optimizer
parameter IDs and 120 initialized
optimizer states.

Optimizer state ID 0 was missing.

No unexpected optimizer state IDs
were identified.

The diagnostic inspection did not
independently establish the parameter
identity associated with ID 0.

### 16.13 Independent Optimizer Mapping Execution

The independent parameter mapping
job was submitted using:

    sbatch verify_physio_optimizer_mapping.slurm

The actual mapping job ID was:

    863266

The corresponding Python command is:

    python -u verify_physio_optimizer_mapping.py \
        checkpoints/physio_baseline_862447/latest_checkpoint.pth

The mapping procedure reconstructed
the model and optimizer parameter
group structure.

The model and checkpoint inspection
were performed on the CPU within
a GPU-enabled compute allocation.

The preserved mapping log can be
inspected using:

    cat logs/optimizer-mapping-863266.out

The independent mapping established
that optimizer parameter ID 0
corresponded to:

    backbone.patch_embedding.mask_encoding

The procedure did not perform
training, gradient calculation,
or optimizer updates.

### 16.14 Corrected Checkpoint Verification Execution

After the targeted verifier correction,
the checkpoint verification job
was submitted again using:

    sbatch verify_physio_baseline.slurm

The actual successful verification
job ID was:

    863271

The corresponding Python command is:

    python -u verify_physio_baseline_checkpoint.py \
        checkpoints/physio_baseline_862447

The verification submission script
also checks the three original
training artifact SHA-256 fingerprints.

The preserved successful verification
log can be inspected using:

    cat logs/baseline-verify-863271.out

The corrected verification completed
49 individual verification checks
successfully.

All three original training artifact
fingerprints matched their recorded
reference values.

The verifier is specific to the
extended baseline configuration.

Its expected epoch count, parameter
counts, optimizer state conditions,
and recorded metric values should
not be assumed to apply to future
classifier experiments.

A generalized verifier would require
appropriate configuration-dependent
verification conditions.

### 16.15 Research Evidence Integrity Verification

The complete research evidence
manifest is located at:

    experiments/physionet_mi_extended_baseline.sha256

The manifest can be inspected using:

    cat -n experiments/physionet_mi_extended_baseline.sha256

The complete evidence integrity
verification command is:

    sha256sum -c experiments/physionet_mi_extended_baseline.sha256

The command should be executed
from the EEGMamba repository root.

All eight evidence files must be
available at their recorded paths.

The original manifest verification
confirmed eight matching fingerprints.

The command verifies file contents
relative to the recorded reference
fingerprints.

It does not independently repeat
the training experiment or recalculate
the recorded predictive metrics.

### 16.16 Experimental Evidence Locations

The five preserved computational
logs are:

    logs/physio-baseline-862447.out
    logs/baseline-verify-863092.out
    logs/optimizer-inspect-863255.out
    logs/optimizer-mapping-863266.out
    logs/baseline-verify-863271.out

The three original training
artifacts are:

    checkpoints/physio_baseline_862447/best_model.pth
    checkpoints/physio_baseline_862447/latest_checkpoint.pth
    checkpoints/physio_baseline_862447/training_metrics.csv

The logs and checkpoints remain
stored in the Clipper project
filesystem.

The repository configuration excludes
these directories from Git tracking.

The experimental documentation
and SHA-256 manifest preserve
references to these files.

They do not contain copies of
the original evidence files.

### 16.17 Previous Experimental Documentation

The extended baseline investigation
builds upon the previously documented
PhysioNet-MI smoke test and three-way
reproducibility investigation.

The earlier documentation files are:

    experiments/physionet_mi_smoke_test.md

    experiments/physionet_mi_reproducibility_analysis.md

These documents provide additional
context for dataset preparation,
initial downstream training,
checkpoint management, and numerical
reproducibility limitations.

The current extended baseline
documentation is:

    experiments/physionet_mi_extended_baseline.md

The three documents should be
interpreted as records of distinct
but related experimental stages.

The earlier four-epoch reproducibility
results should not be treated as
proof of exact reproducibility
for the extended 50-epoch experiment.

### 16.18 Version Control Preservation Plan

The intended version control scope
for the extended baseline investigation
includes seven research scripts,
one integrity manifest, and one
experimental documentation file.

The original training artifacts
and computational logs should remain
outside Git tracking.

The original verifier backup should
remain preserved locally.

The proposed repository inspection
commands are:

    git status --short

    git branch -vv

    git log -1 --oneline

The intended files should be reviewed
and staged explicitly.

Unrelated backup files should not
be included automatically.

The staged changes should be
inspected using:

    git diff --cached --stat

    git diff --cached --check

    git diff --cached --name-only

The commit and GitHub synchronization
should occur only after completing
the final documentation and source
file review.

At the time this section was written,
the new extended baseline research
files had not yet been committed
or synchronized with GitHub.

### 16.19 Reproducibility Limitations

Repeating the documented commands
requires access to the necessary
source files, dataset, pretrained
weights, computational environment,
and Slurm resources.

The documented software versions
do not capture every installed
dependency or system configuration.

The experiment used one random seed
and one subject-separated dataset
partition.

The extended baseline was not
independently repeated.

The latest checkpoint was not
independently restored to resume
the extended baseline training.

The previous reproducibility
investigation identified numerical
differences between independent
training executions despite matching
recorded validation metrics.

Consequently, identical configuration
values should not be interpreted
as a guarantee of identical
model weights or optimizer states.

Future experimental repetitions
should record their own job IDs,
software environment, configuration,
metrics, computational measurements,
and evidence fingerprints.

The experiment-specific verifier
should be adapted appropriately
before verifying a different
experimental configuration.

### 16.20 Extended Baseline Investigation Conclusion

The extended baseline investigation
successfully completed a 50-epoch
EEGMamba downstream training experiment
using the locally prepared PhysioNet-MI
dataset.

The investigation established the
following recorded results:

| Research measurement | Result |
|---|---|
| Completed training epochs | 50 |
| Best validation epoch | 11 |
| Best validation balanced accuracy | 0.5466673021542333 |
| Best validation Cohen's kappa | 0.3956050096185315 |
| Best validation weighted F1 | 0.546715991502862 |
| Total model parameters | 44399047 |
| Classification head parameters | 41121804 |
| Registered optimizer parameter IDs | 121 |
| Initialized optimizer states | 120 |
| Optimizer update counter | 9850 |
| Successful checkpoint verification checks | 49 |
| Matching research evidence fingerprints | 8 of 8 |

The initial checkpoint verification
failure was investigated through
optimizer state inspection, independent
parameter mapping, and source-code
analysis.

The resulting targeted verifier
correction enabled successful
structural and internal consistency
verification without modifying
the original training artifacts.

The investigation identified a
substantial classification head
parameter count and motivated
further research into efficient
downstream classification.

The completed experiment provides
a documented baseline for future
controlled classifier comparisons
and data-efficient transfer
learning investigations.

The results do not establish
architecture superiority, exact
numerical reproducibility, final
held-out test performance, or
research novelty.

These questions remain subjects
for subsequent research.

---

End of extended baseline experimental documentation.
