# Image Captioning with Visual Attention

## Overview

This project implements an encoder-decoder architecture for automatic image captioning using PyTorch.

A pretrained ResNet-50 extracts visual features from input images, while an LSTM-based decoder generates natural language descriptions word by word.

The project investigates three aspects of image captioning:

- Spatial visual attention
- Greedy decoding versus beam search
- Horizontal flipping as a data augmentation strategy

The best-performing configuration achieves a test BLEU-4 score of 0.2198 using visual attention and beam search with a beam width of 3.

## Dataset

The project uses the Flickr8k dataset with the Karpathy dataset split.

| Split | Images | Reference Captions |
|---|---:|---:|
| Training | 6,000 | 30,000 |
| Validation | 1,000 | 5,000 |
| Test | 1,000 | 5,000 |
| Total | 8,000 | 40,000 |

Each image is associated with five human-written descriptions.

During training, each image-caption pair is treated as a separate training sample. During validation and testing, generated captions are evaluated against all five reference captions.

### Dataset Sources

- [Flickr8k on Kaggle](https://www.kaggle.com/datasets/adityajn105/flickr8k)
- [Flickr Dataset on GitHub](https://github.com/awsaf49/flickr-dataset)
- [Karpathy Dataset Splits](https://www.kaggle.com/datasets/shtvkumar/karpathy-splits)

### Data Preprocessing

- Resize images to 224 × 224.
- Normalize images using ImageNet statistics.
- Construct the vocabulary using training captions only.
- Retain words appearing at least five times.
- Convert captions into token sequences.
- Dynamically pad captions within each batch.
- Preserve multiple reference captions for evaluation.

Four special tokens are included in the vocabulary:

| Token | Purpose |
|---|---|
| `<pad>` | Sequence padding |
| `<start>` | Beginning of a caption |
| `<end>` | End of a caption |
| `<unk>` | Unknown or infrequent words |

## Model Architecture

The image captioning system follows a CNN-LSTM encoder-decoder architecture.

```text
Input Image (224 × 224 × 3)
             |
             v
    Pretrained ResNet-50
             |
             v
  Spatial Features (49 × 2048)
             |
             v
  Global Features / Visual Attention
             |
             v
        LSTM Decoder
             |
             v
      Vocabulary Projection
             |
             v
       Generated Caption
```

### Image Encoder

The encoder uses an ImageNet-pretrained ResNet-50 with its final average pooling and fully connected layers removed.

The resulting spatial feature map contains 49 spatial locations, each represented by a 2,048-dimensional feature vector.

The encoder remains frozen during all three training experiments.

### Baseline Decoder

The baseline decoder follows the general Show and Tell approach.

Global image features are used to initialize the LSTM hidden and cell states. The decoder then generates captions sequentially using word embeddings and recurrent hidden states.

### Attention-Based Decoder

The attention-based decoder follows the Show, Attend and Tell approach.

Instead of relying exclusively on a global image representation, the decoder dynamically aggregates spatial image features at each generation step.

The additive attention mechanism is defined as:

$$
e_{t,i} = v^\top \tanh(W_f f_i + W_h h_{t-1})
$$

$$
\alpha_{t,i} =
\frac{\exp(e_{t,i})}
{\sum_j \exp(e_{t,j})}
$$

$$
c_t = \sum_i \alpha_{t,i} f_i
$$

where:

- \(f_i\) represents the visual feature at spatial location \(i\).
- \(h_{t-1}\) represents the previous decoder hidden state.
- \(\alpha_{t,i}\) represents the attention weight.
- \(c_t\) represents the context vector.

The context vector is combined with the current word embedding and passed to the recurrent decoder.

## Implementation

- ImageNet-pretrained ResNet-50 encoder
- LSTM-based sequence decoder
- Additive spatial attention
- Teacher forcing during training
- Cross-entropy loss with padding tokens ignored
- Gradient clipping
- Dynamic sequence padding
- Training-only vocabulary construction
- Greedy decoding
- Beam search decoding
- Horizontal flip augmentation
- Validation-based checkpoint selection
- Corpus-level BLEU-4 evaluation
- Automated caption generation and visualization

## Experimental Setup

Three models are trained using a shared training configuration.

| Parameter | Value |
|---|---|
| Epochs | 20 per model |
| Batch size | 32 |
| Decoder learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Word embedding dimension | 512 |
| LSTM hidden dimension | 1,024 |
| Dropout | 0.2 |
| Gradient clipping norm | 5.0 |
| Maximum decoding length | 30 |
| Minimum vocabulary frequency | 5 |
| Encoder fine-tuning | Disabled |
| Training samples | 30,000 image-caption pairs |
| Validation samples | 1,000 images |
| Hardware | NVIDIA GeForce RTX 5090 |
| Platform | RunPod |

The learning rate is adjusted using a ReduceLROnPlateau scheduler.

The best checkpoint for each model is selected according to validation BLEU-4.

### Experimental Configurations

| Model | Visual Attention | Horizontal Flip |
|---|---|---|
| Plain | No | No |
| Attention | Yes | No |
| Attention + Flip | Yes | Yes |

The attention model is additionally evaluated using beam search with a beam width of 3.

This decoding experiment does not require retraining the model.

## Evaluation Metrics

The primary evaluation metric is BLEU-4, which measures the overlap between generated captions and human-written reference captions using n-grams of lengths one through four.

$$
BLEU = BP \cdot
\exp\left(\sum_{n=1}^{4} w_n \log p_n\right)
$$

where:

- \(BP\) is the brevity penalty.
- \(p_n\) is the modified n-gram precision.
- \(w_n = 0.25\) for BLEU-4.

Corpus-level BLEU-4 is calculated using NLTK.

Each generated caption is evaluated against all five reference captions associated with its image.

## Experimental Results

| Model | Beam Width | Best Epoch | Validation BLEU-4 | Test BLEU-4 |
|---|---:|---:|---:|---:|
| Plain | 1 | 6 | 0.1968 | 0.2105 |
| Attention | 1 | 3 | 0.1969 | 0.1985 |
| Attention | 3 | 3 | 0.1969* | **0.2198** |
| Attention + Flip | 1 | 3 | 0.1945 | 0.1975 |

*The validation score for the beam-search configuration corresponds to the checkpoint selected using greedy decoding, rather than a separate beam-search validation evaluation.

### Effect of Visual Attention

| Model | Test BLEU-4 |
|---|---:|
| Plain | 0.2105 |
| Attention | 0.1985 |

Under greedy decoding, the attention-based model does not outperform the baseline.

Although spatial attention provides a more flexible representation of image content, its effectiveness also depends on optimization, decoder configuration, training data, and decoding strategy.

The observed results do not establish that attention is inherently inferior to global image features.

### Effect of Beam Search

Greedy decoding selects the highest-probability token at each generation step.

Beam search maintains multiple candidate sequences and expands the most promising candidates according to their accumulated sequence scores.

| Decoding Strategy | Test BLEU-4 |
|---|---:|
| Greedy Decoding | 0.1985 |
| Beam Search (width = 3) | 0.2198 |

Beam search improves the attention model's test BLEU-4 by approximately 10.70% relative to greedy decoding.

The attention model with beam search also outperforms the plain decoder, achieving the highest observed test score.

This experiment demonstrates that inference-time decoding strategies can influence caption quality without modifying model parameters or retraining the network.

### Effect of Data Augmentation

Random horizontal flipping is introduced during training to investigate its effect on caption generation.

| Configuration | Test BLEU-4 |
|---|---:|
| Attention | 0.1985 |
| Attention + Horizontal Flip | 0.1975 |

Horizontal flipping does not improve BLEU-4 under the tested settings.

Unlike image classification, image captioning requires consistency between visual content and language descriptions. Spatial relationships may change after flipping, while the corresponding reference captions remain unchanged.

This is a potential limitation of applying geometric augmentation directly to image captioning tasks.

## Caption Generation Examples

The following visualization compares generated captions from the three trained models and the additional beam-search configuration on six test images.

![Image Captioning Results](output/test_examples.png)

The examples illustrate the ability of the models to identify common objects, human activities, and scene-level information.

Typical limitations include:

- Missing secondary objects
- Incorrect object attributes
- Inaccurate spatial relationships
- Generic descriptions
- Confusion between visually similar activities

The generated captions and their corresponding reference descriptions are available in `output/examples.json`.

## Key Findings

- A pretrained CNN combined with an LSTM decoder provides a functional image captioning system.
- Visual attention alone does not improve BLEU-4 under greedy decoding in this experiment.
- Beam search improves caption generation without additional model training.
- Horizontal flipping does not provide a measurable improvement under the tested configuration.
- The highest observed test BLEU-4 is 0.2198.
- Caption quality depends on both visual representation learning and inference-time sequence decoding.

## Repository Structure

```text
Image-Captioning-with-Visual-Attention/
├── image_captioning.ipynb
├── process_dataset.ipynb
├── captioning.ipynb
├── datasets.py
├── train.py
├── utils.py
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── encoder.py
│   ├── decoder.py
│   └── attention.py
├── output/
│   ├── plain/
│   ├── attention/
│   ├── attention_flip/
│   ├── test_scores.json
│   ├── examples.json
│   └── test_examples.png
└── README.md
```

### Main Components

- `image_captioning.ipynb`: Main workflow for dataset preparation, model training, evaluation, and result exporting.
- `process_dataset.ipynb`: Dataset extraction, vocabulary construction, and caption encoding.
- `captioning.ipynb`: Test-set evaluation and caption visualization.
- `datasets.py`: Dataset loading, image caching, and dynamic sequence padding.
- `train.py`: Training configuration, optimization, evaluation, and checkpoint management.
- `models/encoder.py`: Pretrained ResNet-50 image encoder.
- `models/decoder.py`: LSTM decoders and sequence generation methods.
- `models/attention.py`: Additive visual attention implementation.
- `output/`: Recorded training histories, test metrics, and caption generation examples.

Datasets and trained model weights are not included in this repository.

## Requirements

- Python 3
- PyTorch
- torchvision
- NLTK
- Matplotlib
- Seaborn
- tqdm
- Jupyter Notebook
- nbconvert
- CUDA-compatible GPU

Install the dependencies:

```bash
pip install -r requirements.txt
```

A CUDA-enabled PyTorch installation compatible with the available GPU is required.

## Usage

### 1. Prepare the Dataset

Download the Flickr8k image archive and Karpathy split annotations from the dataset sources listed above.

The original notebook expects the following directory structure:

```text
/workspace/
├── flickr8k-archive.zip
├── dataset_flickr8k.json
└── hw6-code/
    ├── image_captioning.ipynb
    ├── process_dataset.ipynb
    ├── captioning.ipynb
    ├── datasets.py
    ├── train.py
    ├── utils.py
    ├── requirements.txt
    └── models/
```

The image archive is expected to contain an `Images/` directory.

Modify the workspace paths in the notebooks if using a different environment.

### 2. Train and Evaluate

Open `image_captioning.ipynb` in a GPU-enabled Jupyter environment and execute all cells.

The notebook automatically:

1. Installs the required dependencies.
2. Extracts and preprocesses Flickr8k.
3. Constructs the training vocabulary.
4. Trains all three model configurations.
5. Saves the best validation checkpoints.
6. Evaluates the models on the test dataset.
7. Generates caption comparison visualizations.
8. Exports the experimental results.

The original experiments were conducted on RunPod using an NVIDIA RTX 5090.

### 3. Review Results

The recorded results are available in the `output/` directory.

To generate new captions or repeat the test evaluation, trained model checkpoints must first be generated by running the training workflow.

## Generated Outputs

The experimental pipeline produces:

- Vocabulary mappings
- Encoded caption annotations
- Model checkpoints
- Per-epoch training histories
- Validation BLEU-4 scores
- Test BLEU-4 scores
- Generated captions
- Reference caption comparisons
- Caption visualization figures
- Compressed experiment results

## Limitations

- The experiments use a relatively small image captioning dataset.
- The pretrained image encoder remains frozen.
- Each configuration is trained once without repeated-run statistical analysis.
- The vocabulary excludes infrequent words.
- Only two beam widths are evaluated.
- BLEU-4 measures lexical overlap and does not fully capture semantic correctness or caption fluency.
- The potential benefits of alternative encoders, Transformer decoders, and more advanced attention mechanisms are not investigated.
- Horizontal flipping may introduce inconsistencies between images and spatial descriptions.

The project is intended to investigate foundational image captioning methods rather than achieve state-of-the-art benchmark performance.

## Technologies

Python · PyTorch · torchvision · ResNet-50 · LSTM · Visual Attention · Beam Search · Natural Language Processing · Computer Vision · CUDA · RunPod

## References and Acknowledgments

This project was developed as part of a deep learning course using a provided reference framework, with additional implementations for attention, sequence decoding, data augmentation, and comparative evaluation.

- Vinyals et al. [Show and Tell: A Neural Image Caption Generator](https://arxiv.org/abs/1411.4555). CVPR 2015.
- Xu et al. [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://arxiv.org/abs/1502.03044). ICML 2015.
- He et al. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR 2016.
- [Flickr8k Dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k)
- [Karpathy Dataset Splits](https://www.kaggle.com/datasets/shtvkumar/karpathy-splits)
