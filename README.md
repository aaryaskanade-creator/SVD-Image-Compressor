# SVD-Based Image Compression Using Matrix Decomposition

<p align="center">
  <strong>An interactive image compression project powered by Singular Value Decomposition (SVD), Linear Algebra, and Python.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-Matrix%20Computations-013243?logo=numpy" alt="NumPy">
  <img src="https://img.shields.io/badge/Pillow-Image%20Processing-green" alt="Pillow">
  <img src="https://img.shields.io/badge/Project-Academic%20%7C%20Engineering-orange" alt="Academic Project">
  <img src="https://img.shields.io/badge/Status-In%20Development-yellow" alt="In Development">
</p>

---

## Overview

**SVD Image Compressor** is a mathematics-driven image compression project that explores how concepts from Linear Algebra can be applied to real-world image processing.

The project uses **Singular Value Decomposition (SVD)** to represent an image matrix using a smaller number of significant components. By retaining only the largest singular values, the system generates a lower-rank approximation of the original image while attempting to preserve its important visual information.

The main objective is to demonstrate the relationship between mathematical matrix decomposition, data representation, compression, and image reconstruction through an interactive and educational application.

Rather than treating image compression as a black-box process, this project makes the underlying mathematics visible and understandable.

## Project Objectives

- Understand how digital images can be represented as matrices.
- Implement Singular Value Decomposition using Python.
- Explore low-rank matrix approximation for image compression.
- Analyse the relationship between retained singular values and reconstruction quality.
- Compare original and reconstructed images at different compression ranks.
- Calculate mathematical reconstruction error and theoretical storage requirements.
- Develop an interactive platform for exploring Linear Algebra concepts.

## How Does It Work?

A digital grayscale image can be represented as a matrix:

\[
A \in \mathbb{R}^{m \times n}
\]

Each matrix element represents the intensity of a pixel.

SVD decomposes the image matrix into three matrices:

\[
\boxed{A=U\Sigma V^T}
\]

Where:

- **U:** Left singular vectors.
- **Σ:** Diagonal matrix containing singular values.
- **Vᵀ:** Transpose of the right singular vector matrix.

The singular values represent the relative importance of different components in the matrix.

### Low-Rank Approximation

Instead of retaining every singular value, the compressor retains only the first \(k\) largest singular values.

The reconstructed approximation is:

\[
\boxed{A_k=U_k\Sigma_kV_k^T}
\]

Here, \(k\) represents the selected rank.

A smaller value of \(k\) generally produces a more compact representation with greater reconstruction error, whereas a larger value of \(k\) generally preserves more image detail.

This creates a mathematical trade-off between representation size and reconstruction quality.

## Project Architecture

The application is organised around the following modules:

### 1. SVD Image Compressor — Core Module

The primary component of the project.

Planned capabilities:

- Upload and process an image.
- Convert image data into numerical matrices.
- Apply SVD to the image matrix.
- Select the number of singular values to retain.
- Reconstruct the image using low-rank approximation.
- Display original and reconstructed images.
- Compare different compression ranks.

### 2. Image Analysis and Comparison

This module focuses on evaluating the reconstruction.

Planned capabilities:

- Original versus reconstructed image comparison.
- Reconstruction error calculation.
- Theoretical storage comparison.
- Analysis of image quality at different ranks.
- Visualisation of the compression-quality trade-off.

### 3. SVD Visualizer

An educational component designed to make the decomposition process easier to understand.

Planned capabilities:

- Visualise singular values.
- Explore the effect of changing rank.
- Observe how image reconstruction changes.
- Display reconstruction error across different ranks.

### 4. Matrix & Math Lab

A supporting mathematical module that demonstrates the Linear Algebra concepts used in the project.

Planned operations:

- Matrix addition and subtraction.
- Matrix multiplication.
- Matrix transpose.
- Determinants.
- Matrix rank.
- Eigenvalues and eigenvectors.
- Characteristic equations.
- Singular Value Decomposition.

## Mathematical Concepts Used

| Concept | Application |
|---|---|
| Matrices | Representing digital images |
| Matrix Transpose | Understanding matrix transformations |
| Matrix Rank | Understanding independent matrix components |
| Determinants | Studying square matrix properties |
| Eigenvalues | Understanding matrix transformations |
| Eigenvectors | Studying directions preserved by transformations |
| Singular Values | Measuring the significance of SVD components |
| Matrix Decomposition | Breaking an image matrix into simpler components |
| Low-Rank Approximation | Reducing image representation size |
| Frobenius Norm | Measuring reconstruction error |

### Reconstruction Error

The Frobenius norm can be used to measure the difference between the original and reconstructed matrices:

\[
E=\|A-A_k\|_F
\]

Relative reconstruction error:

\[
E_r=\frac{\|A-A_k\|_F}{\|A\|_F}
\]

A smaller relative error indicates a closer mathematical reconstruction.

### Theoretical Storage Comparison

For an \(m\times n\) matrix, storing the full matrix requires:

\[
S_{\text{original}}=mn
\]

A rank-\(k\) SVD representation requires:

\[
S_{\text{SVD}}=k(m+n+1)
\]

The theoretical storage reduction is:

\[
R=\left(1-\frac{S_{\text{SVD}}}{S_{\text{original}}}\right)\times100
\]

These calculations compare the number of stored numerical values, assuming the same precision. They do not guarantee that an exported PNG or JPEG file will be smaller, since those formats use their own encoding and compression methods.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Matrix operations and SVD computation |
| Pillow (PIL) | Image loading and processing |
| Matplotlib | Image visualisation and comparison |
| Streamlit | Planned interactive web interface |
| SymPy | Planned symbolic mathematical calculations |
| Plotly | Planned interactive graphs and visualisations |

## Project Structure

```text
SVD_IMAGE_COMPRESSOR/
│
├── app.py
├── compressor.py
├── requirements.txt
├── README.md
│
└── assets/
    └── sample.jpg
```

Additional modules and visualisation components will be integrated as development progresses.

## Installation and Setup

### Prerequisites

- Python 3.10 or above
- Visual Studio Code
- Basic understanding of Python and Linear Algebra

### 1. Install Dependencies

```bash
python -m pip install numpy pillow matplotlib streamlit sympy plotly
```

### 2. Add an Image

Place your test image inside the `assets` folder.

For the initial prototype, name it:

```text
sample.jpg
```

### 3. Run the Current Python Prototype

```bash
python app.py
```

The interactive web application will be launched through Streamlit once the interface is integrated.

## Experimental Analysis

The project explores how changing the retained rank affects image reconstruction.

| Retained Rank | Expected Behaviour |
|---|---|
| Low rank | Greater reduction in representation size, more visible approximation error |
| Medium rank | Balance between storage and reconstruction quality |
| High rank | More retained information and generally lower reconstruction error |
| Full rank | Exact reconstruction apart from numerical precision |

The experiment helps demonstrate why selecting an appropriate rank is important in low-rank image approximation.

## Applications

SVD and low-rank approximation have applications in several fields:

- Image compression and reconstruction.
- Image denoising.
- Data dimensionality reduction.
- Pattern recognition.
- Recommendation systems.
- Scientific computing.
- Machine learning and data analysis.

## Learning Outcomes

Through this project, the following concepts are explored:

1. Practical implementation of Linear Algebra using Python.
2. Application of matrix decomposition to digital image processing.
3. Understanding the mathematical significance of singular values.
4. Analysis of low-rank approximation.
5. Evaluation of reconstruction error.
6. Development of a mathematical computing application.

## Future Scope

Potential future improvements include:

- RGB image compression through independent channel decomposition.
- Interactive rank selection using a slider.
- Real-time image reconstruction.
- Downloadable reconstructed images.
- Compression and reconstruction graphs.
- Comparison of SVD with other image compression techniques.
- Performance analysis on images of different resolutions.
- Improved mathematical explanations and interactive demonstrations.

## Project Information

**Project Title:** SVD-Based Image Compression Using Matrix Decomposition

**Domain:** Applied Mathematics | Linear Algebra | Image Processing

**Programming Language:** Python

**Project Type:** Academic Mini Project

**Primary Algorithm:** Singular Value Decomposition (SVD)

**Development Environment:** Visual Studio Code

---

## Acknowledgements

This project is developed as an exploration of the practical applications of Linear Algebra and numerical computing.

Special emphasis is placed on understanding the mathematical foundations behind image compression and demonstrating how theoretical concepts can be translated into functional software.

---

<p align="center">
  <strong>Built with Mathematics, Python, and Curiosity.</strong>
</p>
