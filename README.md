# **LLM Quantization Study: From Math to Production Inference**

This repository explores **quantization techniques for Large Language Models (LLMs)**, starting from mathematical foundations, implementing custom quantization layers, and applying them to a real-world model.

The project demonstrates how quantization enables efficient deployment of large models by reducing memory usage and improving inference performance.

Model used in this project:

Qwen2.5-3B




# Project Objectives

This project demonstrates the full pipeline of LLM quantization:

1. Mathematical understanding of quantization
2. Implementing quantization from scratch
3. Applying quantization to real LLMs
4. Benchmarking performance across precision levels
5. Analyzing quantization trade-offs
6. Deploying an inference service using Docker and vLLM



# Repository Structure
llm-quantization-study/

├── notebooks/
│ ├── quant_math_from_scratch.ipynb
│ ├── custom_quant_linear.ipynb
│ ├── apply_quantization_qwen_3b.ipynb
│ ├── benchmark_fp16_int8_4bit.ipynb
│ └── analysis_and_insights.ipynb

├── docker/
│ ├── Dockerfile
│ ├── docker-compose.yml
│ └── inference_server.py
│
├── benchmarks/
│ └── benchmark_results.csv
│
├── scripts/
│ └── run_benchmark.py
│
└── README.md



# Notebook Overview


## 1. Quantization Math from Scratch

File: `notebooks/quant_math_from_scratch.ipynb`

This notebook explains the **mathematical foundation of quantization**, including:

- Linear quantization
- Scale and zero-point
- Clipping range
- Quantization error

Key formula:\
$q = round(\frac{x}{scale})$\
$x ≈ q * scale$


This notebook builds intuition about how floating point weights are compressed into lower precision representations.


## 2. Custom Quantized Linear Layer

File: `notebooks/custom_quant_linear.ipynb`


In this notebook we implement a **quantized linear layer from scratch**.

Steps covered:

1. Quantizing model weights
2. Matrix multiplication using quantized values
3. Dequantizing the output

This demonstrates how inference can be accelerated using lower precision weights.


## 3. Applying Quantization to Qwen 2.5 3B

File: `notebooks/apply_quantization_qwen_3b.ipynb`


This notebook applies quantization to a real large language model.

Experiments include:

- FP16 baseline
- INT8 quantization
- 4-bit quantization

We measure GPU memory consumption and compare inference results.


## 4. Benchmarking Quantized Models

File: `notebooks/benchmark_fp16_int8_4bit.ipynb`

This notebook benchmarks inference performance across precision levels.

Metrics evaluated:

- Latency
- Tokens per second
- GPU memory consumption
- Throughput

The results highlight the trade-offs between model precision and inference efficiency.


## 5. Analysis and Insights

File: `notebooks/analysis_and_insights.ipynb`



This notebook analyzes the experimental results and extracts engineering insights.

Topics include:

- Quantization error analysis
- Memory vs performance trade-offs
- Throughput improvements
- Output quality comparison
- Deployment implications


# Quantization Comparison

| Precision | Memory Usage | Speed | Accuracy |
|----------|-------------|------|---------|
| FP16 | High | Baseline | Highest |
| INT8 | Medium | Faster | Very High |
| 4bit | Low | Fastest | Slightly Reduced |