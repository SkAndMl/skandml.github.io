---
title: "A minimal GPT-2 inference engine in Rust"
date: "2026-12-31"
draft: false
description: "Building llm.rs, a GPT-2 inference engine in Rust, and benchmarking SIMD, KV caching, and tiled matrix multiplication against Hugging Face on an M2 Pro."
formats: ["Engineering notes"]
tags: ["inference", "Rust", "SIMD"]
---

I have been learning Rust for a while and wanted to work on a nice project where I could implement all the things I had learnt. And what better project to work on than writing a minimal GPT-2 inference system?

When I started working on this project, I set some goals for myself and I am listing them below so that the readers can understand the reason behind the experiments I carried out:
1. Try to match Hugging Face's (HF) performance on my machine (M2 Pro Macbook Pro)
2. Learn some inference optimisations related to CPUs

In the following sections I will break down the important parts of my journey. The source code is available [here](https://github.com/SkAndMl/llm.rs).

## GPT-2
Let's start by taking a look at GPT-2's architecture below. You can see that the layer that is most present is `Conv1D` which is nothing but a matrix multiplication. So majority of our focus should be on the correctness and performance of our implementation of the matrix multiplication. We don't need to implement any of the dropout layers - `attn_dropout`, `resid_dropout`, `drop`, `dropout` - because we will only be inferring, not training
```python
GPT2Model(
  (wte): Embedding(50257, 768)
  (wpe): Embedding(1024, 768)
  (drop): Dropout(p=0.1, inplace=False)
  (h): ModuleList(
    (0-11): 12 x GPT2Block(
      (ln_1): LayerNorm((768,), eps=1e-05, elementwise_affine=True, bias=True)
      (attn): GPT2Attention(
        (c_attn): Conv1D(nf=2304, nx=768)
        (c_proj): Conv1D(nf=768, nx=768)
        (attn_dropout): Dropout(p=0.1, inplace=False)
        (resid_dropout): Dropout(p=0.1, inplace=False)
      )
      (ln_2): LayerNorm((768,), eps=1e-05, elementwise_affine=True, bias=True)
      (mlp): GPT2MLP(
        (c_fc): Conv1D(nf=3072, nx=768)
        (c_proj): Conv1D(nf=768, nx=3072)
        (act): NewGELUActivation()
        (dropout): Dropout(p=0.1, inplace=False)
      )
    )
  )
  (ln_f): LayerNorm((768,), eps=1e-05, elementwise_affine=True, bias=True)
)
```

## V1 - Naive matrix multiplication ([6fea3de](https://github.com/SkAndMl/llm.rs/tree/6fea3de9d292830f15b1c37bfa5b2702a5cccb29))

For two matrices `X` and `W` of dimensions `n_tokens x in_feature` and `in_feature x out_feature`, the matrix multiplication (matmul) of `X` and `W` results in a matrix `O` of dimensions `n_tokens x out_feature` where each element of the matrix is the result of a dot product between a row of `X` and a column of `W`
$$
O[i,j] = X[i,:] \cdot W[:,j]
$$
Since we store our matrices in a row-major order, accessing a column's values requires us to stride by the number of columns. Getting the values this way limits the benefit we get from spatial locality. So a better (and easier to follow?) way would be to just store the transpose of `W` which changes our matmul equation to the following
$$
O[i, j] = X[i, :] \cdot W^T[j, :]
$$
Below is the equivalent in Rust
```rust
for i in 0..n_tokens {
    let x_row_start = i * self.in_features;
    let x_row_end = x_row_start + self.in_features;
    let x_row = &x[x_row_start..x_row_end];
    for j in 0..self.out_features {
		let w_row_start = j * self.in_features;
		let w_row_end = w_row_start + self.in_features;
		let w_row = &self.weights[w_row_start..w_row_end];
		let mut acc = x_row
						.iter()
						.zip(w_row.iter())
						.map(|(x, w)| x * w)
						.sum();

		if let Some(bias) = &self.bias {
			acc += bias[j];
		}

		out[i * self.out_features + j] = acc;
	}
}
```

With this simple version, I tried generating 30 tokens and recorded the latency for generating each token. Note that this version does not use KV cache, so we recompute the entire sequence at every generation step. With each new token generated, the latency of generating the next token increases by ~65 ms, forming a nearly straight line over the sequence lengths tested.

![Per-token latency rises with sequence length using naive matrix multiplication.](naive-matmul-latency.png)

## V2 - Employing SIMD ([fe0949](https://github.com/SkAndMl/llm.rs/tree/fe0949183419e0d47458468d11253e8f09c5e1e1))

When we think about the dot product, we often tend to think about it in a sequential way because (a normal) human brain handles one calculation at a time. But CPUs can do many in parallel. For example if we have two vectors **a** and **b** of size 8, we can get their dot product much faster if we calculate the products of *a[i]* and *b[i]* in parallel and then sum them instead of calculating it sequentially like we did with the naive approach.

![Sequential dot product compared with a SIMD dot product using parallel products.](sequential-vs-simd-dot-product.png)

The underlying pattern here is that we perform the same operation on different independent data and this is called *Single Instruction Multiple Data* (SIMD). And thankfully for us the rust compiler does most of the heavy lifting when we want to employ SIMD.

The dedicated `dot` function below allows the compiler to employ SIMD. At first glance, it seems like we have just rewritten the earlier idiomatic rust code in a more understandable way. But if you look closely, we have split up the computation into eight independent accumulation chains. This removes the bottleneck of a single dependency chain and also makes it easier for the compiler to vectorise the inner loop. On my M2 Pro, ARM NEON provides 128-bit vector registers, each capable of holding four FP32 values. Our eight accumulators can therefore be represented using two NEON registers.
```rust
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());

    let mut acc = [0.0f32; 8];

    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);

    let tail_a = chunks_a.remainder();
    let tail_b = chunks_b.remainder();

    for (ca, cb) in chunks_a.zip(chunks_b) {
        for i in 0..8 {
            acc[i] += ca[i] * cb[i];
        }
    }

    let mut tail_sum = 0.0f32;
    for (x, y) in tail_a.iter().zip(tail_b.iter()) {
        tail_sum += x * y;
    }

    acc.iter().sum::<f32>() + tail_sum
}
```

![Per-token latency for the naive and SIMD implementations.](naive-vs-simd.png)

The idiomatic rust code is replaced with the `dot` function and the speedup we get is **~7x**. Whenever I see a speedup like this, I find it useful to do some napkin math to understand the speedup achieved.

GPT-2 small's hidden dimension is 768. Let's consider a dot product of this length and assume an addition latency of 4 CPU cycles. The naive version has a dependency chain of 768 additions, giving an estimated critical path of 3072 cycles. In the SIMD version, we have eight independent accumulation chains, each of length 96 (768 divided by 8). Assuming a tree-based reduction, summing across the accumulators requires another 3 (\(\log_2 8\)) dependent addition steps. This gives us a simplified critical-path estimate of 396 cycles. The theoretical speedup under these assumptions is 3072 divided by 396, which is ~7.8x and is pretty close to the speedup we have achieved.

![Estimated critical paths of 3,072 cycles for the naive dot product and 396 cycles for the SIMD dot product.](dot-product-cycle-budget.png)

## V3 - Saving computation by adding KV cache ([ffa04c](https://github.com/SkAndMl/llm.rs/tree/ffa04c7bba42403ec1383685e5a30a942862e1f3))

Adding KV cache to an inference engine is a given these days. So I am not going to go into much detail here and I am directly reporting the performance in the image below

![Per-token latency with and without the KV cache.](simd-vs-kv-cache.png)

### V3.1 - Using `dot` in the logits calculation ([a05b5e](https://github.com/SkAndMl/llm.rs/tree/a05b5e84e9aa197f4ff7e4b48610c62f2974db22))

Before doing some prefill / decode analysis, I wanted to check if there are any more low hanging fruits for performance gains and the obvious one was replacing the earlier naive matmul in the final logits calculation with the SIMD `dot` function. I don't have a good reason on why I did not do this earlier; probably I just forgot:) The performance gains are shown below:

![Per-token latency before and after switching the language-model head to the SIMD dot product.](simd-lm-head-latency.png)

As we did earlier, let's do some napkin math to understand the speedup. Now we already know that replacing the naive version with the SIMD version gives us ~7x speedup but we have only got ~3x speedup. This is a nice time to remember **Amdahl's Law** which states that *the theoretical speedup of a fixed task is capped by the part of the work that cannot be sped up or parallelized*.

According to Amdahl's law, this optimisation splits our program into two parts - the LM head part (`H`) and the rest (`R`).

Before the optimisation we had:
\(H + R = 37\,\text{ms}\)

After the optimisation, assuming we have sped up `H` by ~7x:
\(H / 7 + R = 13\,\text{ms}\)

Solving the two equations, we get H as 28ms and R as 9ms. The time accounted for by the dot products in the rest of the layers is about 9.5ms, which is pretty close to the `R` we have calculated. This suggests that our observed speedup is consistent with Amdahl's Law.

## Comparing with HF

Quite a few optimisations have been carried out and now is a good time to compare the rust implementation with a standard framework. I chose HuggingFace for that. For any inference system, we want to compare both the prefill and decode latency, so I wrote a small [benchmarking script](https://github.com/SkAndMl/llm.rs/blob/main/benchmark.py) that one can refer to, to compare the rust and HF implementation. The script outputs the prefill time and tokens per second for multiple prompts with lengths ranging from 5 to 128. From the tabulated values below, we can see that the decode implementation is already faster than HF's implementation but it still lags behind in prefill time by a large margin.

![Prefill latency and decode throughput for Rust and Hugging Face at prompt lengths from 5 to 128 tokens.](rust-vs-hugging-face.png)

Let's take a look at prefill time of the last row. Assuming causal attention and computing the final logits only for the last token, GPT-2 small requires **~22 GFLOPs** for 128 tokens. From the time taken, the rust implementation performs **~20 GFLOPS** and the HF implementation performs **264 GFLOPS**, an order of magnitude higher than the former. This shows that there's a lot of room for improvement.

## V4 - SIMD kernel for optimising prefill ([7fc5cf](https://github.com/SkAndMl/llm.rs/tree/7fc5cf18fb488f8af92f316c807db351985edcd2))

At this point, I had no idea on how to improve further, so I just asked Astra/Opus on how to improve and both of them more or less suggested a similar approach - tiling and weight re-usage.

Reading about these topics a bit more, I realised that the current implementation keeps loading the same weight vectors into registers for multiple tokens instead of reusing them. Likewise, the same happens for the hidden vectors.

This results in two problems:
1. Repeated loads of the same data.
2. For every two vector loads we perform only one vector multiply-accumulate operation.

To address both the problems, we need to reuse the weights and the hidden vectors and also we need to increase our output produced to input loaded ratio. The image and the code below illustrate the idea. In a nutshell, for each iteration along the K dimension, we have moved from performing one vector accumulator update for two vector loads to performing **16 vector accumulator updates for every 8 vector loads**. Each loaded weight vector is reused across four tokens, while each loaded hidden vector is reused across four output features.

![A 4-by-4 matrix multiplication tile reuses four hidden vectors and four weight vectors across 16 accumulators.](simd-matmul-tile.png)

```rust
fn kernel<const MR: usize, const NR: usize>(
    x: [&[f32]; MR],
    w: [&[f32]; NR],
) -> [[f32; NR]; MR] {
    let k = x[0].len();

    assert!(x.iter().all(|row| row.len() == k));
    assert!(w.iter().all(|row| row.len() == k));
    assert!(k%4 == 0);

    unsafe {
        let mut acc = [
            [
                vdupq_n_f32(0.0); NR
            ]; MR
        ];

        for p in (0..k).step_by(4) {
            let a: [_; MR] = std::array::from_fn(|i| {
                vld1q_f32(x[i].as_ptr().add(p))
            });

            let b: [_; NR] = std::array::from_fn(|i| {
                vld1q_f32(w[i].as_ptr().add(p))
            });

            for i in 0..MR {
                for j in 0..NR {
                    acc[i][j] = vfmaq_f32(acc[i][j], a[i], b[j]);
                }
            }
        }

        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                vaddvq_f32(acc[i][j])
            })
        })
    }
}


pub fn matmul(x: &[f32], w: &[f32], y: &mut [f32], M: usize, N: usize, K: usize) {
    assert_eq!(x.len(), M * K);
    assert_eq!(w.len(), N * K);
    assert_eq!(y.len(), M * N);

    const KERNEL_SIZE: usize = 4;

    for m in (0..M).step_by(KERNEL_SIZE) {
        for n in (0..N).step_by(KERNEL_SIZE) {
            if m + KERNEL_SIZE <= M && n + KERNEL_SIZE <= N {
                let input = std::array::from_fn(|i| {
                    &x[(m+i)*K..(m+i+1)*K]
                });
                let weight = std::array::from_fn(|i| {
                    &w[(n+i)*K..(n+i+1)*K]
                });

                let tile = kernel::<KERNEL_SIZE, KERNEL_SIZE>(input, weight);

                for i in 0..KERNEL_SIZE {
                    for j in 0..KERNEL_SIZE {
                        y[(m+i)*N+n+j] = tile[i][j];
                    }
                }
            } else {
                for r in m..(m + KERNEL_SIZE).min(M) {
                    for c in n..(n + KERNEL_SIZE).min(N) {
                        let x_row = &x[r*K..(r+1)*K];
                        let w_row = &w[c*K..(c+1)*K];

                        y[r * N + c] = dot(x_row, w_row);
                    }
                }
            }
        }
    }
}
```

Comparing the prefill times of V4, V3.1 and HF in the following chart, we can see that V4 has improved the prefill time by ~3x but it still lags HF by a lot. Investigating this further, I came across two interesting areas for further exploration:  **cache blocking** and **Apple's AMX**. Both are pretty detailed topics which I felt need their own separate blog posts. I also felt that this was a pretty nice place to stop the blog post as a lot of ground has been covered.

![Prefill latency comparison for V3.1, V4, and Hugging Face.](prefill-latency-comparison.png)

## Outro

I had a lot of fun writing this blog post and also got the wonderful chance to revisit my code. I am mostly a beginner when it comes to systems optimisation, so if I had made any mistakes please point them out so that myself and future readers can benefit. Thanks for taking the time to read through my ramblings.
