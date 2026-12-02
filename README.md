# Neighbor-Guided BVH Traversal: Probabilistic Node Prediction for Real-Time Ray Tracing

**Shuaiming Chen, Kerui Xie and Mengting Yuan\***

School of Computer Science, Wuhan University, No.129 Luoyu Road, Hongshan District, Wuhan 430079, China;
[2018302110143@whu.edu.cn](mailto:2018302110143@whu.edu.cn) (S.C.); [2018302100196@whu.edu.cn](mailto:2018302100196@whu.edu.cn) (K.X.)
\* Correspondence: [ymt@whu.edu.cn](mailto:ymt@whu.edu.cn)

---

**Abstract:** Ray tracing is a fundamental technique in computer graphics that requires highly efficient algorithms to achieve real-time rendering performance. A key bottleneck in this process is the traversal of Bounding Volume Hierarchies (BVHs). This paper introduces BMA (BMH Mapping Algorithm), where BMH stands for a Bounding-Volume Mapping Heuristic. BMA is a sampling-based algorithm designed to accelerate BVH traversal by leveraging probabilistic relationships between rays and BVH nodes. Through a convolution-like operation, the algorithm estimates traversal probabilities, enabling rays to bypass redundant or low-probability nodes. Experimental results demonstrate a significant acceleration in BVH traversal performance, with up to a 150% improvement on test scenes from the McGuire Computer Graphics Archive. The method maintains high visual fidelity, achieving PSNR values above 35 and SSIM values above 0.9. BMA is also compatible with existing acceleration and optimization techniques, making it a practical addition to real-time ray tracing pipelines.

**Keywords:** real-time ray tracing; Bounding Volume Hierarchy (BVH); probabilistic sampling; BVH traversal optimization; acceleration structures; GPU rendering; real-time rendering

> Academic Editor: Paolo Bellavista
> Received: 28 April 2026; Revised: 29 May 2026; Accepted: 30 May 2026; Published: 3 June 2026
> Copyright: © 2026 by the authors. Licensee MDPI, Basel, Switzerland. This article is an open access article distributed under the terms and conditions of the Creative Commons Attribution (CC BY) license.
> *Computers* **2026**, *15*, 363. <https://doi.org/10.3390/computers15060363>

---

## 1. Introduction

Ray tracing is a rendering technique in computer graphics used to simulate the physical behavior of light rays within a scene. It is widely applied to generate realistic images in three-dimensional environments [1, 2]. Currently, ray tracing is extensively used across industries such as film production [3] and interactive gaming [4], among others [5–10]. Although ray tracing can produce highly realistic visual results, its significant computational overhead remains a major challenge for modern hardware [11]. As a result, accelerating ray tracing has become a key research focus in both academia and industry.

### 1.1. Problem Statement

GPU rendering is a widely adopted approach for accelerating ray tracing. However, CPU-based rendering still offers important advantages and remains highly relevant in practice, as CPUs are more commonly deployed than GPUs. In particular, for devices such as laptops, server PCs, or low-cost mobile phones equipped with low-end or integrated GPUs, GPU-based rendering may be impractical due to limited computational performance [12–14]. In addition, CPUs typically provide access to a significantly larger addressable memory space compared to GPUs, making CPU rendering a favorable option in memory-intensive scenarios and especially suitable for systems equipped with high-performance CPUs [12–14]. Embree is a CPU-based ray tracing library with high performance. Bounding Volume Hierarchy (BVH) [4] is one of the most important data structures in ray tracing, and BVH traversal is a computationally expensive algorithm [4]. In this paper, the aim is to accelerate ray tracing by optimizing the BVH traversal within Embree.

### 1.2. Prior Work

Among previous approaches that accelerate ray tracing [11, 15, 16], several focus on reducing ray–BVH intersection costs. MergeTree [11] improves BVH construction speed and reduces construction energy and memory traffic. However, it is a hardware-specific architecture, making it difficult to apply across different platforms. SATO [15] adjusts traversal order by estimating the surface area of each child node, thereby reducing pre-processing overhead, but it has mainly been studied for shadow-ray traversal. Ray Classification [16] combines ray classification with hierarchical BVH scene representation and achieves strong overall performance; however, it incurs higher memory overhead.

### 1.3. The Proposed Solution

This study proposes BMA (BMH Mapping Algorithm), where BMH stands for Bounding-Volume Mapping Heuristic. BMA is a sampling-based algorithm for accelerating BVH traversal in ray tracing. The key insight is that primary rays generated from adjacent pixels may still intersect the same BVH node even after multiple reflections and refractions. According to the principles of ray tracing, pixels with nearby coordinates generate similar primary rays. Consequently, even if these rays eventually reach different BVH leaf nodes, those leaf nodes are likely to share a common ancestor node, such as the BVH root or an intermediate internal node. When rendering continuous surfaces, such as a vase or a table, secondary rays originating from nearby pixels are also likely to be similar compared to those originating from distant pixels. Therefore, these secondary rays also have a high probability of sharing common ancestor nodes. The rendering of such continuous surfaces is the main target scenario of BMA. By analogy, the same principle applies to rays that undergo multiple reflections or refractions until they no longer share a common traversal path starting from the BVH root. Exploiting this property, rays that share a common ancestor node can start BVH traversal directly from that node.

BMA first divides the canvas into several large tiles of fixed size, allowing the processing of nearby large tiles together to reduce memory overhead. For each large tile (together with its neighboring tiles when applicable), BMA further subdivides it into smaller tiles of fixed size. From each small tile, a representative pixel (referred to as the sampling pixel) is selected from which rays are generated. These rays are then traced through the BVH in the standard manner. BMA records the BVH path of these rays, including paths associated with reflected and refracted rays. For each reflection and refraction event, BMA estimates a probability that indicates how likely rays originating from the same small tile will intersect a given BVH node. This estimation is computed using a convolution-like operation. When this probability exceeds a predefined threshold, BVH traversal for subsequent rays can be initialized directly at the corresponding BVH node rather than starting at the root. By storing and reusing the relationship between small tiles and BVH nodes, BMA reduces redundant traversal and thereby accelerates ray tracing.

### 1.4. Contributions

To the best of our knowledge, BMA is the first algorithm that uses a probabilistic approach to accelerate BVH traversal without relying on BVH reconstruction. The main contributions of this study are as follows:

- BMA (BMH Mapping Algorithm) is introduced as a novel approach for optimizing BVH traversal in ray tracing.
- A probabilistic model is proposed to estimate the intersection probability between rays and BVH nodes.
- The proposed algorithm is implemented on top of Embree, demonstrating its practicality for accelerating ray tracing.
- Experimental results show that BMA effectively accelerates BVH traversal.

The rest of this paper is organized as follows. Section 2 discusses related work. Section 3 provides a motivating example for BMA. Section 4 introduces the BMA algorithm. Section 5 presents and analyzes the experimental results. Section 6 provides the main conclusions of this study.

## 2. Related Work

Prior work closely related to BMA is reviewed below.

### 2.1. Hardware

Viitanen et al. [11] proposed MergeTree, which is the first hardware HLBVH builder architecture, enabling real-time ray tracing animation on mobile devices. It improves construction speed, reduces construction energy and memory traffic, and achieves strong performance. However, compared with the proposed method in the present study, it reduces tree quality and relies on specialized hardware. Doyle et al. [17] presented an FPGA-based prototype design that uses a CPU to construct the upper levels of the BVH and an accelerator to build the lower levels. This design can also skip empty space in some cases. Experimental results show that it outperforms individual CPU cores in terms of raw construction speed.

Although these hardware-based approaches achieve significant improvements in construction speed and overall performance, they depend on specialized hardware.

### 2.2. GPU-Based Ray Tracing

Recent GPU-accelerated ray tracing techniques have been widely studied to improve interactive rendering performance. Parker et al. [18] reported a comprehensive overview of GPU ray tracing, discussing architectural considerations, memory management, and parallelization strategies. Gunther et al. [19] demonstrated real-time GPU ray tracing using BVH-based packet traversal, highlighting hierarchical acceleration structures to optimize traversal performance. In a recent investigation, Chou and Aamodt [20] proposed Treelet Accelerated Ray Tracing on GPUs, which improves traversal efficiency by exploiting fine-grained treelet structures for parallel execution.

### 2.3. Traversal Orders

Furthermore, Nah et al. proposed SATO [15], an algorithm that adjusts the traversal order of nodes to accelerate shadow generation in interactive rendering. SATO is based on the observation that child nodes with larger surface areas are more likely to cause occlusions than those with smaller surface areas. Therefore, it prioritizes traversal of nodes with larger surface areas. SATO significantly reduces preprocessing overhead; however, it only focuses on accelerating shadow ray traversal. Ize and Hansen [21] proposed the Ray Termination Surface Area Heuristic (RTSAH) cost model to accelerate occlusion queries. RTSAH estimates the cost of child nodes to determine an efficient traversal order for rays, which can outperform strategies that prioritize closer child nodes, thereby reducing the total number of traversal steps and improving efficiency. Moreover, Feltman et al. [22] proposed the Shadow Ray Distribution Heuristic (SRDH), which estimates the cost of BVH traversal using shadow rays. In addition to determining traversal order based on this cost model, SRDH also constructs a BVH that is optimized for shadow ray traversal using previously collected traversal statistics. This approach reduces unnecessary BVH traversal during shadow computations and improves overall efficiency.

Overall, these ray tracing methods adjust the traversal order of BVH child nodes using different heuristics to reduce traversal cost and improve performance. However, they are primarily focused on shadow ray processing.

### 2.4. Utilizing Ray Locality

Hendrich et al. proposed Ray Classification [16], which combines ray classification with a hierarchical representation using a bounding volume hierarchy. The method constructs an index array in which each entry points to a child node, allowing direct traversal to the corresponding child node. It performs well across all evaluated aspects. However, compared to BMA, it has higher memory overhead and therefore requires further optimization. Benthin and Wald [23] proposed a specialized method for tracing soft shadows. Their approach can simultaneously track multiple frusta of rays, achieving up to a sevenfold speedup compared to the original method. However, this technique is specifically optimized for the Intel Larrabee architecture.

### 2.5. Image-Space Coherence

Previous work has explored the use of image-space coherence to accelerate approximate ray-traced image generation [24]. This approach exploits spatial and temporal coherence to reduce redundant ray computations by decomposing the image into coherent regions and reusing samples across frames, leading to efficiency gains in interactive rendering. While these techniques leverage image-space coherence, the proposed method differs in several key aspects. First, instead of focusing on frame-to-frame sample reuse, it introduces a large-tile structure that aggregates consecutive small tiles to exploit locality within a single image. Second, by applying a convolution-like operation over large tiles, the method reduces memory overhead and enhances computational efficiency for high-resolution workloads. Finally, the evaluation shows improved performance in scenarios where coherence is fragmented and traditional sample reuse becomes less effective.

Overall, these algorithms exploit ray locality to skip many redundant operations by leveraging similarities among rays, demonstrating strong performance.

## 3. Motivating Example

The BMA workflow is demonstrated using the example shown in Figure 1. A large tile is defined as a collection of consecutive small tiles; for instance, $\{(x, y) \mid x \in (0, 10), y \in (10, 15)\}$ and $\{(x, y) \mid x \in (11, 20), y \in (100, 105)\}$, where $x$ and $y$ denote positions on the canvas. Given the scene in Figure 1a, BMA divides the canvas into large tiles, indicated by white borders in Figure 1a,b. Figure 1b shows a zoomed-in region of the canvas, consisting of nine small tiles. The coordinates of the small tiles are also given in Figure 1b.

### 3.1. Sampling

For each large tile (potentially together with its neighboring large tiles), BMA further subdivides the region into small tiles of fixed size. For each small tile, BMA selects the center point of the tile as the sampling pixel to generate a primary ray. This primary ray is traced through the BVH, starting from the root node and proceeding to the intersected leaf node, thereby producing a complete sampling path. Given the BVH structure (as shown in Figure 1c) and the sampling pixels in Figure 1b, BMA collects the corresponding sampling paths, as shown in Figure 1d. For example, for the sampling pixel (125, 68), the sampling path starts from the BVH root node "a" and ends at the leaf node "n", which is intersected by its primary ray. Since refraction and reflection rays' processes are similar to those of primary rays, only primary rays are discussed in this example. As shown in Figure 1e, BMA organizes the sampling paths into matrices, where each element corresponds to a BVH node at a specific depth in the traversal path. For instance, for the sampling pixel (125, 68), the entry in the matrix at "depth 4" is "h", since the fourth element (zero-based indexing) of its sampling path is "h".

<p align="center"><img src="figures/figure1.png" alt="Figure 1" width="70%"></p>

**Figure 1.** A motivating example of rendering a small tile at (125, 68). In the scene shown in (**a**), BMA first divides the canvas into large tiles. White lines indicate the boundaries of each large tile, with three highlighted in this example. BMA further subdivides the large tiles into small tiles, as shown in (**b**), where nine small tiles are illustrated. BMA then selects a sampling pixel, marked with a red circle in each small tile, to generate rays and traverse BVH nodes. During traversal, BMA records the sampling path, as shown in (**d**), where the values are derived from (**c**). Next, BMA computes the probability using a convolution-like operation, as shown in (**e**,**f**). When this probability is not less than a threshold value, as shown in (**f**), BMA directly traverses the BVH starting from the corresponding intermediate node, as shown in the red region of (**g**), rather than restarting from the root node. The final result is shown in (**h**).

### 3.2. Mapping

The convolution-like operation considers only one or several adjacent large tiles, thereby reducing memory overhead. In this stage, BMA estimates the probability that all rays generated from a small tile intersect a given BVH node. For each sampling matrix, BMA applies a convolution-like operation using a convolution kernel. In this example, the kernel shown in Figure 1e is used, which assumes that the center tile has a greater influence on the probability than other tiles. After the convolution-like operation, the result for (125, 68) in matrix "depth 0" is "1 for a", meaning that BMA assigns a 100% probability to the event that all rays generated from this small tile intersect BVH node "a" at depth 0. The result for the same small tile in matrix "depth 2" is "0.9 for d and 0.1 for others", meaning that the probability that all rays intersect node "d" at depth 2 is 90%, while the probability of intersecting other nodes at this depth is 10%. If the probability of a node exceeds a threshold (0.9 in this example), BMA records that node, indicating that all rays generated from this small tile can start the BVH traversal from it. Otherwise, BMA records the BVH root node, indicating that no traversal optimization is applied for this small tile. BMA then searches the recorded nodes to identify the node with the maximum depth and stores it as the final mapping result. Consequently, all rays generated from this small tile start BVH traversal from this node instead of the root node. In Figure 1e, the maximum depth for (125, 68) is 3; therefore, in this case, all rays generated from (125, 68) can start BVH traversal from node "f". Figure 1g illustrates the mapping results for the nine small tiles. Compared to standard BVH traversal without BMA, this approach significantly reduces traversal time by adjusting the starting nodes.

### 3.3. BVH Traversal

For each pixel, BMA identifies the sampling pixel of the small tile to which it belongs and performs a BVH traversal starting from the mapped BVH node, based on the mapping results. For example, all rays generated from (125, 68) traverse BVH starting from node "f", while all rays generated from (126, 68) traverse the BVH starting from node "a". Although there are cases where some pixels within the small tile (125, 68) may be rendered with incorrect colors, the correct BVH traversal paths may not pass through "f". Empirically, the probability of such incorrect renderings is very low. Hence, BMA significantly reduces BVH traversal overhead while introducing only a slight image quality loss that is typically imperceptible to the human eye.

## 4. BVH Mapping Algorithm

The BVH Mapping Algorithm accelerates BVH traversal through three stages. Section 4.1 presents an overview of BMA. Sections 4.2–4.4 present the detailed algorithm for each of its three stages, respectively. Table 1 introduces the notation used, listing the data names on the left and their corresponding meanings on the right. The data used in Algorithms 1–4 are summarized in Table 1.

**Algorithm 1.** BMA

**Input:** `scene`: a collection of objects in a scene. `c`: 2D tensor, convolutional kernel.
**Output:** `pixels`: 2D tensor storing the color of pixels.

```text
 1  {l_0, l_1 .. l_(m_y-1)} ← Split(pixels)
 2  // The first two rows cannot complete the Sampling stage in the loop, so functions are called directly on them
 3  l_0 ← Sampling(0, pixels, scene)
 4  l_1 ← Sampling(1, pixels, scene)
 5  foreach i ∈ {0 .. m_y - 3} do
 6      l_(i+2) ← Sampling(i + 2, pixels, scene)
 7      p ← {l_i, l_(i+1), l_(i+2)}
 8      // Compute mapping
 9      m ← Mapping(p, c)
10      // Traverse BVH based on mapping
11      BVHShortcut(m, i + 1, pixels, scene)
12  end
13  BVHShortcut(empty, 0, pixels, scene)
14  BVHShortcut(empty, m_y - 1, pixels, scene)
```

**Algorithm 2.** Sampling

**Input:** `y`: y-coordinate. `scene`: a collection of objects in a scene.
**Output:** `pixels`: 2D tensor, stores the color of pixels. `LargeTile`: 3D tensor, stores BVH traversal path.

```text
 1  args ← initArgs()
 2  color ← initColor(args, NULL)
 3  foreach x ∈ {0 .. m_x} do
 4      {x_0, y_0} ← getSamplingPixel(x, y)
 5      color ← initColor(args, color)
 6      foreach r ∈ {0 .. r_1} do
 7          // Traverse BVH from BVH root node
 8          args ← BVHTraversal(bvhRoot, x_0, y_0, scene, ray)
 9          color ← updateColor(args, color)
10          // Obtain the sampling path
11          {bvhRoot .. leafNode} ← getSamplingPath(args)
12          // Store path
13          foreach d ∈ {d_1 .. d_2} do
14              LargeTile[r][d - d_1][x] ← path[d]
15          end
16      end
17      // Write color to pixels
18      pixels[x_0][y_0] = color
19  end
20  return LargeTile
```

**Algorithm 3.** Mapping

**Input:** `p`: 4D tensor, a matrix composed of sampled data from three large tiles. `c`: 2D tensor, convolutional kernel.
**Output:** `m`: 2D tensor, mapping map.

```text
 1  // Convolution-like operation: sum contributions from each unknown element
 2  foreach r ∈ {0 .. r_1}, x ∈ {1 .. m_x - 1} do
 3      foreach d ∈ {d_1 .. d_2} do
 4          map.clear()
 5          // Convolution-like operation
 6          foreach j ∈ {0 .. 2}, k ∈ {0 .. 2} do
 7              map[p[k][r][d][x + j - 1]] ← map[p[k][r][d][x + j - 1]] + c[j][k]
 8          end
 9          // Obtain the maximum coefficient
10          pair ← getPairWithMaxValue(map)
11          // If the maximum coefficient exceeds a threshold, store the corresponding BVH node in the mapping map
12          if pair.value - v ≥ 0 then
13              m[r][x] ← pair.key
14          else
15              break
16          end
17      end
18  end
19  return m
```

**Algorithm 4.** BVHShortcut

**Input:** `m`: 2D tensor, mapping map. `y`: y-coordinate. `scene`: a collection of objects in a scene.
**Output:** `pixels`: 2D tensor storing the color of pixels.

```text
 1  // Traverse small tiles
 2  foreach x ∈ {0 .. m_x} do
 3      // Traverse every pixel in the small tile
 4      foreach p_x ∈ {0 .. t_x}, p_y ∈ {0 .. t_y} do
 5          x_0, y_0 ← calculatePixelCoordinate(x, y, p_x, p_y)
 6          InitColor(color)
 7          foreach r ∈ {0 .. r_1} do
 8              // Skip sampling pixel that have already been rendered
 9              if isSamplingPixel(x_0, y_0) then
10                  continue
11              end
12              if m[r][x] ≠ 0 then
13                  // If mapping indicates a valid BVH node, start traversal from that node
14                  args ← BVHTraversal(m[r][x], x_0, y_0, scene, ray)
15              else
16                  // Otherwise, start traversal from the BVH root node
17                  args ← BVHTraversal(bvhRoot, x_0, y_0, scene, ray)
18              end
19              color ← updateColor(args, color)
20          end
21          // Write color to pixels
22          pixels[x_0][y_0] ← color
23      end
24  end
```

**Table 1.** Algorithm data.

|   Symbol   |                      Definition                       |
| :--------: | :---------------------------------------------------: |
|   $r_1$    | Maximum number of reflections or refractions of a ray |
|   $t_x$    |                 Width of small tiles                  |
|   $t_y$    |                 Height of small tiles                 |
|   $m_x$    |        Maximum x-coordinate of the small tile         |
|   $m_y$    |        Maximum y-coordinate of the small tile         |
|    $w$     |                  Width of the image                   |
|    $h$     |                  Height of the image                  |
|    $v$     |                    Threshold value                    |
| $d_1, d_2$ |                Depth range of the BVH                 |

### 4.1. Overview

BMA can be divided into three stages: Sampling, Mapping, and BVH traversal. In the Sampling stage, BMA generates samples and obtains the corresponding sampling paths. In the Mapping stage, BMA organizes the sampling paths into sampling matrices and computes probabilities using a convolution-like operation, which indicates how likely it is that all rays from a small tile intersect a specific BVH node. In the BVH traversal stage, BMA traverses the BVH starting from the mapped nodes according to the mapping results.

The details of BMA are given in Algorithm 1. First, BMA divides the canvas into large tiles (line 1). Since the first two rows cannot complete the sampling stage within the loop, BMA directly performs sampling for these two rows (lines 3–4). Then, BMA processes the remaining rows in a loop (lines 5–11). In each iteration, BMA samples the next large tile (line 6) and assembles the sampling results from three adjacent large tiles into a matrix (line 7). BMA then computes the mapping results by processing this matrix (line 9), which indicates the mapped BVH node used for subsequent traversal. Finally, BMA traverses the BVH according to the mapping results for the corresponding row (line 11). For the first and last rows, BMA performs BVH traversal directly from the root node by using an empty mapping, since the shortcut mapping is not applied to these regions (lines 12–13).

### 4.2. Sampling

Algorithm 2 implements the Sampling stage. The main components of Algorithm 2 are described as follows. BMA iterates over the fixed-size small tiles within a large tile (line 3). For each small tile, the center point is selected as the sampling pixel (line 4). For each ray generated from the sampling pixel, including the primary, reflection, and refraction rays, BMA traverses the BVH starting from the root node (line 8). The traversal results are used to update the pixel color (line 9), and the corresponding sampling path is obtained (line 11). This path is then stored in "LargeTile" for use in the Mapping stage (lines 13–14). In addition, rendering of the sampling pixel is completed during this stage, and the final color value is stored in "pixels" (line 18).

### 4.3. Mapping

Algorithm 3 implements the Mapping stage. The main components of Algorithm 3 are described as follows. The sampling paths obtained during the Sampling stage are stored in matrices, where each element represents a BVH node in the sampling path at a specific depth. For the sampling matrix "p", BMA performs a convolution-like operation using the convolution kernel "c" by accumulating the contributions of neighboring sampled nodes into a map (lines 5–7). Each key in the map represents a BVH node, and its value represents the corresponding accumulated probability. BMA then identifies the BVH node with the maximum accumulated probability (line 9). If this probability exceeds a predefined threshold (line 11), BMA records the corresponding BVH node in the mapping map (line 12). Otherwise, the depth traversal is terminated (line 13). Since the algorithm processes the sampling paths along the depth dimension, the mapping result is progressively updated with valid deeper nodes until the threshold condition is no longer satisfied. The process for reflection and refraction rays is similar to that for primary rays, as different rays are handled in the outer loop (line 2).

### 4.4. BVH Traversal

Algorithm 4 implements the BVH traversal stage. For each pixel, BMA identifies the small tile that contains the pixel and performs BVH traversal starting from the corresponding node according to the mapping results. The implementation details of the algorithm differ slightly from the conceptual description. For each small tile, Algorithm 4 first computes the coordinates of all pixels belonging to that tile (line 5). If a pixel is a sampling pixel used in the Sampling stage, Algorithm 4 skips it because it has already been rendered (lines 9–10). Otherwise, BVH traversal is performed using the starting node determined by the mapping results. If the mapping result "m" contains a valid non-root BVH node, traversal starts from this node (lines 11–13); otherwise, traversal starts from the root node (line 15). The handling of reflection and refraction rays is similar to that for primary rays, as different rays are handled in the ray loop (line 7). Finally, Algorithm 4 updates the pixel color using the BVH traversal results (line 16) and stores the final value in "pixels" (line 18).

## 5. Evaluation

BMA is demonstrated to be able to accelerate BVH traversal in Embree. The implementation is based on CPU execution in Embree and GPU-based rendering, using Embree [25, 26], one of the most efficient ray tracing kernel libraries. If BMA can accelerate BVH traversal in Embree, it is expected to be applicable to other high-performance ray tracing kernel libraries as well.

The experiments are conducted to address the following three research questions:

- RQ1. Is BMA effective in accelerating BVH traversal?
- RQ2. How much image quality loss does BMA introduce?
- RQ3. How much memory overhead does BMA incur?

### 5.1. Dataset

Six scenes (as shown in Table 2) are selected from the McGuire Computer Graphics Archive. This dataset is widely used in prior work [4, 27] for rendering evaluation.

**Table 2.** 3D scene dataset overview.

|                      Scene                      | Triangles | Vertices |  Size   |
| :---------------------------------------------: | :-------: | :------: | :-----: |
|     Chinese Dragon (abbreviated as dragon)      |  871,306  | 438,929  | 17.4 MB |
|                   Cornel\_box                   |    36     |    68    | 229 KB  |
|      Happy Buddha (abbreviated as buddha)       | 1,087,474 | 549,333  |  22 MB  |
| Breakfast Room (abbreviated as breakfast\_room) |  808,622  | 166,211  | 16.6 MB |
|   Conference Room (abbreviated as conference)   |  331,179  | 216,862  | 6.7 MB  |
|     Dabrovic Sponza (abbreviated as Sponza)     |  66,450   |  59,810  | 3.6 MB  |

### 5.2. Baseline

Embree [25, 26] is an open-source ray tracing library. Its kernel and Embree API are widely used in rendering applications, making it a common choice for projects requiring ray tracing [3, 4]. Embree supports quads, Catmull-Clark subdivision surfaces, hair geometries consisting of cubic Bezier curves, and many other features [25, 26]. Several algorithms used in Embree are based on published research, including methods for accelerating BVH traversal as well as techniques for geometry and memory optimization. As a result, Embree is considered a strong state-of-the-art baseline for comparison. To evaluate the performance of BMA in accelerating BVH traversal, the original Embree implementation is compared against an Embree version enhanced with BMA.

### 5.3. Metrics

All experiments are based on path tracing, rendering 100 frames of 1080P images, with a maximum path length of 5 for path tracing. Each frame triggers BMA once.

To evaluate the image quality loss introduced by BMA, PSNR (peak signal-to-noise ratio) and SSIM (structural similarity) are used as evaluation metrics:

$$
\mathrm{PSNR} = 10 \cdot \log_{10}\left(\frac{\mathrm{MAX}^2}{\mathrm{MSE}}\right)
$$

$$
\mathrm{SSIM}(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}
$$

PSNR and SSIM are widely used indicators for measuring image quality [28, 29].

To evaluate the memory overhead of BMA, memory consumption is directly recorded during program execution.

### 5.4. Computing Platform

All experiments were conducted on a Windows 10 desktop with 32 GB of memory and an Intel i5-7500 CPU. All rendering experiments were performed on an NVIDIA GPU, ensuring that the reported performance reflects GPU-based execution and leverages GPU parallelism for efficient processing.

### 5.5. Results

The experimental results are reported in Table 3. The table presents six sets of data, each occupying the left or right half of three rows, corresponding to six different scenes. For each set, the first row shows the rendering results with and without BMA. The numbers below the images indicate the number of triangles in each scene. The second row specifies the type of data for each group. From left to right, these are: memory usage during runtime; average number of BVH traversals per frame and their optimization efficiency with and without BMA; image rendering time and its corresponding optimization efficiency; PSNR; and SSIM. The units are indicated in parentheses at the bottom of the table. The third row provides the corresponding numerical values, where the data types and units match those defined in the second row.

**Table 3.** Rendering performance comparison with and without BMA across benchmark scenes.

*(a) Renderings*

| Scene (triangles)         |                        No BMA                        |                      With BMA                      |
| :------------------------ | :--------------------------------------------------: | :------------------------------------------------: |
| Dragon (871,306)          |   <img src="figures/dragon_noBMA.jpg" width="160">   |   <img src="figures/dragon_BMA.jpg" width="160">   |
| Buddha (1,087,474)        |   <img src="figures/buddha_noBMA.jpg" width="160">   |   <img src="figures/buddha_BMA.jpg" width="160">   |
| Cornell\_box (36)         |  <img src="figures/cornell_noBMA.jpg" width="160">   |  <img src="figures/cornell_BMA.jpg" width="160">   |
| breakfast\_room (808,622) | <img src="figures/breakfast_noBMA.jpg" width="160">  | <img src="figures/breakfast_BMA.jpg" width="160">  |
| Conference (331,179)      | <img src="figures/conference_noBMA.jpg" width="160"> | <img src="figures/conference_BMA.jpg" width="160"> |
| Sponza (66,450)           |   <img src="figures/sponza_noBMA.jpg" width="160">   |   <img src="figures/sponza_BMA.jpg" width="160">   |

*(b) Measurements*

| Scene           | Configuration | Memory size [MB] | Traversals per frame [-/%] | Render time [s/%] | PSNR [dB] | SSIM [-] |
| :-------------- | :------------ | ---------------: | -------------------------: | ----------------: | --------: | -------: |
| Dragon          | no BMA        |              276 |          29,971,056 / 100% |      32.94 / 100% |         - |        - |
| Dragon          | with BMA      |              276 |        21,021,681 / 70.14% |    29.92 / 90.83% |     37.32 |     0.97 |
| Buddha          | no BMA        |              304 |          11,872,798 / 100% |      14.22 / 100% |         - |        - |
| Buddha          | with BMA      |              304 |         7,383,077 / 62.18% |    10.96 / 77.07% |     43.58 |     0.99 |
| Cornell\_box    | no BMA        |              170 |          25,464,970 / 100% |      38.37 / 100% |         - |        - |
| Cornell\_box    | with BMA      |              171 |        24,233,022 / 95.16% |    37.56 / 97.89% |     45.98 |     0.99 |
| breakfast\_room | no BMA        |              221 |          95,109,121 / 100% |     141.45 / 100% |         - |        - |
| breakfast\_room | with BMA      |              221 |        88,321,506 / 92.86% |   132.80 / 93.88% |     39.29 |     0.98 |
| Conference      | no BMA        |              207 |         131,073,371 / 100% |     188.09 / 100% |         - |        - |
| Conference      | with BMA      |              208 |        83,221,358 / 63.49% |   138.78 / 73.78% |     42.75 |     0.96 |
| Sponza          | no BMA        |              189 |         159,185,414 / 100% |     187.10 / 100% |         - |        - |
| Sponza          | with BMA      |              190 |        82,669,808 / 51.93% |   117.76 / 62.94% |     37.52 |     0.93 |

### 5.6. Efficiency of BVH Traversal

The effectiveness of BMA in accelerating BVH traversal is evaluated. Twelve scenes are rendered, and both BVH traversal time and total rendering time are measured separately.

In Figure 2, the red bars represent the acceleration in BVH traversal, while the blue bars represent the acceleration in total rendering time.

Based on these results, two observations can be made.

- BMA is generally effective in accelerating rendering. As shown in Figure 2, BMA significantly improves BVH traversal performance, achieving a maximum speed-up of nearly 150%, a minimum of 105%, and a median of approximately 125%. Even for the worst-performing case (Cornel\_Box), the algorithm still provides weak but positive optimization effects. This indicates that the algorithm is able to avoid negative optimization.
- The algorithm has a weak optimization ability for scenes with shallow BVH or too many slender objects. A low complexity BVH can lead to a reduction in the efficiency of the algorithm. As shown in Figure 2, the optimization efficiency in the Cornel\_Box scene is the lowest because it contains only 36 triangles and has a shallow structure. Even though the algorithm can directly jump to specific BVH nodes, it cannot significantly reduce BVH traversal time. As shown in Figure 2, compared with other scenes, the algorithm also shows weaker optimization performance in the breakfast\_room scene because it contains many slender objects, such as table and chair legs, desk lamp wires, and cup handles. In the experiment, images were rendered at a resolution of $1920 * 1080$ pixels. This means that the length or width of these slender objects in the image is often less than or slightly greater than 16 pixels ($8 * 3 - 8$, where the convolution kernel size is 3 and the tile size is 8 pixels). As a result, these objects are difficult to detect during convolution-like operations and therefore cannot be effectively optimized. When rendering higher-resolution images, the size of slender objects increases accordingly, improving their probability of being recognized and thus better optimized.

<p align="center"><img src="figures/figure2.png" alt="Figure 2" width="60%"></p>

**Figure 2.** Speed-up of rendering time and BVH traversal. The data is calculated based on Table 3.

### 5.7. Image Quality Loss

Image quality loss introduced by BMA is evaluated by rendering images with and without BMA under the same conditions and computing the corresponding PSNR and SSIM values.

To further analyze the local image degradation caused by BMA, close-up comparisons are provided in Figure 3. The analysis focuses on regions containing slender primitives, such as thin chair legs and wires, as well as boundary regions where objects at different depths intersect. These areas are more sensitive to variations introduced by BVH traversal differences. The magnified results clearly show that most degradation is concentrated around thin structures and depth boundaries, while other regions remain largely unaffected.

|         (a) Reference image without BMA.         |       (b) Rendered image with BMA applied.       |
| :----------------------------------------------: | :----------------------------------------------: |
| <img src="figures/figure3a.png" alt="Figure 3a"> | <img src="figures/figure3b.png" alt="Figure 3b"> |

**Figure 3.** Close-up comparison of regions containing slender primitives and boundary areas where objects at different depths intersect. These regions highlight local degradation introduced by BMA.

The image quality loss caused by BMA is evaluated by rendering images with and without BMA under the same conditions and computing their PSNR and SSIM values. The blue curves in Figure 4 represent the PSNR values, while the blue curves in Figure 5 represent the SSIM values.

<p align="center"><img src="figures/figure4.png" alt="Figure 4" width="60%"></p>

**Figure 4.** Graph based on the Peak Signal-to-Noise Ratio (PSNR) image quality metric. The data are sourced from Table 3.

<p align="center"><img src="figures/figure5.png" alt="Figure 5" width="60%"></p>

**Figure 5.** Graph based on the Structural Similarity Index Measure (SSIM) image quality metric. The data are sourced from Table 3.

Based on these results, four observations are made:

- As shown in Figure 4 and Table 3, the PSNR values for all scenes are above 35. In particular, Buddha, Cornel\_Box, and Conference achieve PSNR values greater than 40, indicating excellent image quality. Dragon, breakfast\_room, and Sponza are close to 40. Overall, these results indicate that the image quality loss introduced by BMA is limited.
- As shown in Figure 5 and Table 3, the SSIM values for all scenes are above 0.90. In particular, Dragon, Buddha, Cornel\_box, breakfast\_room, and Conference achieve SSIM values greater than 0.95, indicating excellent image quality. Sponza obtains an SSIM of 0.93, which is still well above 0.90. The results indicate that the image quality loss caused by BMA is not significant.
- As shown in Figure 4 and Table 3, the PSNR values of Dragon, breakfast\_room, and Sponza are slightly below 40. This is because the image quality loss introduced by BMA depends on the convolution kernel used, and the kernel selected in the experiment is better suited to other scenes. Consequently, different convolution kernels may lead to different experimental results.
- As shown in Figures 4 and 5 and Table 3, these results can be interpreted as reflecting the rendering accuracy of the algorithm. The PSNR values for all scenes are above 35, and the SSIM values are above 0.90. These results indicate that the algorithm maintains a high level of correctness even under conditions involving multiple reflections.

As shown in Figure 3, clear differences can be observed between Figure 3a,b. These close-up views highlight local degradation around slender primitives and boundary regions, while most other regions remain largely unaffected.

To provide a clear comparison of total elapsed rendering time, Table 4 is presented. The results show that applying BMA consistently reduces overall processing time across all tested scenes, with speedups ranging from 1.02× to 1.59×. It can be observed that the total elapsed time decreases in all cases, confirming that the proposed method improves efficiency beyond per-frame traversal and memory statistics.

**Table 4.** Comparison of total elapsed rendering time across all scenes.

| Scene          | Without BMA [s] | With BMA [s] | Speedup |
| :------------- | :-------------: | :----------: | :-----: |
| Dragon         |      32.94      |    29.92     |  1.10×  |
| Buddha         |      14.22      |    10.96     |  1.30×  |
| Cornell Box    |      38.37      |    37.56     |  1.02×  |
| Breakfast Room |     141.45      |    132.80    |  1.07×  |
| Conference     |     188.09      |    138.78    |  1.36×  |
| Sponza         |     187.10      |    117.76    |  1.59×  |

### 5.8. Memory Overhead

Memory overhead introduced by BMA is evaluated by rendering images with and without BMA under identical conditions and recording the corresponding memory usage. The blue curves in Figure 4 represent the memory changes caused by BMA.

Based on these results, two observations can be made:

- The additional memory overhead introduced by BMA is negligible. As shown in Figure 6 and Table 3, the extra memory overhead for all scenes is below 1%. In particular, Dragon, Buddha, and breakfast\_room show no measurable increase in memory overhead. In contrast, Cornel\_Box, Conference, and Sponza exhibit only an additional 1 MB of memory usage, which still corresponds to less than 1% of the total memory. These results indicate that the memory overhead introduced by BMA is minimal.
- BMA reduces memory overhead through the use of large tiles. In the evaluation, each large tile is defined as having a size of $m_x \times 1$, where $m_x$ denotes the number of small tiles along the x-direction. Thus, each large tile corresponds to a single row of small tiles, which makes the design simple, intuitive, and easy to reproduce. As shown in Figure 6, the resulting additional memory overhead remains below 1%. This indicates that large tiles play an important role in reducing memory consumption.

<p align="center"><img src="figures/figure6.png" alt="Figure 6" width="60%"></p>

**Figure 6.** Memory usage changes caused by BMA. The data are calculated based on Table 3.

### 5.9. Discussions

This section discusses the advantages and limitations of BMA as well as the trade-off between image quality and rendering speed in its design and implementation.

#### 5.9.1. Applications

BMA is orthogonal to recent ray tracing acceleration methods and does not overlap with the core mechanisms of existing approaches. Therefore, it can be integrated as a relatively independent component into many existing optimization frameworks [4, 27, 30–32] to improve ray tracing acceleration capability. In particular, several BVH-based optimization algorithms [27, 31, 32] can complement BMA and potentially yield synergistic effects. For example, approaches that integrate BVHs of LODs across multiple levels of detail [27] are well aligned with the proposed method. In addition, BMA is independent of the BRDF, so it can also be applied to methods that optimize BRDF models [33]. Moreover, BMA shows good adaptability with some neural network rendering algorithms [34], because its output naturally serves as the coarse input required for these neural network renderings. When BMA and neural rendering methods are combined, they can achieve better results. Overall, due to its efficiency in accelerating BVH traversal, BMA can be applied broadly to ray-based rendering pipelines, particularly in systems where the BVH traversal strategy remains unchanged.

BMA can effectively accelerate BVH traversal. Although it may lead to a loss of image quality, its significant speed improvement is sufficient to compensate for this. However, BMA is not suitable for rendering tasks that require absolute visual accuracy. Instead, it is more appropriate for simple rendering, real-time path tracing, or as an auxiliary acceleration method to improve frame rates in specific situations.

#### 5.9.2. Limitations

BMA can be further improved in two directions: image quality loss and handling of slender objects.

A certain degree of image quality loss still exists in BMA. These losses are caused by convolution-like operations used in the method. Selecting a more suitable convolution kernel can help reduce image quality loss.

Currently, BMA is difficult to optimize for slender objects. Due to the size of small tiles, BMA has difficulty recognizing slender objects during the convolution step. Reducing the size of small tiles could help, but it would increase the total number of tiles and ultimately lead to a non-negligible overall convolution cost. One possible solution is to implement the algorithm on a GPU or NPU and offload this convolution-like operation to these accelerators.

## 6. Conclusions

A BVH Mapping Algorithm (BMA) has been introduced in this study, which performs sampling, probability estimation, and traversal based on computed probabilities. The proposed method is compatible with most existing optimization algorithms and can be integrated into them. BMA provides a new acceleration approach for ray tracing and shows potential for applications such as real-time ray tracing in 8K gaming and medium- to low-precision image rendering. In future work, the method will be extended to more complex scenes, and its implementation will be further optimized. While the current study focuses on CPU-based implementation of BMA, existing GPU-based approaches provide context for high-performance ray tracing and suggest promising directions for adapting and accelerating the proposed method on parallel hardware platforms.

---

**Author Contributions:** Conceptualization, S.C. and M.Y.; Methodology, S.C.; Software, S.C. and K.X.; Validation, S.C.; Formal analysis, S.C.; Investigation, S.C.; Resources, M.Y.; Data curation, S.C.; Writing—original draft, S.C.; Writing—review and editing, M.Y.; Visualization, S.C.; Supervision, S.C.; Project administration, S.C. All authors have read and agreed to the published version of the manuscript.

**Funding:** This research received no external funding.

**Institutional Review Board Statement:** Not applicable.

**Informed Consent Statement:** Not applicable.

**Data Availability Statement:** Data used in this study are available from the Computer Graphics Archive by Morgan McGuire.

**Acknowledgments:** The authors gratefully acknowledge the education and training provided by Wuhan University.

**Conflicts of Interest:** The authors declare no conflicts of interest.

## References

1. Roth, T.; Weier, M.; Bauszat, P.; Hinkenjann, A.; Li, Y. Hash-Based Hierarchical Caching and Layered Filtering for Interactive Previews in Global Illumination Rendering. *Computers* **2020**, *9*, 17.
2. Huai, H.; Feng, L.; Yuan, Z.; Li, Y.; Han, B.; Cheng, Q.; He, G. An RT-Supervised Simulation-to-Simulation Framework for Path Loss Radio Map Prediction Based on Geographic Environmental Information. *Electronics* **2026**, *15*, 1750.
3. Fascione, L.; Hanika, J.; Fajardo, M.; Christensen, P.; Burley, B.; Green, B. Path tracing in production—Part 1: Production renderers. In Proceedings of the ACM SIGGRAPH 2017 Courses, Los Angeles, CA, USA, 30 July–3 August 2017; pp. 1–39.
4. Nishidate, Y.; Fujishiro, I. Affine-Transformed Ray Alignment for Fast Ray Traversal. In Proceedings of the SIGGRAPH Asia 2022 Technical Communications, Daegu, Republic of Korea, 6–9 December 2022; pp. 1–4.
5. Lodato, F.; Salvo, P.; Folli, M.; Valbonesi, S.; Garzia, A.; Ruello, G.; Suman, R.; Perobelli, M.; Massa, R.; Iodice, A. Ray Tracing Simulators for 5G New Radio Systems: Comparative Analysis Through Urban Measurements at 27 GHz. *Network* **2026**, *6*, 26.
6. Trînc, E.C.; Ancuţi, C.; Vesa, A.; Simu, C.; Niţă, V.A.; Stolojescu-Crişan, C. 3D Urban Outdoor WiFi 7 Network Planning and Analysis Using Ray-Tracing and Machine Learning: Transformer-Based Surrogate Modeling for High-Resolution Digital Twin. *Sensors* **2026**, *26*, 2223.
7. Fan, C.; Zheng, J.; Wan, X.; Wei, X.; Nie, Y. Differentiable Automated Design of Automotive Freeform AR-HUD Optical Systems. *Photonics* **2026**, *13*, 337.
8. Balasus, J.; Wirth, F.; Herzog, A.; Khanh, T.Q. When Does Directional Reflectance Matter? Evaluating BRDF Effects in Plant Canopy Light Simulations. *Plants* **2026**, *15*, 1043.
9. Alibabaie, N.; Calabrò, A.; Marchetti, E. A Multi-Modal Benchmark Dataset for UAV Wireless Communication Research. *Drones* **2026**, *10*, 244.
10. Cetinkaya, G.; Genc, Y. An Optimization-Based Method for Relative Pose Estimation for Collaborating UAVs Using Observed Predefined Trajectories. *Drones* **2026**, *10*, 135.
11. Viitanen, T.; Koskela, M.; Jääskeläinen, P.; Kultala, H.; Takala, J. MergeTree: A Fast Hardware HLBVH Constructor for Animated Ray Tracing. *ACM Trans. Graph.* **2017**, *36*, 1–14.
12. Wang, F.; Wald, I.; Johnson, C.R. Interactive Rendering of Large-Scale Volumes on Multi-Core CPUs. In Proceedings of the 2019 IEEE 9th Symposium on Large Data Analysis and Visualization (LDAV), Vancouver, BC, Canada, 21 October 2019; pp. 27–36.
13. Wald, I.; Johnson, G.; Amstutz, J.; Brownlee, C.; Knoll, A.; Jeffers, J.; Gunther, J.; Navratil, P. OSPRay—A CPU Ray Tracing Framework for Scientific Visualization. *IEEE Trans. Vis. Comput. Graph.* **2017**, *23*, 931–940.
14. Knoll, A.; Thelen, S.; Wald, I.; Hansen, C.D.; Hagen, H.; Papka, M.E. Full-resolution interactive CPU volume rendering with coherent BVH traversal. In Proceedings of the 2011 IEEE Pacific Visualization Symposium, Hong Kong, China, 1–4 March 2011; pp. 3–10.
15. Nah, J.H.; Manocha, D. SATO: Surface Area Traversal Order for Shadow Ray Tracing. *Comput. Graph. Forum* **2014**, *33*, 167–177.
16. Hendrich, J.; Pospíšil, A.; Meister, D.; Bittner, J. Ray Classification for Accelerated BVH Traversal. *Comput. Graph. Forum* **2019**, *38*, 49–56.
17. Doyle, M.J.; Tuohy, C.; Manzke, M. Evaluation of a BVH Construction Accelerator Architecture for High-Quality Visualization. *IEEE Trans. Multi-Scale Comp. Syst.* **2018**, *4*, 83–94.
18. Parker, S.G.; Friedrich, H.; Luebke, D.; Morley, K.; Bigler, J.; Hoberock, J.; McAllister, D.; Robison, A.; Dietrich, A.; Humphreys, G.; et al. GPU ray tracing. *Commun. ACM* **2013**, *56*, 93–101.
19. Gunther, J.; Popov, S.; Seidel, H.P.; Slusallek, P. Realtime Ray Tracing on GPU with BVH-based Packet Traversal. In Proceedings of the 2007 IEEE Symposium on Interactive Ray Tracing, Ulm, Germany, 10–12 September 2007; pp. 113–118.
20. Chou, Y.H.; Aamodt, T.M. Treelet Accelerated Ray Tracing on GPUs. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Rotterdam, The Netherlands, 30 March–3 April 2025; Volume 2, pp. 1334–1347.
21. Ize, T.; Hansen, C. RTSAH Traversal Order for Occlusion Rays. *Comput. Graph. Forum* **2011**, *30*, 297–305.
22. Feltman, N.; Lee, M.; Fatahalian, K. *SRDH: Specializing BVH Construction and Traversal Order Using Representative Shadow Ray Sets*; The Eurographics Association: Eindhoven, The Netherlands, 2012; pp. 49–55.
23. Benthin, C.; Wald, I. Efficient ray traced soft shadows using multi-frusta tracing. In Proceedings of the Conference on High Performance Graphics 2009, New Orleans, LA, USA, 1–3 August 2009; pp. 135–144.
24. Akimoto, T.; Mase, K.; Suenaga, Y. Pixel-selected ray tracing. *IEEE Comput. Graph. Appl.* **1991**, *11*, 14–22.
25. Wald, I.; Woop, S.; Benthin, C.; Johnson, G.S.; Ernst, M. Embree: A kernel framework for efficient CPU ray tracing. *ACM Trans. Graph.* **2014**, *33*, 1–8.
26. Áfra, A.T.; Wald, I.; Benthin, C.; Woop, S. Embree ray tracing kernels: Overview and new features. In Proceedings of the ACM SIGGRAPH 2016 Talks, Anaheim, CA, USA, 24–28 July 2016; pp. 1–2.
27. Kulkarni, P.; Ikeda, S.; Harada, T. Fused BVH to Ray Trace Level of Detail Meshes. In Proceedings of the SIGGRAPH Asia 2022 Posters, Daegu, Republic of Korea, 6–9 December 2022; pp. 1–2.
28. Tang, S.; Wang, G.; Ran, Q.; Li, L.; Shen, L.; Tan, P. High-Resolution Volumetric Reconstruction for Clothed Humans. *ACM Trans. Graph.* **2023**, *42*, 1–15.
29. Wu, X.; Xu, J.; Zhang, X.; Bao, H.; Huang, Q.; Shen, Y.; Tompkin, J.; Xu, W. ScaNeRF: Scalable Bundle-Adjusting Neural Radiance Fields for Large-Scale Scene Rendering. *ACM Trans. Graph.* **2023**, *42*, 1–18.
30. Bartels, P.; Harada, T. Combining GPU Tracing Methods within a Single Ray Query. In Proceedings of the SIGGRAPH Asia 2022 Technical Communications, Daegu, Republic of Korea, 6–9 December 2022; pp. 1–4.
31. Derin, M.O.; Harada, T.; Takeda, Y.; Iba, Y. Sparse Volume Rendering using Hardware Ray Tracing and Block Walking. In Proceedings of the SIGGRAPH Asia 2021 Technical Communications, Tokyo, Japan, 14–17 December 2021; pp. 1–4.
32. Viitanen, T.; Koskela, M.; Jääskeläinen, P.; Kultala, H.; Takala, J. MergeTree: A HLBVH constructor for mobile systems. In Proceedings of the SIGGRAPH Asia 2015 Technical Briefs, Kobe, Japan, 2–5 November 2015; pp. 1–4.
33. Yang, X.; Lyu, A.; Xian, C.; Cai, H. Microfacet rendering with diffraction compensation. *Comput. Animat. Virtual Worlds* **2024**, *35*, e2253.
34. Ye, J.; Meng, X.; Guo, D.; Shang, C.; Mao, H.; Yang, X. Neural foveated super-resolution for real-time VR rendering. *Comput. Animat. Virtual Worlds* **2024**, *35*, e2287.

---

<sub>**Disclaimer/Publisher's Note:** The statements, opinions and data contained in all publications are solely those of the individual author(s) and contributor(s) and not of MDPI and/or the editor(s). MDPI and/or the editor(s) disclaim responsibility for any injury to people or property resulting from any ideas, methods, instructions or products referred to in the content.</sub>
