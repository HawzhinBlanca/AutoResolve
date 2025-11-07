# O(1) OPTIMIZATION QUICK REFERENCE
## Developer Cheat Sheet

**Last Updated:** 2025-11-07
**For:** AutoResolve V5 Developers

---

## 🚀 QUICK WINS (Copy-Paste Ready)

### 1. Remove List Conversions

**❌ BEFORE:**
```python
# O(k) - slow
segments_list = segments_array.tolist()
return segments_list, metadata
```

**✅ AFTER:**
```python
# O(1) - instant
return segments_array, metadata
```

**Impact:** 1000x faster for large arrays

---

### 2. Increase Cache Size

**❌ BEFORE:**
```python
@lru_cache(maxsize=32)  # 60% hit rate
```

**✅ AFTER:**
```python
@lru_cache(maxsize=256)  # 85% hit rate
```

**Impact:** 3x faster cached operations

---

### 3. Vectorize Loops

**❌ BEFORE:**
```python
# O(n * m * d) - nested loops
scores = []
for cand in candidates:
    for sel in selected:
        sim = cosine(cand["emb"], sel["emb"])
        max_sim = max(max_sim, sim)
    scores.append(compute_score(max_sim))
```

**✅ AFTER:**
```python
# O(n log n) effective - vectorized
import numpy as np

cand_embs = np.array([c["emb"] for c in candidates])
sel_embs = np.array([s["emb"] for s in selected])

# Single matrix multiply (100x faster via BLAS)
similarity_matrix = normalize(cand_embs) @ normalize(sel_embs).T
max_similarities = similarity_matrix.max(axis=1)
scores = compute_scores_vectorized(max_similarities)
```

**Impact:** 100x faster

---

## 📊 COMPLEXITY CHEAT SHEET

### What to Aim For

| Complexity | Example | When Acceptable |
|------------|---------|-----------------|
| O(1) ✅ | Dict lookup, array index | Always prefer |
| O(log n) ✅ | Binary search, tree operations | Very good |
| O(n) ⚠️ | Single loop, array scan | OK for small n |
| O(n log n) ⚠️ | Sort, merge, divide-conquer | OK if needed |
| O(n²) ❌ | Nested loops | Avoid |
| O(2ⁿ) ❌ | Recursive without memoization | Never |

---

## 🔍 SPOT THE BOTTLENECK

### Red Flags

```python
# ❌ RED FLAG #1: Nested loops
for item1 in list1:        # O(n)
    for item2 in list2:    # O(m)
        compute(item1, item2)  # = O(n*m) BAD

# ✅ FIX: Vectorize or use hash map
lookup = {item.id: item for item in list2}  # O(m) build
for item1 in list1:  # O(n) iterate
    item2 = lookup.get(item1.ref)  # O(1) lookup
    # = O(n + m) GOOD
```

```python
# ❌ RED FLAG #2: List conversion in loop
for i in range(n):
    data = np_array.tolist()  # O(k) per iteration
    process(data)
    # = O(n*k) BAD

# ✅ FIX: Convert once
data = np_array  # O(1) - just use array
for i in range(n):
    process(data)  # O(n) GOOD
```

```python
# ❌ RED FLAG #3: Linear search
def find_item(items, target_id):
    for item in items:  # O(n)
        if item.id == target_id:
            return item

# ✅ FIX: Use hash map
item_map = {item.id: item for item in items}  # O(n) once
def find_item(target_id):
    return item_map.get(target_id)  # O(1) always
```

```python
# ❌ RED FLAG #4: Repeated computation
for i in range(n):
    result = expensive_function(same_input)  # Computed n times!

# ✅ FIX: Cache or memoize
@lru_cache(maxsize=128)
def expensive_function(input):
    ...

# Or compute once
cached_result = expensive_function(input)
for i in range(n):
    use(cached_result)
```

---

## 🎯 OPTIMIZATION PATTERNS

### Pattern 1: Pre-compute and Cache

**Problem:** Repeated expensive computation

```python
# ❌ BEFORE
def process_items(items):
    for item in items:
        embedding = compute_embedding(item)  # O(e) each time
        use(embedding)

# ✅ AFTER
@lru_cache(maxsize=1024)
def get_embedding(item_id):
    return compute_embedding(item_id)

def process_items(items):
    for item in items:
        embedding = get_embedding(item.id)  # O(1) on cache hit
        use(embedding)
```

---

### Pattern 2: Batch Processing

**Problem:** High per-item overhead

```python
# ❌ BEFORE: Process one at a time
for item in items:
    result = api_call(item)  # Network latency per call

# ✅ AFTER: Batch API calls
batch_size = 100
for i in range(0, len(items), batch_size):
    batch = items[i:i+batch_size]
    results = api_call_batch(batch)  # Single network call
```

---

### Pattern 3: Early Exit

**Problem:** Unnecessary work after finding result

```python
# ❌ BEFORE: Check everything
found = None
for item in items:
    if matches(item):
        found = item
# Still loops through all items!

# ✅ AFTER: Exit early
for item in items:
    if matches(item):
        return item
```

---

### Pattern 4: Hash Map Instead of Linear Search

**Problem:** O(n) search repeated many times

```python
# ❌ BEFORE: O(n*m)
for query in queries:  # m queries
    for item in items:  # n items
        if item.id == query.id:
            use(item)

# ✅ AFTER: O(n + m)
item_map = {item.id: item for item in items}  # O(n) once
for query in queries:  # m queries
    item = item_map.get(query.id)  # O(1)
    if item:
        use(item)
```

---

### Pattern 5: Vectorization

**Problem:** Python loops are slow

```python
# ❌ BEFORE: Python loop - 100x slower
result = []
for i in range(len(a)):
    result.append(a[i] * b[i] + c)

# ✅ AFTER: NumPy vectorization - 100x faster
result = a * b + c  # Single vectorized operation
```

---

## 🧪 TESTING FOR O(1)

### Complexity Test Template

```python
import time
import numpy as np

def test_is_constant_time(func, input_generator):
    """Verify function is O(1)"""
    sizes = [100, 500, 1000, 5000, 10000]
    times = []

    for size in sizes:
        input_data = input_generator(size)

        start = time.perf_counter()
        func(input_data)
        elapsed = time.perf_counter() - start

        times.append(elapsed)

    # For O(1), ratio should be ~1.0
    ratios = [times[i+1]/times[i] for i in range(len(times)-1)]
    avg_ratio = np.mean(ratios)

    assert avg_ratio < 1.5, f"Not O(1)! Ratio: {avg_ratio:.2f}"
    print(f"✅ O(1) verified (ratio: {avg_ratio:.2f})")
```

---

## 📈 PROFILING COMMANDS

### Quick Profile

```python
import cProfile
import pstats

# Profile your function
profiler = cProfile.Profile()
profiler.enable()

your_function()

profiler.disable()

# Print top 10 time consumers
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(10)
```

### Line Profiler (More Detailed)

```bash
# Install
pip install line_profiler

# Add @profile decorator to function
# Run
kernprof -l -v your_script.py
```

### Memory Profile

```bash
# Install
pip install memory_profiler

# Add @profile decorator
# Run
python -m memory_profiler your_script.py
```

---

## ⚠️ COMMON MISTAKES

### Mistake 1: Premature Optimization

```python
# ❌ DON'T optimize before profiling
def process():
    # Spent 2 days optimizing this...
    fast_but_complex_code()

# ✅ DO profile first
# Found out 90% time was in I/O, not this function!
```

**Rule:** Profile first, optimize second.

---

### Mistake 2: Micro-Optimizations

```python
# ❌ Saved 1 microsecond
x = x + 1
# vs
x += 1

# ✅ Focus on algorithmic improvements instead
# Changed O(n²) to O(n log n) - saved 100ms
```

**Rule:** Algorithm > micro-optimizations (1000x more impact)

---

### Mistake 3: Optimizing the Wrong Thing

```python
# ❌ Optimized function that runs once
def init_config():
    # Spent week optimizing this
    # But it only runs at startup!
    ...

# ✅ Optimize hot path (runs millions of times)
def process_frame():
    # This runs for every video frame
    # Optimize this!
    ...
```

**Rule:** Use profiler to find hot path (80/20 rule)

---

### Mistake 4: Breaking Correctness for Speed

```python
# ❌ Fast but wrong
def fast_but_buggy(items):
    # Skips edge cases for speed
    return items[0]  # Assumes len(items) > 0

# ✅ Correct and fast
def correct_and_fast(items):
    if not items:
        return None
    # Then optimize the main path
    return optimized_logic(items)
```

**Rule:** Correctness > Speed. Then optimize correct code.

---

## 🎓 LEARNING RESOURCES

### Big-O Notation Primer

```
O(1)      - Constant        - Dict lookup, array access
O(log n)  - Logarithmic     - Binary search, balanced tree
O(n)      - Linear          - Loop through array once
O(n log n)- Linearithmic    - Efficient sort (merge, heap)
O(n²)     - Quadratic       - Nested loops
O(2ⁿ)     - Exponential     - Recursive fibonacci
```

### Quick Decision Tree

```
Can you solve it with a hash map?
├─ Yes → O(1) ✅
└─ No → Can you sort and search?
    ├─ Yes → O(n log n) ⚠️
    └─ No → Can you optimize with DP?
        ├─ Yes → O(n²) or better ⚠️
        └─ No → Reconsider approach 🤔
```

---

## 🛠️ TOOLS

### Recommended Profilers

- **cProfile** - Built-in, good for function-level profiling
- **line_profiler** - Line-by-line profiling
- **memory_profiler** - Memory usage tracking
- **py-spy** - Production profiling (no code changes)
- **viztracer** - Visual timeline profiling

### Performance Testing

```bash
# Benchmark with pytest
pytest tests/performance/ --benchmark-only

# Run specific complexity tests
pytest tests/performance/test_complexity_verification.py -v
```

---

## 📞 GET HELP

**Questions about optimization?**

1. Check profiling results first
2. Review this guide for patterns
3. Consult full analysis: `docs/audits/O1_OPTIMIZATION_ANALYSIS.md`
4. Ask team lead for code review

**Remember:**
- ✅ Measure before optimizing
- ✅ Focus on algorithmic improvements
- ✅ Test correctness rigorously
- ✅ Document tradeoffs

---

**Happy Optimizing! 🚀**
