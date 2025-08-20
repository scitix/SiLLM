import torch
import time
import gc
from typing import Tuple, Dict, List
from collections import OrderedDict

class TensorCache:
    """A cache for 2D PyTorch tensors on CPU with LRU replacement.

    Attributes:
        capacity: Total cache capacity in bytes.
        dtype: Data type of cached tensors (e.g., torch.float32).
        cache: OrderedDict mapping shapes to (tensor, in_use) pairs.
        used_size: Current size of cached tensors in bytes.
    """
    def __init__(self, capacity: int, dtype: torch.dtype):
        """Initialize the tensor cache.

        Args:
            capacity: Maximum cache size in bytes.
            dtype: Data type for all tensors (e.g., torch.float32).
        """
        self.capacity = capacity
        self.dtype = dtype
        self.cache: Dict[Tuple[int, int], Tuple[torch.Tensor, bool]] = OrderedDict()
        self.used_size = 0
        self._item_size = torch.tensor(0, dtype=dtype).element_size()

    def get(self, shape: Tuple[int, int]) -> torch.Tensor:
        """Retrieve or allocate a tensor with the given shape.

        Args:
            shape: Tuple of (rows, cols) for the 2D tensor.

        Returns:
            A tensor of the requested shape, either from cache or newly allocated.
        """
        rows, cols = shape
        tensor_size = rows * cols * self._item_size

        # Check for cache hit
        if shape in self.cache:
            tensor, in_use = self.cache[shape]
            if not in_use:
                # Mark as in use and move to end (most recently used)
                self.cache[shape] = (tensor, True)
                self.cache.move_to_end(shape)
                return tensor
            else:
                raise RuntimeError(f"Tensor of shape {shape} is already in use.")

        # Cache miss: Check if we can allocate
        if self.used_size + tensor_size <= self.capacity:
            # Allocate new tensor
            tensor = torch.empty(shape, dtype=self.dtype, device='cpu')
            self.cache[shape] = (tensor, True)
            self.used_size += tensor_size
            self.cache.move_to_end(shape)
            return tensor

        # Cache miss and no space: Evict LRU until enough space
        evictable_exists = False
        for lru_shape in list(self.cache.keys()):
            _, lru_in_use = self.cache[lru_shape]
            if lru_in_use:
                break
            else:
                # Evict this tensor
                lru_size = lru_shape[0] * lru_shape[1] * self._item_size
                self.used_size -= lru_size
                del self.cache[lru_shape]
                
            if self.used_size + tensor_size <= self.capacity:
                break

        # After eviction, check if we can allocate
        if self.used_size + tensor_size <= self.capacity:
            tensor = torch.empty(shape, dtype=self.dtype, device='cpu')
            self.cache[shape] = (tensor, True)
            self.used_size += tensor_size
            self.cache.move_to_end(shape)
            return tensor
        else:
            # If still no space, raise an error
            raise RuntimeError("Cannot allocate tensor: insufficient cache capacity after eviction.")

    def put(self, tensor: torch.Tensor) -> None:
        """Release a tensor back to the cache, marking it as not in use.

        Args:
            tensor: The tensor to release.

        Raises:
            ValueError: If the tensor is not in the cache.
        """
        shape = tuple(tensor.shape)
        if shape not in self.cache or self.cache[shape][0] is not tensor:
            raise ValueError("Tensor not found in cache.")
        # Mark tensor as not in use
        self.cache[shape] = (tensor, False)
        self.cache.move_to_end(shape, last=False)

    def __del__(self):
        """Destructor to release all cached tensors."""
        self.cache.clear()
        self.used_size = 0
        
        
# def assert_true(condition, message):
#     """Helper function to check a condition and print pass/fail."""
#     if condition:
#         print(f"PASS: {message}")
#     else:
#         print(f"FAIL: {message}")
#         raise AssertionError(message)

# def run_benchmark():
#     """Run benchmark tests for TensorCache."""
#     print("Starting TensorCache benchmark...")
#     dtype = torch.float32
#     item_size = torch.tensor(0, dtype=dtype).element_size()  # 4 bytes for float32
#     capacity = 100 * 100 * item_size  # 40KB capacity
#     cache = TensorCache(capacity=capacity, dtype=dtype)

#     # Test 1: Cache hit
#     print("\nTest 1: Cache hit")
#     shape = (50, 50)  # 10KB
#     tensor1 = cache.get(shape)
#     tensor1.fill_(1.0)
#     cache.put(tensor1)
#     tensor2 = cache.get(shape)
#     assert_true(tensor1 is tensor2, "Cache hit should return the same tensor")
#     assert_true(tensor2.sum().item() == 50 * 50 * 1.0, "Tensor contents should be preserved")
#     assert_true(cache.used_size == 50 * 50 * item_size, "Used size should match")

#     # Test 2: Cache miss with sufficient capacity
#     print("\nTest 2: Cache miss with sufficient capacity")
#     shape2 = (60, 60)  # 14.4KB
#     tensor3 = cache.get(shape2)
#     assert_true(tensor1 is not tensor3, "Different shapes should yield different tensors")
#     assert_true(tensor3.shape == shape2, "Allocated tensor should have requested shape")
#     assert_true(cache.used_size == (50 * 50 + 60 * 60) * item_size, "Used size should match")

#     # Test 3: LRU eviction
#     print("\nTest 3: LRU eviction")
#     cache.put(tensor3)  # Make tensor3 not in use
#     shape3 = (70, 70)  # 19.6KB
#     tensor4 = cache.get(shape3)
#     assert_true(shape not in cache.cache, "LRU tensor (shape1) should be evicted")
#     assert_true(shape2 in cache.cache, "shape2 should still be in cache")
#     assert_true(shape3 in cache.cache, "shape3 should be in cache")
#     assert_true(tensor4.shape == shape3, "New tensor should have requested shape")
#     assert_true(cache.used_size <= capacity, "Used size should not exceed capacity")

#     # Test 4: In-use protection
#     print("\nTest 4: In-use protection")
#     cache = TensorCache(capacity=capacity, dtype=dtype)  # Reset cache
#     shape1 = (50, 50)  # 10KB
#     shape2 = (60, 60)  # 14.4KB
#     shape3 = (80, 80)  # 25.6KB
#     tensor1 = cache.get(shape1)
#     tensor2 = cache.get(shape2)
#     cache.put(tensor2)  # Only tensor2 is not in use
#     tensor3 = cache.get(shape3)
#     assert_true(shape1 in cache.cache, "In-use tensor (shape1) should not be evicted")
#     assert_true(shape2 not in cache.cache, "Not-in-use tensor (shape2) should be evicted")
#     assert_true(shape3 in cache.cache, "shape3 should be in cache")
#     assert_true(tensor3.shape == shape3, "New tensor should have requested shape")

#     # Test 5: Insufficient capacity
#     print("\nTest 5: Insufficient capacity")
#     cache = TensorCache(capacity=capacity, dtype=dtype)  # Reset cache
#     shape = (100, 100)  # 40KB
#     cache.get(shape)  # Fills capacity
#     larger_shape = (200, 200)  # 160KB
#     try:
#         cache.get(larger_shape)
#         assert_true(False, "Should raise RuntimeError for insufficient capacity")
#     except RuntimeError:
#         assert_true(True, "Correctly raised RuntimeError for insufficient capacity")

#     # Test 6: Invalid put
#     print("\nTest 6: Invalid put")
#     tensor = torch.empty((50, 50), dtype=dtype, device='cpu')
#     try:
#         cache.put(tensor)
#         assert_true(False, "Should raise ValueError for invalid tensor")
#     except ValueError:
#         assert_true(True, "Correctly raised ValueError for invalid tensor")

#     # Test 7: Resource cleanup
#     print("\nTest 7: Resource cleanup")
#     cache = TensorCache(capacity=capacity, dtype=dtype)
#     tensor = cache.get((50, 50))
#     cache.put(tensor)
#     cache_id = id(cache)
#     del cache
#     gc.collect()
#     new_cache = TensorCache(capacity=capacity, dtype=dtype)
#     new_tensor = new_cache.get((50, 50))
#     assert_true(new_tensor.shape == (50, 50), "New cache should allocate correctly")
#     assert_true(id(new_cache) != cache_id, "New cache should be distinct")

#     # Test 8: Performance
#     print("\nTest 8: Performance")
#     cache = TensorCache(capacity=capacity, dtype=dtype)
#     shape = (50, 50)
#     iterations = 1000
#     get_times = []
#     put_times = []

#     for _ in range(iterations):
#         start = time.perf_counter()
#         tensor = cache.get(shape)
#         get_times.append(time.perf_counter() - start)
        
#         start = time.perf_counter()
#         cache.put(tensor)
#         put_times.append(time.perf_counter() - start)

#     avg_get_time = sum(get_times) / iterations * 1e6  # Convert to microseconds
#     avg_put_time = sum(put_times) / iterations * 1e6
#     print(f"Average get time: {avg_get_time:.2f} µs")
#     print(f"Average put time: {avg_put_time:.2f} µs")
#     assert_true(avg_get_time < 1000, "Average get time should be reasonable")
#     assert_true(avg_put_time < 1000, "Average put time should be reasonable")

#     print("\nBenchmark completed successfully!")

# if __name__ == '__main__':
#     run_benchmark()