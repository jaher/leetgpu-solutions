# Rainbow Table

> LeetGPU challenge #24 (easy). Statement as published on leetgpu.com; converted from the challenge page.

Implement a program that performs `R` rounds of parallel hashing on an array of 32-bit integers using the provided hash function.
The hash should be applied `R` times iteratively (the output of one round becomes the input to the next).

## Implementation Requirements

- External libraries are not permitted

- The `solve` function signature must remain unchanged

- The final result must be stored in array `output`

## Example 1:

```
Input:  numbers = [123, 456, 789], R = 2
Output: hashes = [1636807824, 1273011621, 2193987222]
```

## Example 2:

```
Input:  numbers = [0, 1, 2147483647], R = 3
Output: hashes = [96754810, 3571711400, 2006156166]
```

## Constraints

- 1 ≤ `N` ≤ 10,000,000

- 1 ≤ `R` ≤ 100

- 0 ≤ `input[i]` ≤ 2147483647

- Performance is measured with `N` = 5,000,000

