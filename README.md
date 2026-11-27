# Matrix Toolkit

A small Python library and command-line tool that implements core matrix
algebra from scratch. It was made as a hands-on companion to studying
*Matrix Algebra for Engineers*.

Only the Python standard library is used. Results for RREF, determinant,
inverse, solving and LU are exact because they use `fractions.Fraction`.

## What it implements

| Function | Topic |
|----------|-------|
| `rref`, `rank` | Gaussian elimination, pivots, rank |
| `determinant` | Determinant via elimination |
| `inverse` | Inverse via augmented matrix `[A \| I]` |
| `solve` | Solving `Ax = b` |
| `lu_decompose` | LU decomposition with partial pivoting (`PA = LU`) |
| `gram_schmidt` | Orthonormal basis |
| `least_squares` | Best-fit solution using normal equations |
| `power_iteration` | Dominant eigenvalue and eigenvector |

## Requirements

Python 3.8+

## Command-line usage

```bash
python matrix_toolkit.py det   "2,1;5,3"
python matrix_toolkit.py inv   "2,1;5,3"
python matrix_toolkit.py rank  "1,2;2,4"
python matrix_toolkit.py rref  "1,2,3;4,5,6"
python matrix_toolkit.py solve "2,1;5,3" "4,7"
python matrix_toolkit.py lu    "0,2,1;1,1,1;2,1,3"
python matrix_toolkit.py eig   "2,0;0,1"
```

Rows are separated by `;` and values by `,`.

## Library usage

```python
import matrix_toolkit as mt

print(mt.solve([[2, 1], [5, 3]], [4, 7]))        # [Fraction(5, 1), Fraction(-6, 1)]
print(mt.least_squares([[1, 0], [1, 1], [1, 2]], [1, 3, 5]))  # line fit
```

## Run the tests

```bash
python -m unittest -v
```

## Ideas for future work

- Eigenvalues for all eigenpairs (QR algorithm)
- Null space and column space
- Plotting least-squares fits with matplotlib

## License

MIT
