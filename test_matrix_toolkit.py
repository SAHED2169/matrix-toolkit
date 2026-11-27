import unittest
from fractions import Fraction as F

import matrix_toolkit as mt


class MatrixToolkitTests(unittest.TestCase):
    def test_rank(self):
        self.assertEqual(mt.rank([[1, 2], [2, 4]]), 1)
        self.assertEqual(mt.rank([[1, 0], [0, 1]]), 2)

    def test_determinant(self):
        self.assertEqual(mt.determinant([[2, 1], [5, 3]]), 1)
        self.assertEqual(mt.determinant([[1, 2], [2, 4]]), 0)
        self.assertEqual(mt.determinant([[0, 1], [1, 0]]), -1)

    def test_inverse(self):
        A = [[2, 1], [5, 3]]
        self.assertEqual(mt.multiply(A, mt.inverse(A)), mt.identity(2))

    def test_singular_inverse_raises(self):
        with self.assertRaises(ValueError):
            mt.inverse([[1, 2], [2, 4]])

    def test_solve(self):
        self.assertEqual(mt.solve([[2, 1], [5, 3]], [4, 7]), [F(5), F(-6)])

    def test_solve_singular_raises(self):
        with self.assertRaises(ValueError):
            mt.solve([[1, 2], [2, 4]], [1, 2])

    def test_lu(self):
        A = [[0, 2, 1], [1, 1, 1], [2, 1, 3]]
        P, L, U = mt.lu_decompose(A)
        self.assertEqual(mt.multiply(P, mt.to_fractions(A)), mt.multiply(L, U))

    def test_gram_schmidt_orthonormal(self):
        q = mt.gram_schmidt([[1, 1, 0], [1, 0, 1]])
        dot = sum(a * b for a, b in zip(q[0], q[1]))
        self.assertAlmostEqual(dot, 0.0, places=9)
        for v in q:
            self.assertAlmostEqual(sum(x * x for x in v), 1.0, places=9)

    def test_least_squares_line_fit(self):
        # points (0,1),(1,3),(2,5) lie on y = 2x + 1
        A = [[1, 0], [1, 1], [1, 2]]
        self.assertEqual(mt.least_squares(A, [1, 3, 5]), [F(1), F(2)])

    def test_power_iteration(self):
        value, _ = mt.power_iteration([[2, 0], [0, 1]])
        self.assertAlmostEqual(value, 2.0, places=6)

    def test_parse_matrix(self):
        self.assertEqual(mt.parse_matrix("1,2;3,4"), [[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            mt.parse_matrix("1,2;3")


if __name__ == "__main__":
    unittest.main()
