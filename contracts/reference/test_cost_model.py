import unittest
from cost_model import *

class Costs(unittest.TestCase):
    def test_symbol_bits(self):
        self.assertEqual(symbol_bits(1), 0)
        self.assertEqual(symbol_bits(1000), 10)
        self.assertEqual(symbol_bits(10000), 14)
        with self.assertRaises(ValueError): symbol_bits(0)
    def test_library(self):
        self.assertEqual(LibraryBudget().total(), 582_400_000)
        self.assertEqual(LibraryBudget().parts()['edges'], 320_000_000)
        self.assertEqual(LibraryBudget(concepts=0, procedures=0).total(), 0)
    def test_flops(self):
        self.assertEqual(dense_weight_flops(100_000_000), 200_000_000)
        self.assertEqual(low_rank_message_flops(100,64,8),204_800)
    def test_state(self):
        self.assertEqual(kv_bytes(12,512,4,64,2),6_291_456)
        self.assertEqual(fast_weight_bytes(12,8,64,2),786_432)
    def test_break_even(self):
        self.assertEqual(break_even_calls(1000,10,2),125)
        self.assertIsNone(break_even_calls(1000,2,10))
        with self.assertRaises(ValueError): break_even_calls(-1,10,2)

if __name__=='__main__': unittest.main()
