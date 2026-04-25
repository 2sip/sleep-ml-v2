"""
MIT License

Copyright (c) 2026
"""

import unittest
import pandas as pd
import numpy as np
import os
import shutil

class TestLeakage(unittest.TestCase):
  def test_feature_columns_clean(self):
    # Check if features.csv (if exists) has any of the forbidden columns
    if os.path.exists("features.csv"):
      df = pd.read_csv("features.csv")
      leaky = ['Time_to_Event', 'Time_to_Last_Visit']
      for col in leaky:
        self.assertNotIn(col, df.columns)
      
      # Check if any NaN in Cognitive_Impairment
      self.assertEqual(df['Cognitive_Impairment'].isna().sum(), 0)

if __name__ == '__main__':
  unittest.main()
