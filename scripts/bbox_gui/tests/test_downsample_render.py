"""Large RGB images become float after automatic downsampling."""
import sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from viewer import PlaneView

class DownsampleRenderTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
 def test_large_rgb_renders_at_all_downsample_factors_and_modes(self):
  from viewer import compose_slice
  for plane in ['axial','coronal','sagittal']:
   view=PlaneView(plane,plane,'R','L')
   try:
    ct=np.zeros((513,517),np.float32);pet=np.full_like(ct,3)
    for mode in ['ct','pet','fusion']:
     rgb=compose_slice(ct,pet,None,mode=mode,wl=40,ww=400,suv_min=0,suv_max=6,fusion=.45,selected_label=0)
     for factor in [(1,1),(2,2),(2,3),(4,4),(8,8)]:
      with self.subTest(plane=plane,mode=mode,factor=factor):
       view.set_image(rgb,(517,513,513),(256,256,256),1.3,3.27,512,plane)
       with patch.object(view.image,'_computeDownsampleFactors',return_value=factor):view.image.render()
       self.assertIsNotNone(view.image.qimage);self.assertFalse(view.image.qimage.isNull())
       self.assertGreater(view.image.qimage.pixelColor(10,10).red(),0)
   finally:view.close()
 def test_rgb_levels_do_not_change_ct_pet_or_mask_arrays(self):
  view=PlaneView('axial','axial','R','L');rgb=np.ones((512,512,3),np.float32)*.5;old=rgb.copy()
  try:
   view.set_image(rgb,(512,512,10),(1,1,1),1,1,9,'axial')
   with patch.object(view.image,'_computeDownsampleFactors',return_value=(4,4)):view.image.render()
   self.assertTrue(np.array_equal(rgb,old));self.assertAlmostEqual(view.image.qimage.pixelColor(10,10).red(),127,delta=1)
  finally:view.close()
