"""Exercise mask editing, layer isolation, persistence and interrupted gestures."""
import sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import nibabel as nib,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication,QMessageBox
from PySide6.QtCore import Qt
from geometry import Box,voxel_to_display
from main_window import MainWindow
from storage import lesion_from_box,load_annotations,mask_path
from roi_draw import label_on_slice,contours_from_label

class EditorLifecycleTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();root=Path(self.tmp.name);p=root/'tools_20261204';p.mkdir()
  for name in ['CT','PET_SUVbw']:nib.save(nib.Nifti1Image(np.ones((48,50,40),np.float32)*10,np.diag([-1.3,1.7,3.2,1.])),p/(name+'.nii.gz'))
  self.w=MainWindow(root);self.assertTrue(self.w.load_patient(p,sync=True))
 def tearDown(self):self.w._set_dirty(False);self.w.close();self.tmp.cleanup()
 def reset(self,plane):
  w=self.w;w.editor.reset();w._release_edit_buttons();w.study.mask[:]=0;w.study.mask[15:27,15:27,15:27]=1;w.study.mask[34:38,34:38,29:33]=2
  w.lesions=[lesion_from_box(w.study,1,Box(15,26,15,26,15,26),10,4.1,12**3),lesion_from_box(w.study,2,Box(34,37,34,37,29,32),10,4.1,64)]
  w._selected=1;w._box=w.lesions[0].box;w._ijk=(21,21,21);w._last_plane=plane;w._refresh()
 def saved(self):
  w=self.w;self.assertTrue(w._save());ls,arr,_=load_annotations(w.study);self.assertTrue(np.array_equal(w.study.mask,arr))
  disk=nib.load(mask_path(w.study));ct=nib.load(w.study.ct_path);self.assertEqual(disk.shape,ct.shape);self.assertTrue(np.allclose(disk.affine,ct.affine))
  self.assertEqual([l.voxel_count for l in ls],[int((arr==l.lesion_id).sum()) for l in ls]);self.assertEqual(ls[0].method,'manual');self.assertEqual(ls[0].box,w.lesions[0].box)
 def events(self,plane,points):
  w=self.w;w._on_tool_event(plane,*points[0],'start','left')
  for pt in points[1:]:w._on_tool_event(plane,*pt,'move','left')
  w._on_tool_event(plane,*points[-1],'finish','left')
 def test_brush_erase_and_pen_subtract_all_planes(self):
  for plane in ['axial','coronal','sagittal']:
   for tool in ['brush','pen']:
    with self.subTest(plane=plane,tool=tool):
     self.reset(plane);w=self.w;before=w.study.mask.copy()
     if tool=='brush':
      w.btn_brush.setChecked(True);p=voxel_to_display(plane,*w._ijk,w.study.ct.shape);w._on_tool_event(plane,*p,'click','right')
     else:
      w.btn_pen.setChecked(True);sl=label_on_slice(w.study.mask,plane,*w._ijk,1);rr,cc=np.nonzero(sl);c,r=float(np.median(cc)),float(np.median(rr))
      with patch.object(QApplication,'keyboardModifiers',return_value=Qt.KeyboardModifier.ShiftModifier):self.events(plane,[(c-3,r-3),(c+3,r-3),(c+3,r+3),(c-3,r+3)])
     self.assertLess(int((w.study.mask==1).sum()),int((before==1).sum()));self.assertTrue(np.array_equal(before==2,w.study.mask==2));self.saved()
 def test_polygon_nested_holes_survive_rasterization(self):
  from roi_draw import rasterize_many
  m=np.zeros((32,32,5),np.uint16);m[4:28,4:28,2]=1;m[10:22,10:22,2]=0;m[14:18,14:18,2]=1
  paths=contours_from_label(m,'axial',16,16,2,1);filled=rasterize_many(paths,(32,32))
  self.assertTrue(filled[5,5]);self.assertFalse(filled[11,11]);self.assertTrue(filled[15,15])
 def test_actual_drag_starts_from_mouse_down(self):
  from PySide6.QtCore import QPointF
  self.reset('axial');w=self.w;w.btn_brush.setChecked(True);events=[];w.axial.tool_event.connect(lambda *args:events.append(args))
  w.axial._on_drag(QPointF(10,10),QPointF(20,20));w.axial._on_finish(QPointF(10,10),QPointF(20,20))
  self.assertEqual(events[0][1:4],(10.0,10.0,'start'));self.assertEqual(events[1][1:4],(20.0,20.0,'move'))

 def test_resegmentation_of_manual_mask_requires_explicit_choice(self):
  self.reset('axial');w=self.w;w.lesions[0].method='manual';before=w.study.mask.copy();old=w._box;w._box=Box(16,25,16,25,16,25)
  with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.No):w._commit_box(1)
  self.assertTrue(np.array_equal(before,w.study.mask));self.assertEqual(w._box,old)
  w._box=Box(16,25,16,25,16,25)
  with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.Yes):w._commit_box(1)
  self.assertEqual(w.lesions[0].method,'suv41');self.assertFalse(np.array_equal(before,w.study.mask));w._undo_edit();self.assertTrue(np.array_equal(before,w.study.mask))

 def test_all_tools_all_planes_save_reload_undo(self):
  for plane in ['axial','coronal','sagittal']:
   for tool in ['brush','pen','polygon']:
    with self.subTest(plane=plane,tool=tool):
     self.reset(plane);w=self.w;before=w.study.mask.copy()
     if tool=='brush':
      w.btn_brush.setChecked(True);p=list(w._ijk);p[0 if plane!='sagittal' else 1]=28
      point=voxel_to_display(plane,*p,w.study.ct.shape);w._on_tool_event(plane,*point,'click','left')
     elif tool=='pen':
      w.btn_pen.setChecked(True);sl=label_on_slice(w.study.mask,plane,*w._ijk,1);rr,cc=np.nonzero(sl);c,r=int(cc.max()),int(np.median(rr))
      self.events(plane,[(c-1,r),(c+5,r),(c+5,r+5),(c-1,r+5)])
     else:
      w.btn_poly.setChecked(True);pts=w.editor.poly_paths[0];anchor=pts[int(np.argmax(pts[:,0]))]
      self.events(plane,[tuple(anchor),(float(anchor[0]+4),float(anchor[1]))])
     self.assertFalse(np.array_equal(before,w.study.mask));self.assertTrue(np.array_equal(before==2,w.study.mask==2))
     changed=np.argwhere(before!=w.study.mask);axis={'axial':2,'coronal':1,'sagittal':0}[plane];self.assertTrue(np.all(changed[:,axis]==w._ijk[axis]));self.saved()
     w._undo_edit();self.assertTrue(np.array_equal(before,w.study.mask));self.assertTrue(w._save());self.assertTrue(np.array_equal(load_annotations(w.study)[1],before))
 def test_brush_fast_stroke_is_continuous(self):
  self.reset('axial');w=self.w;w.study.mask[:]=0;w.lesions[0].voxel_count=0;w.lesions[1].voxel_count=0;w.btn_brush.setChecked(True);w.spin_brush.setValue(3)
  a=voxel_to_display('axial',8,8,21,w.study.ct.shape);b=voxel_to_display('axial',30,8,21,w.study.ct.shape)
  self.events('axial',[a,b]);self.assertTrue(np.all(w.study.mask[8:31,8,21]==1));self.saved()
 def test_polygon_interrupted_by_slice_change_can_save(self):
  self.reset('axial');w=self.w;w.btn_poly.setChecked(True);a=w.editor.poly_paths[0][0]
  w._on_tool_event('axial',*a,'start','left');w._on_tool_event('axial',float(a[0]+4),float(a[1]),'move','left');before=w.study.mask.copy()
  w._on_slice('axial',22)
  with patch.object(QMessageBox,'warning') as warning:
   self.assertTrue(w._save());warning.assert_not_called()
  self.assertTrue(np.array_equal(before,load_annotations(w.study)[1]))
 def test_undo_pending_pen_keeps_preceding_committed_edit(self):
  self.reset('axial');w=self.w;w.btn_brush.setChecked(True);point=voxel_to_display('axial',28,21,21,w.study.ct.shape);w._on_tool_event('axial',*point,'click','left');before=w.study.mask.copy()
  w.btn_pen.setChecked(True);w._on_tool_event('axial',10,10,'click','left');w._undo_edit();self.assertTrue(np.array_equal(before,w.study.mask))
 def test_polygon_can_load_full_slice_and_small_component(self):
  for kind in ['full','single']:
   with self.subTest(kind=kind):
    m=np.zeros((8,9,5),np.uint16)
    if kind=='full':m[:,:,2]=1
    else:m[3,4,2]=1
    self.assertTrue(contours_from_label(m,'axial',3,4,2,1))

if __name__=='__main__':unittest.main()
