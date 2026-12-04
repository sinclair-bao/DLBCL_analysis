"""Cross-plane resize regressions, including actual viewport mouse events."""
import sys,tempfile,unittest
from pathlib import Path
import numpy as np,nibabel as nib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtCore import QPointF,Qt,QEvent
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from geometry import voxel_to_display
from main_window import MainWindow
from storage import load_annotations

class ThinViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);p=self.root/'thin_20261204';p.mkdir()
        ct=np.zeros((64,70,60),np.float32);pet=ct.copy();pet[20:42,20:42,20:42]=5;pet[30,30,30]=10
        for name,arr in [('CT',ct),('PET_SUVbw',pet)]:nib.save(nib.Nifti1Image(arr,np.diag([1.3,1.7,3.2,1.])),p/(name+'.nii.gz'))
        self.w=MainWindow(self.root);self.assertTrue(self.w.load_patient(p,sync=True));self.w.resize(1500,900);self.w.show();self.app.processEvents()
    def tearDown(self):self.w._set_dirty(False);self.w.close();self.app.sendPostedEvents(None,QEvent.Type.DeferredDelete);self.tmp.cleanup()
    def create(self,plane):
        w=self.w
        if w.lesions:
            w.lesions=[];w.study.mask[:]=0;w._selected=None;w._clear_box();w._refresh()
        w._ijk=(30,30,30);w._refresh();view=getattr(w,plane)
        ends={'axial':((24,24,30),(36,36,30)), 'coronal':((24,30,24),(36,30,36)), 'sagittal':((30,24,24),(30,36,36))}[plane]
        points=[QPointF(*voxel_to_display(plane,*p,w.study.ct.shape)) for p in ends]
        view._on_drag(*points);view._on_finish(*points)
        self.app.processEvents();self.assertEqual(len(w.lesions),1)
        return w._box,w._selected
    def handles(self,view):
        xs,ys=view._outline_mm(view._region,*view._index);hx,hy=view._handle_points(xs,ys)
        return [QPointF(x/view._col_mm,y/view._row_mm) for x,y in zip(hx,hy)]
    def test_all_planes_all_corners_expand_existing_label_without_jump(self):
        for created in ['axial','coronal','sagittal']:
            for target in ['axial','coronal','sagittal']:
                if target==created:continue
                for corner in range(4):
                    with self.subTest(created=created,target=target,corner=corner):
                        b,lid=self.create(created);w=self.w;view=getattr(w,target)
                        self.assertIsNotNone(view._region)
                        point=self.handles(view)[corner]
                        self.assertNotEqual(view._classify(point.x(),point.y()),'outside')
                        c0,c1,r0,r1=view._display_bounds(b,*view._index)
                        thin_col=c0==c1
                        sign=-1 if (corner in (0,3) if thin_col else corner in (0,1)) else 1
                        end=QPointF(point.x()+sign*5 if thin_col else point.x(),point.y() if thin_col else point.y()+sign*5)
                        view._on_drag(point,point)
                        self.assertEqual(w._box,b)  # spread handles must not jump 12 voxels
                        view._on_drag(point,end);view._on_finish(point,end)
                        self.assertEqual([l.lesion_id for l in w.lesions],[lid])
                        axis={'axial':'k','coronal':'j','sagittal':'i'}[created]
                        self.assertEqual(getattr(w._box,axis+'1')-getattr(w._box,axis+'0'),5)
                        self.assertGreater(np.count_nonzero(w.study.mask==lid),13*13)
                        for v in w.views:self.assertIsNotNone(v._region)
                        self.assertTrue(w._save());ls,mask,_=load_annotations(w.study)
                        self.assertEqual(ls[0].box,w._box);self.assertTrue(np.array_equal(mask,w.study.mask))
    def test_click_spread_handle_does_not_move_other_planes_outside_box(self):
        self.create('axial')
        before = self.w._ijk
        view = self.w.coronal
        for point in self.handles(view):
            view._on_press(point)
            self.assertEqual(self.w._ijk,before)
            for other in self.w.views:self.assertIsNotNone(other._region)

    def test_viewport_mouse_drag_on_spread_handle(self):
        self.create('axial');w=self.w;view=w.coronal;before=w._box;lid=w._selected
        point=self.handles(view)[2]
        end=QPointF(point.x(),point.y()+6)
        def screen(p):return view.graphics.mapFromScene(view.image.mapToScene(p))
        a,b=screen(point),screen(end)
        QTest.mousePress(view.graphics.viewport(),Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,a)
        QTest.mouseMove(view.graphics.viewport(),a+((b-a)/2),30)
        QTest.mouseMove(view.graphics.viewport(),b,30)
        QTest.mouseRelease(view.graphics.viewport(),Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier,b)
        self.app.processEvents()
        self.assertEqual([l.lesion_id for l in w.lesions],[lid])
        self.assertLess(w._box.k0,before.k0)
        self.assertEqual(w._box.k1,before.k1)

if __name__=='__main__':unittest.main()
