"""独立几何判据、磁盘故障/中断、标签隔离及GUI状态回归。"""
import csv
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import nibabel as nib
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication,QMessageBox,QFileDialog,QPushButton
from PySide6.QtGui import QDesktopServices
from geometry import Box, voxel_to_display
from storage import (save_annotations,load_annotations,lesion_from_box,mask_path,csv_path,
                     write_lock,release_lock,owns_lock,allocate_lesion_id,remember_lesion_ids)
from volume import load_study
from main_window import MainWindow
from edit_tools import _sync


def patient(path, affine=None):
    path.mkdir(parents=True, exist_ok=True)
    affine=np.eye(4) if affine is None else affine
    ct=np.zeros((9,11,13),np.float32);pet=ct.copy()
    pet[2:4,3:5,4:6]=8;pet[2,3,4]=20
    pet[6:8,7:9,8:10]=8;pet[6,7,8]=20
    for name,arr in [('CT',ct),('PET_SUVbw',pet)]:nib.save(nib.Nifti1Image(arr,affine),path/(name+'.nii.gz'))
    return load_study(path)

class ReliabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='bbox_regression_');self.root=Path(self.tmp.name)
        self.study=patient(self.root/'p_20240101');self.windows=[]
    def tearDown(self):
        for w in self.windows:w._set_dirty(False);w.close()
        self.tmp.cleanup()
    def window(self):
        w=MainWindow(self.root);self.windows.append(w);self.assertTrue(w.load_patient(self.study.folder,sync=True));return w
    def pair(self, lid=1):
        m=np.zeros(self.study.ct.shape,np.uint16);m[2:4,3:5,4:6]=lid
        l=lesion_from_box(self.study,lid,Box(2,3,3,4,4,5),20,8.2,8)
        return [l],m
    def test_all_48_orientations_against_saved_voxels_and_world(self):
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product([-1,1],repeat=3):
                with self.subTest(perm=perm,signs=signs):
                    a=np.eye(4);a[:3,:3]=np.eye(3)[:,perm]*np.array(signs)*[1.2,2.3,3.4];a[:3,3]=[31,-47,29]
                    s=patient(self.root/'orientation',a);m=np.zeros(s.ct.shape,np.uint16);m[1:3,2:5,3:6]=7
                    b=Box(1,2,2,4,3,5);l=lesion_from_box(s,7,b,20,8.2,18)
                    save_annotations(s,[l],m);ls,mm,_=load_annotations(s);self.assertTrue(np.array_equal(m,mm));self.assertEqual(ls[0].box,b)
                    im=nib.load(mask_path(s));idx=np.argwhere(np.asarray(im.dataobj)==7);lo,hi=idx.min(0),idx.max(0)
                    self.assertEqual((l.ct_i_min,l.ct_j_min,l.ct_k_min),tuple(lo));self.assertEqual((l.ct_i_max,l.ct_j_max,l.ct_k_max),tuple(hi))
                    self.assertTrue(np.allclose(im.affine,s.affine_original))
                    with csv_path(s).open(encoding='utf-8-sig') as handle:rows=list(csv.DictReader(handle))
                    r=rows[0]
                    self.assertTrue(np.allclose([float(r[k]) for k in ['最小角x_mm','最小角y_mm','最小角z_mm']],(im.affine@np.r_[lo,1])[:3],atol=.001))
    def test_reject_orphan_label_and_count_mismatch(self):
        ls,m=self.pair();m[m==1]=2
        with self.assertRaises(ValueError):save_annotations(self.study,ls,m)
        ls,m=self.pair();ls[0].voxel_count=9
        with self.assertRaises(ValueError):save_annotations(self.study,ls,m)
    def test_reject_float_negative_duplicate_labels(self):
        ls,m=self.pair()
        with self.assertRaises(ValueError):save_annotations(self.study,ls,m.astype(float))
        with self.assertRaises(ValueError):save_annotations(self.study,ls+ls,m)
        m=m.astype(np.int32);m[0,0,0]=-1
        with self.assertRaises(ValueError):save_annotations(self.study,ls,m)
    def test_reject_incomplete_pair(self):
        ls,m=self.pair();save_annotations(self.study,ls,m);mask_path(self.study).unlink()
        with self.assertRaises(ValueError):load_annotations(self.study)
    def test_manifest_detects_external_modification(self):
        ls,m=self.pair();save_annotations(self.study,ls,m)
        with csv_path(self.study).open('a') as f:f.write('\n')
        with self.assertRaises(ValueError):load_annotations(self.study)
    def test_save_failure_rolls_back_pair(self):
        ls,m=self.pair();save_annotations(self.study,ls,m);old=(mask_path(self.study).read_bytes(),csv_path(self.study).read_bytes())
        ls2,m2=self.pair(2);real=os.replace;failed=[]
        def replace(src,dst):
            if Path(dst)==csv_path(self.study) and not failed:failed.append(1);raise OSError('injected disk failure')
            return real(src,dst)
        with patch('storage.os.replace',replace):
            with self.assertRaises(OSError):save_annotations(self.study,ls2,m2)
        self.assertEqual(old,(mask_path(self.study).read_bytes(),csv_path(self.study).read_bytes()))
        self.assertEqual(load_annotations(self.study)[0][0].lesion_id,1)
    def child(self,code,*args):
        env=os.environ.copy();env['PYTHONPATH']=str(Path(__file__).resolve().parents[1]);return subprocess.run([sys.executable,'-c',code,*map(str,args)],env=env,capture_output=True,text=True)
    def test_process_crash_recovers_old_complete_pair(self):
        ls,m=self.pair();save_annotations(self.study,ls,m)
        code='''from pathlib import Path
import os,sys,numpy as np
import storage
from volume import load_study
from geometry import Box
s=load_study(Path(sys.argv[1]));m=np.zeros(s.ct.shape,np.uint16);m[2:4,3:5,4:6]=2
l=storage.lesion_from_box(s,2,Box(2,3,3,4,4,5),20,8.2,8)
real=os.replace
def replace(src,dst):
 if str(dst).endswith('_lesions.csv'):os._exit(99)
 return real(src,dst)
storage.os.replace=replace
storage.save_annotations(s,[l],m)
'''
        child=self.child(code,self.study.folder);self.assertEqual(child.returncode,99,child.stderr)
        ls,restored,_=load_annotations(self.study);self.assertEqual(ls[0].lesion_id,1);self.assertTrue(np.array_equal(m,restored))
    def test_lock_denies_second_process(self):
        write_lock(self.study.folder)
        code='''import sys
from pathlib import Path
from storage import write_lock
try:write_lock(Path(sys.argv[1]))
except RuntimeError:sys.exit(23)
'''
        self.assertEqual(self.child(code,self.study.folder).returncode,23);self.assertTrue(owns_lock(self.study.folder));release_lock(self.study.folder)
    def test_failed_patient_load_keeps_previous_lock_and_study(self):
        w=self.window();bad=self.root/'bad_20240101';bad.mkdir()
        with patch.object(QMessageBox,'warning'):self.assertFalse(w.load_patient(bad,sync=True))
        self.assertEqual(w.study.folder,self.study.folder);self.assertTrue(owns_lock(self.study.folder));self.assertFalse(owns_lock(bad))
    def test_corrupt_annotation_cannot_blank_overwrite(self):
        ls,m=self.pair();save_annotations(self.study,ls,m);mask_path(self.study).write_bytes(b'corrupt')
        w=MainWindow(self.root);self.windows.append(w)
        with patch.object(QMessageBox,'warning'):
            self.assertFalse(w.load_patient(self.study.folder,sync=True));self.assertFalse(w._save())
        self.assertEqual(mask_path(self.study).read_bytes(),b'corrupt');self.assertIsNone(w.study)
    def test_save_refused_after_lock_lost(self):
        w=self.window();release_lock(w.study.folder)
        with patch.object(QMessageBox,'warning'):self.assertFalse(w._save())
        self.assertFalse(mask_path(w.study).exists())
    def test_id_not_reused_after_delete_save_and_restart(self):
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None);self.assertEqual(w._selected,1)
        w._remove_lesion(1);self.assertTrue(w._save());w.close();self.windows.remove(w)
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None);self.assertEqual(w._selected,2)
    def test_legacy_highest_id_remembered_before_delete(self):
        ls,m=self.pair(19);save_annotations(self.study,ls,m);w=self.window();w._remove_lesion(19)
        w._box=Box(2,3,3,4,4,5);w._commit_box(None);self.assertEqual(w._selected,20)
    def test_auto_overlap_refused_without_mask_damage(self):
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None);old=w.study.mask.copy();w._commit_box(None)
        self.assertEqual(len(w.lesions),1);self.assertTrue(np.array_equal(old,w.study.mask))
    def test_undo_is_last_action_including_delete_and_new(self):
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None)
        w._box=Box(6,7,7,8,8,9);w._commit_box(None);original=w.study.mask.copy()
        w._remove_lesion(1);w._undo_edit();self.assertTrue(np.array_equal(original,w.study.mask))
        w._undo_edit();self.assertEqual([x.lesion_id for x in w.lesions],[1]);self.assertFalse(np.any(w.study.mask==2))
    def test_brush_both_buttons_protect_other_labels_all_planes(self):
        w=self.window();s=w.study
        for plane in ['axial','coronal','sagittal']:
            for button in ['left','right']:
                with self.subTest(plane=plane,button=button):
                    s.mask[:]=0;s.mask[2,3,4]=1;s.mask[6,7,8]=2
                    w.lesions=[lesion_from_box(s,1,Box(2,2,3,3,4,4),20,8.2,1),lesion_from_box(s,2,Box(6,6,7,7,8,8),20,8.2,1)]
                    w._selected=1;w._ijk=(6,7,8);w.editor.reset();w.btn_brush.setChecked(False);w.btn_brush.setChecked(True)
                    c,r=voxel_to_display(plane,6,7,8,s.ct.shape);w._on_tool_event(plane,c,r,'click',button)
                    self.assertEqual(int(s.mask[6,7,8]),2)
    def test_manual_bounds_stats_and_zero_voxel_rows(self):
        ls,m=self.pair();s=self.study;s.mask=m;s.mask[4,4,5]=1
        ls.append(lesion_from_box(s,2,Box(6,7,7,8,8,9),0,0,0));out,sel=_sync(s,ls,1)
        self.assertEqual([x.lesion_id for x in out],[1,2]);self.assertEqual(out[0].ct_i_max,4);self.assertEqual(out[0].voxel_count,9);self.assertEqual(out[0].method,'manual');self.assertEqual(out[0].suv_threshold,0)
        save_annotations(s,out,s.mask);self.assertEqual(load_annotations(s)[0][0].method,'manual')
    def test_pen_over_other_label_protects_other(self):
        w=self.window();s=w.study;s.mask[2,3,4]=1;s.mask[6,7,8]=2
        w.lesions=[lesion_from_box(s,1,Box(2,2,3,3,4,4),20,8.2,1),lesion_from_box(s,2,Box(6,6,7,7,8,8),20,8.2,1)];w._selected=1;w._ijk=(6,7,8)
        w.btn_pen.setChecked(True)
        points=[voxel_to_display('axial',i,j,8,s.ct.shape) for i,j in [(5,6),(8,6),(8,9),(5,9)]]
        w._on_tool_event('axial',*points[0],'start','left')
        for point in points[1:]:w._on_tool_event('axial',*point,'move','left')
        w._on_tool_event('axial',*points[0],'finish','left');self.assertEqual(int(s.mask[6,7,8]),2)
    def test_change_directory_clears_previous_view_and_lesions(self):
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None);w._save()
        other=self.root/'new';other.mkdir()
        with patch.object(QFileDialog,'getExistingDirectory',return_value=str(other)):w._choose_root()
        self.assertIsNone(w.study);self.assertEqual(w.lesions,[]);self.assertEqual(w.table.rowCount(),0)
        for v in w.views:self.assertIsNone(v.image.image)
    def test_dismissing_unsaved_dialog_is_cancel(self):
        w=self.window();w._set_dirty(True)
        with patch.object(QMessageBox,'exec'),patch.object(QMessageBox,'clickedButton',return_value=None):
            self.assertFalse(w._resolve_dirty())
        self.assertTrue(w._dirty)
    def test_cancel_pending_pen_before_selection_and_seed(self):
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None)
        w.btn_pen.setChecked(True);w._on_tool_event('axial',2,3,'click','left');self.assertTrue(w.editor.pen_points)
        with patch.object(QMessageBox,'information'):self.assertFalse(w._save())
        w.btn_seed.setChecked(True);self.assertEqual(w.editor.tool,'box');self.assertFalse(w.editor.pen_points)
    def test_first_save_crash_restores_no_saved_pair(self):
        code="""from pathlib import Path
import sys,os,numpy as np
import storage
from geometry import Box
from volume import load_study
s=load_study(Path(sys.argv[1]));m=np.zeros(s.ct.shape,np.uint16);m[2:4,3:5,4:6]=1
l=storage.lesion_from_box(s,1,Box(2,3,3,4,4,5),20,8.2,8)
real=os.replace
def replace(src,dst):
 if str(dst).endswith('_lesions.csv'):os._exit(99)
 return real(src,dst)
storage.os.replace=replace
storage.save_annotations(s,[l],m)
"""
        self.assertEqual(self.child(code,self.study.folder).returncode,99)
        ls,m,_=load_annotations(self.study);self.assertEqual(ls,[]);self.assertFalse(np.any(m));self.assertFalse(mask_path(self.study).exists())
    def test_changed_legacy_index_base_rejected(self):
        ls,m=self.pair();save_annotations(self.study,ls,m)
        (mask_path(self.study).parent/'.annotation_manifest.json').unlink()
        table=csv_path(self.study)
        with table.open(encoding='utf-8-sig') as handle:rows=list(csv.DictReader(handle))
        rows[0]['体素编号起点']='1'
        with table.open('w',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
        with self.assertRaises(ValueError):load_annotations(self.study)

    def test_sync_uses_write_capable_handle_and_preserves_bytes(self):
        import storage
        target = self.root / 'flush-test.bin'
        original = b'annotation bytes must remain unchanged'
        target.write_bytes(original)
        real_sync = os.fsync
        def windows_style_flush(fd):
            # A zero-byte write validates write access without changing the file.
            # This rejects a read-only fd on POSIX as Windows flushing does.
            os.write(fd, b'')
            real_sync(fd)
        with patch('storage.os.fsync', windows_style_flush):
            storage._sync_file(target)
        self.assertEqual(target.read_bytes(), original)
    def test_highwater_failure_is_logged_and_keeps_prior_patient(self):
        w = self.window()
        other = patient(self.root / 'other_20240101')
        with patch('main_window.remember_lesion_ids', side_effect=OSError('flush denied')), patch.object(QMessageBox, 'warning') as dialog, self.assertLogs('bbox_gui.ui', level='ERROR') as captured:
            self.assertFalse(w.load_patient(other.folder, sync=True))
        self.assertTrue(any('flush denied' in line for line in captured.output))
        self.assertEqual(w.study.folder, self.study.folder)
        dialog.assert_called_once()

    def test_buttons_controls_menus_and_save_reload(self):
        w=self.window();w._box=Box(2,3,3,4,4,5);w._commit_box(None)
        for text,expected in [('软组织',(40,400)),('肺窗',(-600,1500)),('骨窗',(300,1500))]:
            next(b for b in w.findChildren(QPushButton) if b.text()==text).click();self.assertEqual((w.wl.value(),w.ww.value()),expected)
        for key in ['ct','pet','fusion']:w._mode_buttons[key].click();self.assertEqual(w._mode,key)
        for c in [w.chk_pet_gray,w.chk_cross]:c.click();c.click()
        for name in ['zoom','wheel','fusion','spin_brush']:
            control=getattr(w,name);control.setValue(control.minimum());control.setValue(control.maximum())
        w.suv_min.setValue(50);w.suv_max.setValue(.1);self.assertLess(w.suv_min.value(),w.suv_max.value())
        w.btn_outline.click();w.btn_outline.click();w.btn_clear.click();self.assertIsNone(w._box)
        with patch.object(QMessageBox,'information'),patch.object(QMessageBox,'warning'),patch.object(QDesktopServices,'openUrl',return_value=True):
            w._run_self_check();w._about();w._show_log();w.act_debug.setChecked(True);w.act_debug.setChecked(False)
        w.btn_save.click();self.assertFalse(w._dirty);self.assertEqual(load_annotations(w.study)[0][0].lesion_id,1)
        with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.No):w.btn_delete.click();self.assertEqual(len(w.lesions),1)
        with patch.object(QMessageBox,'question',return_value=QMessageBox.StandardButton.Yes):w.btn_delete.click();self.assertEqual(len(w.lesions),0)
        w.btn_undo.click();self.assertEqual(len(w.lesions),1)

if __name__=='__main__':unittest.main()
