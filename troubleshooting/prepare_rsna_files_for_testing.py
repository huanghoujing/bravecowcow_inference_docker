import os
import shutil
import dicom2nifti

"""
Found 15 cases
Slice increment not consistent through all slices
---------------------------------------------------------
[-122.26074219 -302.26074219 -657.8       ] [ 0.   0.  -1.4]
[-122.26074219 -302.26074219 -657.1       ] [ 0.   0.  -0.7]
Instance Number: 237
---------------------------------------------------------
Failed to convert 1.2.826.0.1.3680043.8.498.10021411248005513321236647460239137906 to nifti
"""
def main():
    case_paths = [
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004044428023505108375152878107656647',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10004684224894397679901841656954650085',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10005158603912009425635473100344077317',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10009383108068795488741533244914370182',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10012790035410518400400834395242853657',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10014757658335054766479957992112625961',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10021411248005513321236647460239137906',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10022688097731894079510930966432818105',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10022796280698534221758473208024838831',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10023411164590664678534044036963716636',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10030095840917973694487307992374923817',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10030804647049037739144303822498146901',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10034081836061566510187499603024895557',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10035643165968342618460849823699311381',
        '/kaggle/input/rsna-intracranial-aneurysm-detection/series/1.2.826.0.1.3680043.8.498.10035782880104673269567641444954004745'
    ]
    casenames = [os.path.basename(case_path) for case_path in case_paths]
    print(f"Found {len(casenames)} cases")

    local_data_dir = '/mnt/x/data2/rsna-intracranial-aneurysm-detection/series'
    tmp_dicom_dir = 'tmp/dicom_samples'
    tmp_nifti_dir = 'tmp/nifti_samples'
    os.makedirs(tmp_dicom_dir, exist_ok=True)
    os.makedirs(tmp_nifti_dir, exist_ok=True)
    for case_name in casenames:
        # copy folder to be under tmp_dicom_dir
        src_path = os.path.join(local_data_dir, case_name)
        dst_path = os.path.join(tmp_dicom_dir, case_name)
        if os.path.exists(dst_path):
            shutil.rmtree(dst_path)
        shutil.copytree(src_path, dst_path)
        # try to convert dicom to nifti
        try:
            output_path = os.path.join(tmp_nifti_dir, case_name + '.nii.gz')
            dicom2nifti.dicom_series_to_nifti(os.path.join(tmp_dicom_dir, case_name), output_path, reorient_nifti=False)
        except:
            print(f"Failed to convert {case_name} to nifti")
        

if __name__ == '__main__':
    main()