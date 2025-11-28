''' Example-1: manually list all dataset paths '''
# img_datas = [
# 'sam3d_train/medical_data_all/COVID_lesion/COVID1920_ct',
# 'sam3d_train/medical_data_all/COVID_lesion/Chest_CT_Scans_with_COVID-19_ct',
# 'sam3d_train/medical_data_all/adrenal/WORD_ct',
# ]
# ''' Example-2: use glob to automatically list all dataset paths '''
# import os.path as osp
# from glob import glob

# PROJ_DIR = osp.dirname(osp.dirname(__file__))
# img_datas = glob(osp.join(PROJ_DIR, "data", "brain_pre_sam", "*", "*"))

import pandas as pd

fold =1
trainvalid_fpath = "/home/jhubadmin/Desktop/segmentation_research/lymphoma-segmentation-dnn/data_split/train_filepaths.csv"
trainvalid_df = pd.read_csv(trainvalid_fpath)
train_df = trainvalid_df[trainvalid_df['FoldID'] != fold]
valid_df = trainvalid_df[trainvalid_df['FoldID'] == fold]

ctpaths_train, ptpaths_train, gtpaths_train = list(train_df['CTPATH'].values), list(train_df['PTPATH'].values), list(train_df['GTPATH'].values)
ctpaths_valid, ptpaths_valid, gtpaths_valid = list(valid_df['CTPATH'].values), list(valid_df['PTPATH'].values), list(valid_df['GTPATH'].values)

img_datas = [
    {
        "image":ptpath,
        "label":gtpath
    }
    for ptpath, gtpath in zip(ptpaths_train,gtpaths_train)
]

val_datas = [
    {
        "image":pt_val,
        "label":gt_val
    }
    for pt_val, gt_val in zip(ptpaths_valid,gtpaths_valid)
]

