<!-- # VersaMammo
## A Versatile Foundation Model for AI-enabled Mammogram Interpretation -->
![header](https://capsule-render.vercel.app/api?type=waving&height=160&color=gradient&text=VersaMammo:&section=header&fontAlign=12&fontSize=28&textBg=false&descAlignY=45&fontAlignY=20&descSize=20&desc=A%20Versatile%20Foundation%20Model%20for%20AI-enabled%20Mammogram%20Interpretation&descAlign=52)
[![Arxiv Page](https://img.shields.io/badge/Arxiv-2509.20271-red?style=flat-square)](https://arxiv.org/abs/2509.20271)
![GitHub last commit](https://img.shields.io/github/last-commit/fuxianghuang1/VersaMammo?style=flat-square)

## 🆕 News 
Our paper **VersaMammo** has been accepted by **[*Nature Biomedical Engineering*](https://www.nature.com/natbiomedeng/)**! 🎉 

## 📝 Abstract
Breast cancer is the most commonly diagnosed cancer and the leading cause of cancer-related mortality in women globally. Mammography is essential for the early detection and diagnosis of breast lesions. Despite recent progress in foundation models (FMs) for mammogram analysis, their clinical translation remains constrained by several fundamental limitations, including insufficient diversity in training data, limited model generalizability, and a lack of comprehensive evaluation across clinically relevant tasks. Here, we introduce VersaMammo, a versatile foundation model for mammograms, designed to overcome these limitations. To address the scarcity of large-scale, diverse mammography datasets, we curated a comprehensive collection of 679,911 mammograms from 21 datasets, one of the largest and most diverse mammography datasets to date. To further address the challenge of high-quality supervision, we developed a two-stage hybrid pretraining strategy that integrates self-supervised learning with supervised knowledge distillation and is enhanced by guideline-grounded labels. We systematically evaluated VersaMammo across 92 tasks spanning five clinically relevant categories, including detection, segmentation, classification, retrieval, and visual question answering. VersaMammo achieves superior performance, ranking first in 54 out of 68 internal tasks and 20 out of 24 external tasks, with average ranks of 1.5 and 1.2, respectively. Our work provides a robust and generalizable foundation model for mammography, capable of supporting a wide range of clinical applications.

<p align="center">
  <img src="Overview.png" width="90%" alt="Overview">
  <br>
  <em>Figure 1: <b>Overview of VersaMammo.</b> (a) The VersaMammo dataset comprises a large-scale collection of 679,911 mammograms spanning 21 datasets, enabling comprehensive model training and evaluation. Data splits, data distribution, and usage details are provided in Supplementary Tables 35-49. (b) Average performance of FMs across a diverse set of experiments. If there are different backbones of the same FM, only the best model is presented here. (c) Overview of the two-stage hybrid pre-training strategy for VersaMammo. In the first stage, a teacher model is trained using self-supervised learning, involving Masked Image Modeling (MIM) loss and contrastive loss. The parameters are updated through Exponential Moving Average (EMA). The second stage utilizes a combination of losses, including knowledge distillation loss, dual-head supervised loss, and contrastive loss, integrating both teacher model knowledge and clinical supervision (guideline-grounded labels). (d) Downstream tasks used to evaluate the FMs.</em>
</p>

## ⚠️ Notices
Due to the newly changed dataset [policy](https://github.com/Emory-HITI/EMBED_Open_Data/blob/main/EMBED_license.md), we can not share the pre-trained model any more. 


## 📚 Contents

- [Installation](#installation)
  - [Pretraining prerequisites](#pretraining-prerequisites)
  - [Downstream task prerequisites](#downstream-task-prerequisites)

- [Data Preparation](#data-preparation)
  - [Download dataset link](#download-dataset-link)
  - [Prepare pretraining datasets](#prepare-pretraining-datasets)
  - [Prepare segmentation and detection datasets](#prepare-segmentation-and-detection-datasets)  
  - [Prepare classification datasets](#prepare-classification-datasets)
  - [Prepare retrieval datasets](#prepare-retrieval-datasets)
  - [Prepare VQA datasets](#prepare-vqa-datasets)

- [Run](#run)
  - [Pretraining](#pretraining)
  - [Downstream task](#downstream-task)
    
- [Cite](#cite)
  
- [Acknowledgements](#acknowledgements)

# 🔧 Installation
## Pretraining prerequisites
```shell
git clone https://github.com/fuxianghuang1/VersaMammo.git
cd VersaMammo/pretraining

# Create environment from file
conda env create -f environment.yml

# Activate environment
conda activate versamammo_pretrain

# If you have base CUDA environment
pip install -r requirements.txt

```

## Downstream task prerequisites
```shell
git clone https://github.com/fuxianghuang1/VersaMammo.git
cd VersaMammo/downstream

conda create -n downstream python==3.9
conda activate downstream
# for pip
python -m pip install -r requirements.txt

# for conda
conda env update -f environment.yml
```

# 📂 Data Preparation

## Download dataset link
Datasets downloading URL:
    
| Dataset Name | Dataset Link | Paper| Access |
|--------------|--------------|------------|--------|
| BMCD | [Link](https://zenodo.org/records/5036062) | [Digital subtraction of temporally sequential mammograms for improved detection and classification of microcalcifications](https://link.springer.com/content/pdf/10.1186/s41747-021-00238-w.pdf) | Open Access |
| CBIS-DDSM | [Link](https://www.kaggle.com/datasets/awsaf49/cbis-ddsm-breast-cancer-image-dataset) | [A curated mammography data set for use in computer-aided detection and diagnosis research](https://www.nature.com/articles/sdata2017177.pdf) | Open Access |
| CDD-CESM | [Link](https://www.kaggle.com/datasets/krinalkasodiya/new-cdd-cesm-classification-data) | [Categorized contrast enhanced mammography dataset for diagnostic and artificial intelligence research](https://www.nature.com/articles/s41597-022-01238-0.pdf) | Open Access |
| DMID | [Link](https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_b_DMID_rar/24522883) | [Digital mammography dataset for breast cancer diagnosis research (dmid) with breast mass segmentation analysis](https://link.springer.com/article/10.1007/s13534-023-00339-y) | Open Access |
| INbreast | [Link](https://www.kaggle.com/datasets/tommyngx/inbreast2012) | [Inbreast: toward a full-field digital mammographic database](https://repositorio.inesctec.pt/server/api/core/bitstreams/6bc3ba6a-1220-413d-9ffe-a89acb92652b/content) | Open Access |
| MIAS | [Link](https://www.kaggle.com/datasets/kmader/mias-mammography) | [The mammographic images analysis society digital mammogram database](https://cir.nii.ac.jp/crid/1572261551129161728) | Open Access |
| CSAW-M | [Link](https://figshare.scilifelab.se/articles/dataset/CSAW-M_An_Ordinal_Classification_Dataset_for_Benchmarking_Mammographic_Masking_of_Cancer/14687271) | [Csaw-m: An ordinal classification dataset for benchmarking mammographic masking of cancer](https://arxiv.org/pdf/2112.01330) | Credentialed Access |
| KAU-BCMD | [Link](https://www.kaggle.com/datasets/asmaasaad/king-abdulaziz-university-mammogram-dataset) | [King abdulaziz university breast cancer mammogram dataset (kau-bcmd)](https://www.mdpi.com/2306-5729/6/11/111) | Open Access |
| CMMD | [Link](https://www.kaggle.com/datasets/tommyngx/cmmd2022) | [An Online Mammography Database with Biopsy Confirmed Types](https://www.nature.com/articles/s41597-023-02025-1) | Open Access |
| VinDr-Mammo | [Link](https://www.physionet.org/content/vindr-mammo/1.0.0/) | [Vindr-mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography](https://www.nature.com/articles/s41597-023-02100-7.pdf) | Credentialed Access |
| RSNA | [Link](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/data) | [RSNA: Radiological Society of North America. Rsna screening mammography breast cancer detection ai challenge](https://www.rsna.org/rsnai/ai-image-challenge/screening-mammography-breast-cancer-detection-ai-challenge) | Open Access |
| EMBED | [Link](https://registry.opendata.aws/emory-breast-imaging-dataset-embed/) | [The emory breast imaging dataset (embed): A racially diverse, granular dataset of 3.4 million screening and diagnostic mammographic images](https://pubs.rsna.org/doi/pdf/10.1148/ryai.220047) | Credentialed Access |
| DBT | [Link](https://www.cancerimagingarchive.net/collection/breast-cancer-screening-dbt/) | [ Detection of masses and architectural distortions in digital breast tomosynthesis: a publicly available dataset of 5,060 patients and a deep learning model](https://arxiv.org/pdf/2011.07995) | Open Access |
| LAMIS | [Link](https://github.com/LAMISDMDB/LAMISDMDB_Sample) | [Lamis-dmdb: A new full field digital mammography database for breast cancer ai-cad researches](https://www.sciencedirect.com/science/article/abs/pii/S1746809423012569) | Credentialed Access |
| MM | [Link](https://data.mendeley.com/datasets/fvjhtskg93/1) | [Mammogram mastery: a robust dataset for breast cancer detection and medical education](https://www.sciencedirect.com/science/article/pii/S2352340924006000) | Open Access |
| NLBS | [Link](https://www.frdr-dfdr.ca/repo/dataset/cb5ddb98-ccdf-455c-886c-c9750a8c34c2) | [Full field digital mammography dataset from a population screening program](https://www.nature.com/articles/s41597-025-05866-0.pdf) | Open Access |

> **Important:** After downloaded datasets above, you have to use the correspoding processing code for it. **Remember to change the dataset path in the code!!!**

## Prepare pretraining datasets

Follow the steps below to prepare the pretraining data. The same data may also be used for fine-tuning in downstream tasks.

#### **Raw data**
Download the **EMBED**, **RSNA**, and **VinDr-Mammo** datasets (in DICOM format) and save all files to your target folder.
> **Storage Note:** This step requires approximately **3 TB** of free disk space.

#### **Preprocess the pretraining data**
Run the preprocessing script to convert and organize the raw data:
```bash
cd datapre/preprocess
python pretrain_data.py
```
> **Important:** Before running the script, **please update the file paths** inside `pretrain_data.py` to match your actual data storage locations.

#### **Stage 1**
The `pretrain_data.csv` file contains the metadata for a part of pretraining data.  
**You must replace the placeholder path `../dataset` in this file with your actual pretraining data path.**
- [Download csv File (Selected Dataset)](https://drive.google.com/file/d/1Fml-9S8nm_83PtCRyh3o9J-pw-fZ_vw3/view?usp=drive_link)
  
To quickly test the code without processing raw data, you can directly download our preprocessed data.
- [Download Dataset (Selected Dataset)](https://drive.google.com/file/d/1jrnSlooIp4cti-Gnki-HDglidRqjJZuy/view?usp=drive_link)
  
#### **Stage 2**
If you are proceeding to **Stage 2 training**, you first need to download the image features extracted after Stage 1 and place them here:
- [Download Features (Selected Dataset)](https://drive.google.com/file/d/1bN0_QDv9P7aPHoamdKy_GzwFB4DwiNtd/view?usp=drive_link)

  

## Prepare segmentation and detection datasets
### Processing Dataset Codes and Files Linking:

| Dataset Name | Process Dataset Code |
|--------------|----------------------|
| CBIS-DDSM | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/CBIS-DDSM.ipynb |
| INbreast | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/INbreast.ipynb |
| VinDr-Mammo | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/VinDr-Mammo.ipynb |



## Prepare classification datasets
### Processing Dataset Codes and Files Linking:

| Dataset Name | Process Dataset Code |
|--------------|----------------------|
| BMCD | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/BMCD.ipynb |
| CBIS-DDSM | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/CBIS-DDSM.ipynb |
| CDD-CESM | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/CDD-CESM.ipynb |
| CMMD | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/CMMD.ipynb |
| CSAW-M | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/CSAW-M.ipynb |
| DBT | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/DBT.ipynb |
| DMID | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/DMID.ipynb |
| INbreast | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/INbreast.ipynb |
| KAU-BCMD | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/KAU-BCMD.ipynb |
| LAMIS | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/LAMIS.ipynb |
| MIAS | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/MIAS.ipynb |
| MM | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/MM.ipynb |
| NLBS | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/NLBS.ipynb |
| VinDr-Mammo | https://github.com/fuxianghuang1/VersaMammo/blob/main/datapre/preprocess/VinDr-Mammo.ipynb |

## Prepare retrieval datasets

You can directly use the preprocessed classification datasets. You may either download the pre-extracted features for testing or perform testing on your own dataset.

### Usage

1. Extract features by running `extract_features.py`
2. Merge multiple datasets by running `feature4retrieval_versamammo.py`
3. Test the retrieval task by running `test_retrieval_final.py`

To directly test the retrieval task, please download the pre-extracted features and extract them to the retrieval folder.  

- [Download Features (Selected Dataset)](https://drive.google.com/file/d/1Qp5-eUNKPNOzYaKqhR4-abJ07Qf6vS8K/view?usp=drive_link)

> **Note:** Please adjust your data paths to ensure proper execution.

## Prepare VQA datasets
Please prepare the dataset according to [MammoVQA](https://github.com/PiggyJerry/MammoVQA), and put the dataset's images under /datapre/VQA_data, dataset's json files under /downstream/VQA/.

## You will have the following structure:
````
VersaMammo
|--datapre
   |--classification_data
      |--INbreast
         |--Train
            |--20586934
               |--img.jpg
               |--info_dict.npy
            ...
         |--Eval
         |--Test
      |--BMCD
      ...
   |--segdetdata
      |--INbreast
         |--Train
            |--20586934
               |--bboxes.npy
               |--img.jpg
               |--mask.png
            ...
         |--Eval
         |--Test
      |--CBIS-DDSM
      ...
   |--VQA_data
      |--INbreast
         |--20586934
            |--img.jpg
            |--info_dict.npy
         ...
      |--BMCD
      ...
   ...
````

# 🚀 Run
## Pretraining 
### Stage 1
```shell
cd pretraining/stage1
bash bash.sh
```
### Stage 2
```shell
cd pretraining/stage2
bash bash.sh
```
## Downstream task
If you want to train and test all models, please download the corresponding pre-trained weights (need request), and unzip it under /downstream/.

### Training
For all the downstream tasks, you can use the following command to train the models (please replace `downstream_task` with the name of the corresponding downstream task, e.g., `Segment`, `Detection`, `classification`, `VQA`, `Multi_Classification`):
```shell
cd downstream
bash /downstream/[downstream_task]/bash.sh
```

### Testing
For all the downstream tasks, you can use the following command to test the models (please replace `downstream_task` with the name of the corresponding downstream task, e.g., `Segment`, `Detection`, `classification`, `VQA`, `Multi_Classification`):
```shell
cd downstream
bash /downstream/[downstream_task]/eval.sh
```

### Quick demo
If you want to quickly test the VersaMammo, we have also included a quick demo to support training and testing.
Please follow the steps:
1. If you want to train and evaluate the models (except VQA and retrieval), please follow here: If you have already downloaded the pre-trained weights of all models and have the /downstream/Sotas directory, you can skip Step 1. If not, please download the pre-trained weights (need request) of VersaMammo and place them under /downstream/Sotas/.
2. Download the preprocessed [demo data](https://drive.google.com/file/d/1n6EhR-oerwA5maLKwKRgLD1RyVKKGSXY/view?usp=sharing) (Thanks for [INbreast dataset](https://www.sciencedirect.com/science/article/abs/pii/S107663321100451X)), and put it under /downstream/Quick_demo/.
3. To directly test the VQA task, please download the pre-trained weights (need request), and put it under /downstream/Quick_demo/VQA/. Remember to comment out the 94 line in ../envs/downstream/lib/python3.9/site-packages/transformers/models/vilt/modeling_vilt.py: `_, _, ph, pw = self.patch_embeddings.projection.weight.shape`
4. To directly test the retrieval task, please download the pre-extracted features (need request) and put it under /downstream/Quick_demo/retrieval/.  
5. ```shell
   cd Quick_demo
   ```

#### Classification
1. Train the model:
   ```shell
   python Classification/main.py
   ```
2. Evaluate the model:
   ```shell
   python Classification/eval.py
   ```

#### Segmentation
1. Train the model:
   ```shell
   python Segment/main.py
   ```
2. Evaluate the model:
   ```shell
   python Segment/eval.py
   ```

#### Detection
1. Train the model:
   ```shell
   python Detection/main.py
   ```
2. Evaluate the model:
   ```shell
   python Detection/eval.py
   ```
   
#### Retrieval
1. Evaluate the model:
   ```shell
   python retrieval/eval.py
   ```

#### VQA
1. Evaluate the model:
   ```shell
   python VQA/eval.py
   ```

# 📜 Cite
If you find VersaMammo useful for your research, please cite our paper in [*Nature Biomedical Engineering*](https://www.nature.com/articles/s41551-026-01799-0).

```bibtex
@article{huang2026versamammo,
  title   = {A versatile foundation model for {AI}-enabled mammogram interpretation},
  author  = {Huang, Fuxiang and Zhu, Jiayi and Yu, Yunfang and Xie, Yu and
             Guo, Yuan and Kong, Qingcong and Wu, Mingxiang and Jiang, Xinrui and
             Yang, Shu and Ma, Jiabo and Liu, Ziyi and Xu, Zhe and Chen, Zhixuan and
             Tan, Yujie and He, Zifan and Mao, Luhui and Bie, Yequan and Hou, Junlin and
             Zhang, Lei and Wang, Xi and Luo, Qiong and Li, Zhenhui and Yao, Herui and
             Chen, Hao},
  journal = {Nature Biomedical Engineering},
  year    = {2026},
  doi     = {10.1038/s41551-026-01799-0},
  url     = {https://doi.org/10.1038/s41551-026-01799-0}
}
```

# 🙏 Acknowledgements

We thank the authors of the following open-source projects for their valuable contributions:

- **MedSAM**: [https://github.com/bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM)
- **LVM-Med**: [https://github.com/uhlerlab/lvm-med](https://github.com/duyhominhnguyen/LVM-Med)
- **Mammo-CLIP**: [https://github.com/mammo-clip/mammo-clip](https://github.com/batmanlab/Mammo-CLIP)
- **MAMA**: [https://github.com/mama-project/mama](https://github.com/XYPB/MaMA)


[NOTE] **If you have any questions, please don't hesitate to contact [Fuxiang Huang](mailto:fxhuang1995@gmail.com).** 

