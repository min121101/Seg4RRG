# Precomputed symptom features

The loader multiplies each of the 18 symptom embeddings by the corresponding probability for the current case. Preserve the same symptom order in both files.

| File | Contents | Availability |
| --- | --- | --- |
| `symptom_f.h5` | One shared float32 embedding array with key `feature_embedding` and shape `(18, 512)` | Included |
| `iu_symptom_pro.h5` | One float32 probability vector of shape `(1, 18)` per IU-Xray study, covering 2,955 study IDs | Included |
| `symptom_pro.h5` | One float32 probability vector of shape `(1, 18)` per MIMIC-CXR image, keyed by filename | Supply locally under the [PhysioNet access terms](https://physionet.org/about/publish/) |

These files follow the symptom representation used in [KiUT (Huang et al., CVPR 2023)](https://openaccess.thecvf.com/content/CVPR2023/html/Huang_KiUT_Knowledge-Injected_U-Transformer_for_Radiology_Report_Generation_CVPR_2023_paper.html). The IU-Xray file contains predicted probabilities. Obtain the [Indiana University images and reports from Open-i](https://openi.nlm.nih.gov/faq).

The default feature directory is `data/kiut/`. To use another location, set `--embeddings` and `--probabilities`. New images require their own probability vectors. To import and verify an existing local set of the three feature files, run the following command from the repository root.

```shell
python tools/import_kiut_features.py --kiut-dir /path/to/KiUT_Code --iu-file /path/to/iu_symptom_pro.h5
```
