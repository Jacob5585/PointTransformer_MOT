### PointTransformer MOT:
Author: Jacob Cormier   
This repository contains Point Transformer from Pointcept, and a modified version and a 3D Multiple Object Tracking pipeline using NuScene mini dataset

### Setup:
```git clone https://github.com/Jacob5585/PointTransformer_MOT.git```  

Clone pointcept to the "Pointcept" direcotry  
```git clone https://github.com/Pointcept/Pointcept.git```  
Follow Pointcept env setup  

```cd PointTransformer_MOT```  

```
conda install -c conda-forge quaternion
conda install -c conda-forge pyquaternion
pip install nuscenes-devkit
```

```
mkdir -p datasets/nuscences-mini
wget https://www.nuscenes.org/data/v1.0-mini.tgz -P dataset
tar -xf datasets/v1.0-mini.tgz -C datasets/nuscences-mini
```

### Train:
```
python train.py --output_dir output_org --config config_org
```
```
python train.py --output_dir output_mod --config config_mod
```

### Test:
```
python test.py --config config_org --output_dir output_org --checkpoint output_org/best.pth
```
```
python test.py --config config_mod --output_dir output_mod --checkpoint output_mod/best.pth
```

### Visualize:
```
python visualize.py --output_dir output_org
```
```
python visualize.py --output_dir output_mod
```